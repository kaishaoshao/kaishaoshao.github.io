# L05.2 真实事故现场：当 `vadd.vv` 混入 Zvt 区间触发 `vsetvli a0, zero, 1536`

## 1. 现场问题（Symptom）：一段完全合法的混合 IR，编译出了灾难性指令序列！

在真实 AI 算子（如 **GEMM + BiasAdd / ReLU / Quantize**）中，普通 RVV 向量算术（`vadd.vv`）和 Zvt 矩阵乘（`vtmms.tvv`）必然共存于同一个函数里。看 `examples/mixed_vadd_zvt.ll`：

```llvm
; 场景 A（无数据依赖型）：普通 vadd.vv 在未建模 RVV 调度时可能被重排进 msetmtype..vtmms 区间
; 场景 B（examples/mixed_vadd_zvt.ll，强数据依赖型，无法靠重排消除）：
define void @mixed_vadd_zvt(
    i32 %mtype, i32 %vtype, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  %t = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 0)
  %c = add <vscale x 8 x i8> %t, %a
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %c, <vscale x 8 x i8> %b)
  ret void
}
```

直觉上，IR 的顺序清清楚楚：先算 `%c = a + b` → 再进入 Zvt 区间 `msetmtype` + `vtmms.tvv` → 退出后再算 `%d = c + a`。

但用 Coral LLVM 24 实测编译：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -filetype=asm examples/mixed_vadd_zvt.ll -o -
```

**看真实生成的汇编输出**：

```asm
mixed_vadd_zvt:
# %bb.0:
	vsetvli	a2, zero, e8, m1, ta, ma
	vadd.vv	v10, v8, v9
	msetmtype	a0, a1
	vsetvli	a0, zero, e8, m1, ta, ma     # ◄── 事故 1：普通 vadd.vv 被调度进 Zvt 区间！
	vadd.vv	v8, v10, v8                   # ◄── 且前面被迫插入了普通 vsetvli！
	vsetvli	a0, zero, 1536               # ◄── 事故 2：为恢复 vtmms，强行发射编码 1536 (0x600 = TWiden=4) 的 vsetvli！
	vtmms.tvv	mt0, v10, v9
	ret
```

## 2. 底层原理（Under the Hood）：逐步还原“犯罪过程”

这 7 行汇编完美暴露了三个 Pass 联手制造的经典后端 Bug：

1. **凶手 1：无数据依赖的 IR/DAG 调度（`%d = add %c, %a`）**
   - `%d` 只依赖 `%c` 和 `%a`，与 `msetmtype` / `vtmms.tvv` **没有任何显式数据依赖，也没有 Chain 依赖**（普通 `add` 不是内存/副作用操作）；
   - SelectionDAG 调度器或 Pre-RA `MachineScheduler` 看到 `vadd.vv` 延迟短、和 `vtmms.tvv` 独立，为了隐藏延迟，把 `vadd.vv v8, v10, v8` **提前调度到了 `msetmtype` 和 `vtmms.tvv` 中间**！
2. **凶手 2：`msetmtype` 将 `VSETVLIInfo` 置为 `Unknown`**
   - `RISCVInsertVSETVLI` 走到 `msetmtype` 时，看到它 `Defs = [VTYPE, VL]`，于是把当前抽象状态重置为 `Unknown`；
   - 紧接着遇到被插队进来的 `vadd.vv`，Pass 发现状态为 `Unknown`，于是老老实实插入了一条 `vsetvli a0, zero, e8, m1, ta, ma`——**直接冲掉了刚刚由 `msetmtype` 设好的 `vtype` / 矩阵状态！**
3. **凶手 3：补丁试图用 `vsetvli a0, zero, 1536` 补救，却无法恢复 `mtype`**
   - 接下来走到 `vtmms.tvv`，`computeInfoForInstr` 要求 `SEW=8, TWiden=4`（编码在 `vtype` 高位 `0x600 = 1536`），与上一条普通 `vsetvli` 不兼容，于是又强行插了一条 `vsetvli a0, zero, 1536`；
   - 在严格遵循 Zvt 规格的硬件上，活跃区段内执行 `vsetvli` 可能导致 tile 配置失效或触发非法状态，而且平白多出两次昂贵的向量配置切换气泡！

## 3. 为什么光靠 `SchedMachineModel` 治不了这个病？

这是第 6 章反复强调的核心架构认知：
- `SchedMachineModel`（延迟 + `ProcResource`）是**软启发式**——只要 DAG 里没有依赖边，`MachineScheduler` 随时可以把短延迟指令塞进长延迟指令缝隙里；
- 要彻底根治 `mixed_vadd_zvt` 这种跨区干扰，必须双管齐下：
  1. **防线 1（调度屏障：`ScheduleDAGMutation`）**：在 `MachineScheduler` 建图阶段，自动扫描 `msetmtype` 到退出点（`vtdiscard`/`vtse`/`vtmv`）的 Zvt 活跃区段，添加人工有序边（`SDep::Artificial`），**禁止非 Zvt 向量指令被重排进 Zvt 区间**；
  2. **防线 2（状态机门禁：`RISCVZvtHazardVerifier` Pass）**：在 `RISCVInsertVSETVLI` 之后运行一个独立的 `MachineFunctionPass`，维护 `InZvtRegion` 状态机，一旦发现活跃 Zvt 区段内被插入了破坏状态的普通 `vsetvli`，直接报错（或发诊断警告）拦截坏代码流出！

## 4. 可观测验证（Observe）：亲手复现案发现场

直接运行以下命令，观察完整调度与 VSETVLI 插入过程：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -debug-only=riscv-vsetvli \
  -filetype=asm examples/mixed_vadd_zvt.ll -o - 2>&1
```

再用 `-stop-before=riscv-insert-vsetvli` 对比查看：在 `InsertVSETVLI` 运行**之前**，`PseudoVADD_VV_M1` 就已经被排到 `MSETMTYPE` 和 `PseudoVTMMS_TVV` 之间了！

## 5. 刻意破坏实验（Break-It Lab）：用 `-disable-machine-sched` 定位真正把 `vadd.vv` 提前的阶段

对比运行：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -enable-misched=false \
  -filetype=asm examples/mixed_vadd_zvt.ll -o -
```

观察关闭 Pre-RA `MachineScheduler` 后，`vadd.vv` 是否仍然在 `msetmtype` 和 `vtmms.tvv` 之间？如果仍然在，说明它早在 **SelectionDAG List Scheduler（`ScheduleDAGRRList`）** 阶段就被排进去了！这个小实验能让你彻底分清 SelectionDAG 调度与 MachineScheduler 调度的作用范围。

## 6. 进阶思考（Deep Dive）

- 如果两个独立的 Zvt 区间之间有大量普通 RVV 向量算术（如 FlashAttention 的 Softmax），在第一个区间结束时显式发射 `vtdiscard` 对 Hazard 状态机识别区段边界有什么决定性作用？

下一节，我们亲手写出 **LLVM 24 真实可编译的 `RISCVZvtHazardVerifier` Pass 与 `ScheduleDAGMutation` 屏障** → [L05.3 手写 Zvt Hazard Pass 与 ScheduleDAGMutation](03-writing-zvt-hazard-pass-and-dag-mutation.md)。
