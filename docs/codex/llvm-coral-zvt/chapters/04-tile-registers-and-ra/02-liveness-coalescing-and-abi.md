# L04.2 物理寄存器在 `LiveIntervals`、Coalescing 与调用约定（ABI）中的语义

## 1. 现场问题（Symptom）：如果两个内联函数都硬编码用了 `mt0`，会发生什么？

想象一个非常真实的 AI 算子场景：
- 函数 `gemm_tile_a()` 内部写了 `vtzero(0)` 和 `vtmms(0, ...)`；
- 调用者 `fused_mlp()` 正在用 `mt0` 累加主分支，中途调了一次 `gemm_tile_a()`（或者经过 `-O2` 内联）；
- 结果：**没有编译报错，但 `mt0` 的累加值被静默覆盖，模型推理精度直接雪崩！**

这就是当前“静态 `ImmArg` + 保留物理寄存器 `TR`”方案在工程落地时必须正视的边界。

## 2. 底层原理（Under the Hood）：三个后端子系统如何看待 `TR` 与 `VR`

### 2.1 `LiveIntervals`（活跃区间分析）与寄存器压力
- 对向量操作数 `%4:vr`（来自 `VR`/`VRM2`/`VRM4`）：`LiveIntervals` 为其计算精确的 `[SlotIndex start, SlotIndex end]`，供 `RVVRegAlloc` / `Greedy RA` 决定哪些向量可以共享物理寄存器 `v0`–`v31`，寄存器不够时自动插入 `vs1r.v`/`vl1r.v` 溢出到栈上；
- 对保留物理寄存器 `TR`（`$t0`–`$t15`）：因为 `RISCVRegisterInfo::getReservedRegs()` 将其标为保留（`MRI.isReserved(Reg) == true`），**`LiveIntervals` 完全跳过它**！它既不计入 `RegPressureTracker` 压力集，也不在冲突图（Interference Graph）里连边。

### 2.2 `RegisterCoalescer`（寄存器合并）与 LMUL 对齐约束
- 在 `examples/demo.ll` 中，函数入口向量参数位于 `$v8`/`$v9`，返回值也约定在 `$v8`；
- `RegisterCoalescer` 成功把 `%4:vr = COPY $v8` 合并掉，因此最终指令直接是 `vtmms.tvv mt0, v8, v9` 与 `vtmv.v.t v8, a2`，零多余 `vmv1r.v` 拷贝；
- 但对浮点矩阵乘的宽寄存器类：
  - `PseudoVTFMM_F16_TVV` 要求 **`VRM2`**（寄存器号必须为 2 的倍数：`v0, v2, v4, ...`）；
  - `PseudoVTFMM_F32_TVV` / `PseudoVTFMM_ALT_TVV` 要求 **`VRM4`**（寄存器号必须为 4 的倍数：`v0, v4, v8, v12, ...`）。
  如果前后指令的对齐约束冲突，合并失败，RA 会被迫插入多寄存器拷贝 `vmv2r.v` / `vmv4r.v` 或整组溢出 `vs4r.v` / `vl4r.v`。

### 2.3 函数调用约定（Calling Convention / `RegMask`）
在 RISC-V psABI 中，普通函数调用指令 `PseudoCALL` 携带一张 **`CSR_ILP32_LP64_RegMask`**：
- 标量 `s0`–`s11` 为 callee-saved（被调用方保存）；
- 向量寄存器 `v0`–`v31` 默认全为 **caller-saved**（调用期间会被破坏），且带向量参数的函数会发射 `.variant_cc` 符号属性（我们在 `gemm_int8_kloop` 实测汇编里已经看到了 `.variant_cc gemm_int8_kloop`）；
- **而 `TR`（`mt0`–`mt15`）目前既不在 callee-saved 集合里，也没有对应的 `RegMask` 位**：一旦跨越非内联 `call`，硬件 tile 寄存器与 `mtype`/`vtype`/`vl` 都应视为被破坏！

### 2.4 为什么 `RISCVPassConfig` 要跑专用的 `createRVVRegAllocPass`？

回顾 `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`（第 457–461 行）：

```cpp
bool RISCVPassConfig::addRegAssignAndRewriteOptimized() {
  addPass(createRVVRegAllocPass(true));
  addPass(createVirtRegRewriter(false));
  addPass(createRISCVInsertVSETVLIPass());
  addPass(createRISCVZvtHazardVerifierPass());
  ...
```

LLVM 24 对 RISC-V 向量寄存器组（`VR`/`VRM2`/`VRM4`/`VRM8`）做了专用的分段分配策略，并把 `RISCVInsertVSETVLI` 紧接在 `VirtRegRewriter` 之后运行——这样 VSETVLI 数据流分析就能看到最终的物理向量寄存器，同时又能被我们刚接入的 `RISCVZvtHazardVerifier` 立即核查。

## 3. 工程契约：当前静态 `TR` 方案的“三条铁律”

在尚未将 `TR` 升级为虚拟可分配寄存器（见 L04.3）之前，上层编译器（如 `triton-coral` / MLIR）和手写算子库必须遵守三条铁律：

1. **Tile 生命周期不可跨非内联函数调用**：在任何 `call` 之前必须 `vtse*` 写回或 `vtdiscard`；
2. **Tile 编号分配权上移到上层编译器（MLIR/Triton）**：由上层 Tiling/Bufferization Pass 统一规划 `mt0`–`mt15` 的槽位（例如 `mt0`/`mt1` 做双缓冲累加器，`mt2`/`mt3` 做输入 tile 缓存），LLVM 后端忠实翻译；
3. **严禁把内部硬编码 `mtN` 的辅助函数混进同一个活跃 Zvt 区间**，除非显式通过模板/宏参数化 tile 编号。

## 4. 可观测验证（Observe）：查看 `VirtRegRewriter` 之后的物理寄存器分配结果

用 `-stop-after=virtregrewriter` 检查 `examples/gemm_int8_16x16.ll` 寄存器分配后的 MIR：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -stop-after=virtregrewriter \
  examples/gemm_int8_16x16.ll -o - | grep -A 30 "body:"
```

你会看到：
- 所有 `%0..%N` 虚拟寄存器已全部替换为物理寄存器（`$x10`–`$x17`、`$v8`、`$v9`）；
- 循环内 `stackSize: 0`，零栈溢出开销；
- `PseudoVTMMS_TVV` 依然保持固定的 `$t0` 与 `$t1`。

## 5. 刻意破坏实验（Break-It Lab）：观察 `VRM4` 寄存器对齐约束

查看 `llvm/test/CodeGen/RISCV/zvt-cpu.ll` 中的 `@test_fp32_matmul`：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -mattr=+zvtf32f32mm \
  -filetype=asm llvm/test/CodeGen/RISCV/zvt-cpu.ll -o - | grep -A 8 "test_fp32_matmul:"
```

观察 `vtfmm.tvv mt2, v8, v12` 中两个源向量寄存器号：`v8` 和 `v12` 都是 **4 的倍数**（`VRM4` 对齐要求）。32 个向量寄存器最多同时容纳 8 个 `VRM4` 活跃张量，一旦超出即触发 `vs4r.v` 溢出——这是矩阵微核必须严格控制寄存器组宽度的物理根源。

## 6. 进阶思考（Deep Dive）

- 如果两个 `PseudoVTMMS_TVV` 使用同一个 `$t0`，且中间没有任何 `vtle`/`vtse`，由于 `$t0` 是保留寄存器且位于 `(ins)`，如果某天有人误删了 `hasSideEffects = 1`，MachineScheduler 会不会把两条写入同一个 `$t0` 的 `vtmms.tvv` 与前面的 `vtzero mt0` 颠倒顺序？（答案：会！因为没有 `$t0` 的显式 `def` 依赖边！）

下一节：面向真实 AI 芯片的进阶设计——给出将静态 `TR` 演进为可分配虚拟 Tile 寄存器的完整 C++ 骨架 → [L04.3 设计可分配 Tile 寄存器](03-designing-allocatable-tile-regs.md)。
