# L04.2 物理寄存器在 `LiveIntervals`、Coalescing 与调用约定（ABI）中的语义

## 1. 现场问题（Symptom）：如果两个内联函数都硬编码用了 `mt0`，会发生什么？

想象一个非常真实的 AI 算子场景：
- 函数 `gemm_tile_a()` 内部写了 `vtzero(0)` 和 `vtmms(0, ...)`；
- 调用者 `fused_mlp()` 正在用 `mt0` 累加主分支，中途调了一次 `gemm_tile_a()`（或者经过 `-O2` 内联）；
- 结果：**没有编译报错，但 `mt0` 的累加值被静默覆盖，模型推理精度直接雪崩！**

这就是当前“静态 `ImmArg` + 保留物理寄存器 `TR`”方案在工程落地时必须正视的边界。

## 2. 底层原理（Under the Hood）：三个后端子系统如何看待 `TR` 与 `VR`

### 2.1 `LiveIntervals`（活跃区间分析）
- 对向量操作数 `%4:vr`（来自 `VR`/`VRM2`/`VRM4`）：`LiveIntervals` 为其计算精确的 `[SlotIndex start, SlotIndex end]`，供 `Greedy RA` 决定哪些向量可以共享物理寄存器 `v0`–`v31`，寄存器不够时自动插入 `vs1r.v`/`vl1r.v` 溢出到栈上；
- 对保留物理寄存器 `TR`（`$t0`–`$t15`）：`MRI.isReserved(Reg)` 为真，**`LiveIntervals` 完全跳过它**！它既不会产生寄存器压力计数，也不会在寄存器冲突图（Interference Graph）里画边。

### 2.2 `RegisterCoalescer`（寄存器合并）
- 在 `examples/demo.ll` 中，函数入口向量参数在 `$v8`/`$v9`，返回值也约定在 `$v8`；
- `RegisterCoalescer` 成功把 `%4:vr = COPY $v8` 合并掉，因此最终生成的指令直接是 `vtmms.tvv mt0, v8, v9` 与 `vtmv.v.t v8, a2`，零多余 `vmv1r.v` 拷贝！
- 但注意：对 `VRM2`（FP16 `PseudoVTFMM_F16_TVV`）和 `VRM4`（FP32 `PseudoVTFMM_F32_TVV`），RVV 要求寄存器号按 LMUL 对齐（`VRM2` 只能是偶数 `v0/v2/v4...`，`VRM4` 只能是 4 的倍数 `v0/v4/v8...`）。如果合并失败，RA 会插入多寄存器拷贝 `vmv2r.v` / `vmv4r.v`。

### 2.3 函数调用约定（Calling Convention / `RegMask`）
在 RISC-V psABI 中，普通函数调用指令 `PseudoCALL` 携带一张 **`CSR_ILP32_LP64_RegMask`**：
- 标量 `s0`–`s11`（callee-saved）在调用后保持不变；
- 向量寄存器 `v0`–`v31` 默认全部是 **caller-saved**（调用者保存，调用期间会被破坏）；
- 带有向量参数的函数会带有 `.variant_cc` 标记（我们在 `gemm_int8_kloop` 的实测汇编里已经看到了 `.variant_cc gemm_int8_kloop`！）；
- **而 `TR`（`mt0`–`mt15`）目前没有纳入任何标准 CallingConv 的 callee-saved 集合**：这意味着**跨越任意非内联函数调用，硬件 tile 寄存器的内容都应视为已被破坏（Caller-Clobbered）**！

## 3. 工程契约：当前静态 `TR` 方案的“三条铁律”

在尚未将 `TR` 升级为虚拟可分配寄存器（见 L04.3）之前，上层编译器（如 `triton-coral` / MLIR）和手写算子库必须遵守三条铁律：

1. **Tile 生命周期不可跨非内联函数调用**：在任何 `call` 之前必须 `vtse*` 写回或 `vtdiscard`；
2. **Tile 编号分配权上移到上层编译器（MLIR/Triton）**：由上层 Tiling/Bufferization Pass 统一规划 `mt0`–`mt15` 的槽位（例如 `mt0`/`mt1` 做双缓冲累加器，`mt2`/`mt3` 做输入 tile 缓存），LLVM 后端只负责忠实翻译；
3. **严禁把未带 `alwaysinline` 且内部使用硬编码 `mtN` 的辅助函数混进同一个活跃 Zvt 区间**。

## 4. 可观测验证（Observe）：查看 `RVVRegAlloc` 之后的物理寄存器分配结果

用 `-stop-after=virtregrewriter` 检查 `examples/gemm_int8_16x16.ll` 寄存器分配后的 MIR：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -stop-after=virtregrewriter \
  examples/gemm_int8_16x16.ll -o - | grep -A 25 "body:"
```

你会看到：
- 所有 `%0..%N` 虚拟寄存器已全部替换为物理寄存器（`$x10`–`$x17`、`$v8`、`$v9`）；
- 循环内没有产生任何栈帧开销（`stackSize: 0`）或寄存器溢出；
- `PseudoVTMMS_TVV` 依然保持固定的 `$t0` 与 `$t1`。

## 5. 刻意破坏实验（Break-It Lab）：观察 `VRM4` 寄存器对齐约束

查看 `llvm/test/CodeGen/RISCV/zvt-cpu.ll` 中的 `@test_fp32_matmul`，运行：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -mattr=+zvtf32f32mm \
  -filetype=asm llvm/test/CodeGen/RISCV/zvt-cpu.ll -o - | grep -A 8 "test_fp32_matmul:"
```

观察 `vtfmm.tvv mt2, v8, v12` 中两个源向量寄存器号：`v8` 和 `v12` 都是 **4 的倍数**（`VRM4` 对齐要求）！如果硬件只配了 32 个向量寄存器，一个函数里同时活跃 8 个 `VRM4` 张量就会耗尽全部向量寄存器并触发栈溢出——这正是矩阵微核设计必须严格控寄存器压力的物理原因。

## 6. 进阶思考（Deep Dive）

- 如果上层 `triton-coral` 想让 LLVM 后端自己负责 16 个 Tile 寄存器的生命周期管理、冲突消解和自动溢出（类似 Intel AMX 的 `x86_amx` 类型与 `TileRegister` 分配），后端需要做哪些架构级改造？下一节我们给出完整蓝图。

下一节：面向真实 AI 芯片的进阶设计——如何把静态 `TR` 演进为可分配虚拟 Tile 寄存器 → [L04.3 设计可分配 Tile 寄存器](03-designing-allocatable-tile-regs.md)。
