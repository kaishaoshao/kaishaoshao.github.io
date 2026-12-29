# 6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核 `[已验证]`

> **本节解决什么问题**：6.1 节的路线 A（`vector` → LLVM）虽然省心，但标准 MLIR `vector` 方言表达不了 RVV 特色指令（如 `vslideup`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx`）。本节直接用 **路线 B（[CoralRvvIntrinsicsPass.cpp](../../examples/ch06/CoralRvvIntrinsicsPass.cpp)）** 发射 **LLVM 24 可伸缩 `llvm.riscv.*` 内建指令**，并明确它与 **路线 C（[collectives.c](../../examples/ch06/collectives.c)）** 兜底微内核的分工与性能教训。

---

## 一、为什么路线 B（`llvm.intr.riscv.*`）是 RVV 自动生成的关键拼图？

在 LLVM 24 中，直接用 `<riscv_vector.h>` 写一小段 C 用 `clang -S -emit-llvm` 就能拿到锁定版本的精确 intrinsic 签名（`rv32imf_zicsr_zve32f_zvl128b`）：

| RVV 特色指令 | LLVM 24 Intrinsic 名称（基名） | `e32, m2` 向量类型 | 用途 |
| :--- | :--- | :--- | :--- |
| `vsetvli` | `llvm.riscv.vsetvli` | 返回 `i32 vl` | 动态长度 strip-mining（无需定长 `maskedload`） |
| `vle32.v` / `vse32.v` / `vse16.v` | `llvm.riscv.vle` / `llvm.riscv.vse` | `<vscale x 4 x i32>` / `i16` | 可伸缩访存 |
| `vslideup.vi` | `llvm.riscv.vslideup` | `<vscale x 4 x i32>` | Hillis-Steele 并行前缀和（`tl.cumsum`） |
| `vmseq.vx` + `vfirst.m` | `llvm.riscv.vmseq` + `llvm.riscv.vfirst` | `<vscale x 4 x i1>` → `i32` | 首个命中下标（`argmax`/`argmin` 并列破平） |
| `vmerge.vvm` | `llvm.riscv.vmerge` | `<vscale x 4 x i32>` | 掩码选择（复杂 `tl.where` / 非前缀 mask） |
| `vnclip.wx` | `llvm.riscv.vnclip` | `<vscale x 4 x i32>` → `i16` | 饱和右移窄化（第 9 章 INT16/INT8 量化基础） |

关键优势：你不需要重写寄存器分配器或指令调度器，只需要在 MLIR 中发出 `LLVM::CallIntrinsicOp`，`mlir-translate` 会自动补全重载后缀，LLVM `llc` 会自动分配向量寄存器、消除冗余 `vsetvli`、并在偏移 `< 32` 时把 `vslideup` 编码为更紧凑的 **`vslideup.vi`**。

---

## 二、`CoralRvvIntrinsicsPass.cpp` 核心实现

完整源码位于 [examples/ch06/CoralRvvIntrinsicsPass.cpp](../../examples/ch06/CoralRvvIntrinsicsPass.cpp)（已在 `compiler-1` 编译进 `libtriton.so`，暴露为 `coral.passes.add_coral_rvv_intrinsics(pm, lmul=1)`）。它包含 4 个可按 `LMUL=1/2/4` 伸缩的 RVV 算子：

1. **`coral_intr_cumsum_i32(in, out, n)`**：动态 `vsetvli` 循环 + `vslideup.vi` 步长倍增（`1, 2, 4, ... < VLMAX`）完成向量内 Hillis-Steele 前缀和 + `vadd.vx(carry)` 跨 strip 累加；
2. **`coral_intr_find_eq_i32(in, target, n) -> i32`**：`vmseq.vx` + `vfirst.m`，找到返回全局首个命中下标，未命中返回 `-1`；
3. **`coral_intr_select_eq_i32(a, b, target, out, n)`**：`vmseq.vx` + `vmerge.vvm`，无分支向量条件选择；
4. **`coral_intr_nclip_i32_to_i16(in, shift, out, n)`**：`vnclip.wx`（`vxrm=0` 即 `RNU` 就近向上舍入）+ `vse16.v`，验证饱和裁剪 `100000 -> 32767`、`-100000 -> -32768`。

以 `coral_intr_cumsum_i32` 为例，`llc` 实际生成的 **纯标准 RVV 1.0 汇编**（`LMUL=2`，`VLMAX=8`）：

```asm
coral_intr_cumsum_i32:
	li	a3, 0
	li	a4, 0
	beqz	a2, .LBB0_2
.LBB0_1:
	sub	a5, a2, a3
	vsetvli	a5, a5, e32, m2, ta, ma
	vmv.v.i	v8, 0
	slli	a6, a3, 2
	add	a7, a0, a6
	vle32.v	v10, (a7)
	vmv.v.i	v12, 0
	vslideup.vi	v12, v10, 1
	vadd.vv	v10, v10, v12
	vmv.v.i	v12, 0
	vslideup.vi	v12, v10, 2
	vadd.vv	v10, v10, v12
	vslideup.vi	v8, v10, 4
	vadd.vv	v8, v10, v8
	vadd.vx	v8, v8, a4
	add	a3, a3, a5
	add	a6, a1, a6
	slli	a4, a3, 2
	vse32.v	v8, (a6)
	add	a4, a4, a1
	lw	a4, -4(a4)
	bltu	a3, a2, .LBB0_1
.LBB0_2:
	ret
```

与 `coral_intr_find_eq_i32`：

```asm
.LBB1_1:
	sub	a4, a2, a3
	slli	a5, a3, 2
	vsetvli	a4, a4, e32, m2, ta, ma
	add	a5, a0, a5
	vle32.v	v8, (a5)
	vmseq.vx	v10, v8, a1
	vfirst.m	a5, v10
	bgez	a5, .LBB1_4
```

在 `compiler-1` 的 `coral-rvv-sim` 上，以上 4 个算子连同跨 `VLMAX=8` 边界的 `n=11` 前缀和、命中/未命中 `find_eq`、掩码 `select_eq` 与饱和 `nclip` **全部一次精确通过，总计仅 `530` cycles**。

---

## 三、路线 C：`collectives.c` 微内核与小行宽周期教训

[examples/ch06/collectives.c](../../examples/ch06/collectives.c) 保留作为 `BlockLowering::lowerReduceOp()` 的兜底叶子库（并严格遵守 `SKILL.md` 的 `_RUNTIME_EXTRA_SRCS` 约束：测试 `kernel_entry()` 放在 `#ifdef CORAL_STANDALONE_FIXTURE` 内，防止与 `entry.c.in` 链接冲突）。

**实测教训（为什么应该优先走路线 A/B，而不是把所有归约都甩给 `collectives.c`）：**
- 当把 `BlockLowering::lowerReduceOp()` 强行路由到 `collectives.c`（`LMUL=1`，每 4 个元素执行一次水平 `vfred*.vs`）时，虽然数值与 `torch` 精确对齐，但在小行宽算子上周期反而小幅变慢：
  - `02-fused-softmax`：`4688 → 4856c`（`+3.6%`）
  - `05-layer-norm-fwd`：`4873 → 4947c`（`+1.5%`）
  - FlagGems `rms_norm` / `layernorm` / `softmax`：`+3.5%` / `+5.8%` / `+5.3%`
- 对比 6.1 节路线 A 的 `CoralReduceToRvvPass`（`LMUL=2/4` 纵向累加 + 循环外单次水平归约），`N=256 f32 sum` 仅 **`808–904c`**，而 `tl.sum(f32)` 走 Route C 包装调用需 **`2870c`**。

> **工程结论**：通用逐元素和归约走 **Route A**（高 `LMUL` + 多累加器 + 可选 `vfredusum`），RVV 特色指令走 **Route B**（`llvm.intr.riscv.*`），**Route C** 只作为 `u32` 位归约等未接通算子的兜底库或第 7/8 章手写热微内核。

---

## 四、本节验证

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install

# 严格检查 CoralRvvIntrinsicsPass.cpp（-Wall -Wextra -Werror）
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror \
  -isystem "$SDK/include" "$DOCS/examples/ch06/CoralRvvIntrinsicsPass.cpp"
```

## 导航

- 上一节：[6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级](01-vlen-vectorization.md)
- 下一节：[6.3 节：接入 `libtriton.so`、三路线 Live RTL 实测与周期对比验收](03-rvv-acceptance.md)
- 返回：[全书总目录](../../README.md)
