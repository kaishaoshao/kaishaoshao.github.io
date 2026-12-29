# 8.2a 节：ABI v4 变长参数表、FlagGems 适配与 ITCM 实测预算

> **本节定位**：承接 [8.2 节：单核累计验收](02-single-core-acceptance.md)，专门收口超出 ABI v3（8 指针 / 12 标量）上限的多参数算子协议（`NcKernelArgsV4`，56 B 定长头）、FlagTree / FlagGems DTCM 调优适配，以及锁定 LLVM 24 下的 8 KiB ITCM `.text` 实测体积预算。

## 1. 对接 FlagTree / FlagGems 算子库

对接算子库时，先固定算子库版本与算子清单。按算子、dtype、形状布局和前向或反向登记，运行设备回归后再用实际通过数计算覆盖率。

### A. 三项软件侧适配补齐（均已验证）

1. **ABI v4 变长参数表（突破 v3 的 8 指针 / 12 标量上限）**：
   - 完整头文件见 [examples/ch08/abi_v4_table.h](../../examples/ch08/abi_v4_table.h)（已通过 RV32 `clang -Wall -Wextra -Werror` 9 指针入口编译验证）。
   - `NcKernelArgsV4`（56 字节定长头）保持 `program_id[0..2]`（字节偏移 8）、`grid[0..2]`（字节偏移 20）和 `done`（字节偏移 44）与 v2/v3 完全一致，使 Ch03 的 `ContextFieldLowering` **零修改直接复用**；同时以 `bindings_ptr` / `scalars_ptr` 指向连续参数表，彻底解除 9 指针 LayerNorm backward 等算子的形参个数限制。
2. **DTCM 感知的调优配置与 ABI 自动选择（[examples/ch08/flaggems_adapter.py](../../examples/ch08/flaggems_adapter.py)）**：
   - FlagGems 默认 autotune 表面向大显存 GPU（如 `BLOCK_SIZE=4096`、`num_warps=4/8`），直接跑在 32 KiB DTCM 上会溢出。
   - `flaggems_adapter.py` 提供 `CoralTargetConfig`、`clamp_block_size()`（按 32 KiB DTCM 可用预算自动裁剪为最大合法 2 的幂并固定 `num_warps=1`）和 `select_abi_version()`（自动在 v2 → v3 → v4 间切换）。
3. **PyTorch / FlagTree 后端分发层**：
   - 复用 [4.1 节](../ch04-jit-runtime/01-driver-dispatch.md) 的 `CoralDriver` 与 `CoralBackend`，将 `get_active_torch_device()` 与设备张量封装接到 FlagTree 的插件注册规范，即可把上层 FlagGems Python 算子直接分发到 Coral 编译与执行链路。

```bash
# 运行 FlagGems 适配器自检（验证 ABI v2/v3/v4 自动选择与 32 KiB DTCM 块裁剪）
python3 -B docs/codex/triton-coral/examples/ch08/flaggems_adapter.py
```

### B. 固定硬件边界下的纯软件应对策略汇总

| 固定硬件边界 | 编译器与运行时侧纯软件应对方式 |
| --- | --- |
| **ITCM 8 KiB** | `make_elf()` 对 `libcoral_math.a` 开启 `-ffunction-sections` + `ld.lld --gc-sections`，仅链接本次 kernel 实际调用的函数，并控制循环展开；若仍吃紧，可按 [8.5 节](05c-opt-entry-and-qdq.md#8-优化七零-entryc-的-ir-级裸机入口包装与内联coralkernelentrypasscpp) 启用 IR 级 `CoralKernelEntryPass`（或按 [12.2 节](../ch12-multicore-memory/02-profiling-baseline.md#6-进阶优化入口层内联与-ir-级包装thinlto-与-coralkernelentrypass) 开启 ThinLTO）。 |
| **DTCM 32 KiB** | 用 `clamp_block_size()` 缩小单块尺寸，大张量交由 [第 10 章 `coral_mem`](../ch10-single-core-memory/03-dma-ordering-visibility.md) 显式 DMA 切块进出 DTCM。 |
| **无原生 FP16/超越指令** | 超越函数经 `ConvertMathToLibmPass` + `libdevice.py` 收口到 [8.1 节 `libcoral_math.a`](01-type-op-extension.md)；FP16 点积经 [7.2 节 `coral.tile_mma`](../ch07-matrix-zvt/02-coral-dialect.md) 路由到 `HalfMatmul.c` 软件基线。 |
| **9+ 指针形参算子** | `select_abi_version()` 自动切入 `NcKernelArgsV4` 变长参数表；锁式反向若目标不支持跨核原子则拆分为两阶段无锁规约。 |

### B2. 真实上游 `FlagOpen/FlagGems`（`1636f35`）Live RTL 实测表（10/10 全通过）

在 `compiler-1`（`b8e242b8de`）浅克隆上游 `FlagOpen/FlagGems`（`src/flag_gems/ops/`）后，直接抽取原始 `@triton.jit` 源码通过 `triton-coral` 编译并在 `coral-rvv-sim` 上实测（对应本仓 [test_upstream_flaggems_rtl.py](../../examples/ch08/test_upstream_flaggems_rtl.py)）：

| 上游算子 | 规模 / 协议 | `.text / .bss` | `max_err` | `cycles / insns` | 真实命中的 RVV / RV32 指令 |
| --- | --- | ---: | ---: | ---: | --- |
| `relu.py::relu_forward` | `N=32`, v2 | `256 B / 0 B` | `9.54e-08` | `475 / 281` | `vle32.v, vmerge.vvm, vse32.v, vsetivli, vsetvli` |
| `add.py::add_func` | `N=32`, v2 | `256 B / 0 B` | `1.91e-07` | `543 / 299` | **`vfadd.vv`**, `vle32.v, vse32.v, vsetivli, vsetvli` |
| `abs.py::abs_func` | `N=32`, v2 | `1024 B / 0 B` | **`0.00e+00`** | `3621 / 2690` | `vle32.v, vle8.v, vse32.v, vsetvli` |
| `gelu.py::gelu_none` | `N=32`, v2 | `4864 B / 0 B` | `1.69e-07` | `13800 / 9434` | **`vfadd.vv, vfmul.vv`**, `vle32.v, vle8.v, vse32.v` + `f*.s` |
| `rms_norm.py::rms_norm_kernel` | `2×16`, v3 | `2048 B / 0 B` | `8.88e-08` | `12449 / 9356` | **`vfredosum.vs, vfmul.vv`**, `vle32.v, vle8.v, vse32.v` + `f*.s` |
| `layernorm.py::layer_norm_persistent_kernel` | `2×16`, v3 | `2304 B / 0 B` | `1.26e-07` | `14520 / 10322` | **`vfredosum.vs, vfadd.vv, vfmul.vv, vfsub.vv`**, `vle32.v, vle8.v, vse32.v` + `f*.s` |
| `softmax.py::softmax_kernel_inner` | `2×17`, v2 | `4864 B / 0 B` | `1.03e-07` | `14402 / 9868` | **`vfredmax.vs, vfredosum.vs, vfsub.vv, vfdiv.vv, vmerge.vvm`** + `f*.s` |
| `exp.py::exp_func` | `N=32`, v2 | `4352 B / 0 B` | `1.36e-05` | `9336 / 6682` | `vle32.v, vle8.v, vse32.v` + `f*.s`（`expf` 标量） |
| `sin.py::sin_func` | `N=32`, v2 | `4352 B / 0 B` | `1.04e-04` | `8971 / 6412` | `vle32.v, vle8.v, vse32.v` + `f*.s`（`sinf` 标量） |
| `cos.py::cos_func` | `N=32`, v2 | `4352 B / 0 B` | `1.57e-04` | `9238 / 6482` | `vle32.v, vle8.v, vse32.v` + `f*.s`（`cosf` 标量） |

> **39 算子 Live RTL 自动普查汇总**（脚本：[examples/ch08/run_operator_census_rtl.py](../../examples/ch08/run_operator_census_rtl.py)，远程提交 `59881b1913`）：
> - `official`（官方 Triton `01/02/03/04(_dropout+_seeded)/05/07`）：**7 / 7 PASS（100.0%）**
> - `flaggems_1u`（上游单目浮点）：**16 / 19 PASS（84.2%）**
> - `flaggems_2f`（上游双目浮点）：**4 / 6 PASS（66.7%）**
> - `flaggems_i32`（上游整数位运算）：**4 / 4 PASS（100.0%）**
> - `flaggems_row`（上游 `rms_norm` / `layernorm` / `softmax`）：**3 / 3 PASS（100.0%）**
> - **总计：34 / 39 PASS（87.2%）**（其中 5 个 `FAIL` 多为脚本包装/函数名匹配问题：`sub_func` 缺 `alpha`、`silu` 命中 Python `lambda` 版 `div_rn`、`mul.py` 误抓 `_widen_fp8`，其余为 `neg`/`tanh`）。
>
> **全量上游 `FlagOpen/FlagGems`（`1636f35`）自动化普查 v2（补齐 `coral_libm.c` 扩展 + `softfp_builtins.c` + `f32↔i32 bitcast` + `-ffunction-sections` 后）**（远程提交 `890e9530db`）：
> - **PASS（逐元素 Live RTL）**：从 `116 / 231`（`50.2%`）提升至 **`132 / 231`（`57.1%`，`+16` 新增、`-0` 回归）**！
> - **加上 3 个独立行归约 kernel（`rms_norm` / `layernorm` / `softmax`）**：共 **135 个真实上游 FlagGems 算子在 `coral-rvv-sim` RTL 上跑通**；
> - **新增通过**：`angle_func`、`arccos_kernel`、`trunc_div_func`（×3）、`exponential.py::{paste_u64,safe_poly_log7_f32,safe_poly_log_f32}`、`flash_kernel::u64_from_lohi`、`gelu_tanh`、`ldexp_func`、`signbit_func`、`special_modified_bessel_k1`、`special_shifted_chebyshev_polynomial_t`（×2）、`tan_func`；
> - **附带收益**：`-ffunction-sections` + `--gc-sections` 使每个含 math 算子 ELF 体积骤降 **~3.4 KiB**（如 `asin.py`: `9788 → 6432 B`，`special_modified_bessel_k1` 从 ITCM 溢出转为通过），`__fixunssfdi` / `__floatundisf` 未定义符号清零（`ITCM_OVERFLOW: 3 → 2`，`UNDEF_SYM: 2 → 0`）；14 项扩展 `libm` + `softfp` 数值测试在 RTL 上 **`max_err=4.62e-05`**。
>
> **全量上游 `FlagOpen/FlagGems`（`1636f35`）自动化普查 v3（补齐模块级 `tl_extra_shim` 别名与同文件 `@triton.jit` helper 提取后）**（远程提交 `989fe51d59`）：
> - **PASS（逐元素 Live RTL）**：从 `132 / 231`（`57.1%`）跃升至 **`165 / 231`（`71.4%`，`+33` 新增）**！加上 3 个独立行归约 kernel（`rms_norm` / `layernorm` / `softmax`）共 **168 个真实上游 FlagGems 算子在 `coral-rvv-sim` RTL 上跑通**（耗时 `260.6s`）。
> - **剩余 66 项失败分类**：`MLIR_LOWER_FAIL: 37`、复数 tuple（`c_*` 等）`25`、`ITCM_OVERFLOW: 3`（`special_airy_ai` / `special_legendre_polynomial_p` / `special_log_ndtr`）、`RTL_TIMEOUT: 1`（`special_gammaln`）。
>
> **补充实现与精度验收（远程提交 `5ea3becb0d`，`RemFOp -> fmodf` + `isnan`/`isinf`/`erfcx`/`nextafter` + 结构化 31 个 `math.*` Op）**：
> - 定向复测新增通过 **9 / 9** 个此前失败的真实上游 FlagGems 算子（`isinf`/`isnan`/`isneginf`/`isposinf`/`rem_tt`/`rem_ts`/`rem_st`/`special_erfcx`/`nextafter`），合计 **`174 / 231`（`75.3%`）**（加 3 个独立 row kernel 共 **177 个**）。
> - [test_flaggems_accuracy_and_structured_rtl.py](../../examples/ch08/test_flaggems_accuracy_and_structured_rtl.py) 补齐真实数值精度断言（Live `coral-rvv-sim` RTL）：`relu`（`structured 175c` vs `direct 281c`, `err=9.5e-08`）、`sigmoid`（`err=7.6e-07`）、`silu`（`err=5.5e-07`）、`tanh`（`err=5.0e-08`）、`erfcx`（`err=5.3e-06`）、`remainder`（`structured 1581c` vs `direct 2432c`, `err=1.4e-07`）、`nextafter`（**f32 精确 `err=0.0e+00`**）、`isnan`/`isinf`（逐位全中）。
>
> **v1 基线普查记录**（脚本：[examples/ch08/run_flaggems_full_census.py](../../examples/ch08/run_flaggems_full_census.py)，远程提交 `fe30ef7656`，耗时 `116.1s`）：
> - 仓库盘点：`1,138` 个 `.py` 文件、`3,273` 个顶层 `@triton.jit` 定义（`2,414` 个独立 `load/store` kernel、`628` 个反向/helper/多参跳过、**`231` 个可自动化测试的逐元素算子**）。
> - **实测结果（真正编译 RV32V ELF + `coral-rvv-sim` Live RTL 执行 `done==1`）**：
>   - 逐元素算子：**`116 / 231 PASS`（`50.2%`）**、`115 / 231 FAIL`（`49.8%`）
>   - 加上 3 个独立行归约 kernel（`rms_norm` / `layernorm` / `softmax`）：**共 119 个真实上游 FlagGems 算子在 `coral-rvv-sim` RTL 上跑通**（含 `silu`/`gelu_none`/`sigmoid`/`celu`/`glu`/`log_sigmoid`/`rrelu`/`expm1`/`log1p`/`log10`/`cosh`/`asinh`/`special_ndtr`/`special_modified_bessel_k0`/`special_spherical_bessel_j0`/`special_xlogy` 等）。
> - **115 个 `FAIL` 精确归类**：
>   - `47` 个：脚本隔离抽取时缺少上游模块级 import / 签名参数
>   - `20` 个：复数 math（`c_*` tuple）
>   - `20` 个：缺少冷门 `libdevice` / math 函数（`acos`/`atan`/`tan`/`sinh`/`pow`/`hypot` 等）
>   - `8` 个：`FP64`（CoralNPU `Zve32f` 无 FP64 ALU）
>   - `7` 个：`special_*` 依赖缺失的内部 helper
>   - `4` 个：缺少模块常量/helper（`copysign`/`nextafter`/`signbit`）
>   - `3` 个：**`ITCM_OVERFLOW`**（超出 `8 KiB ITCM`：`special_airy_ai`/`legendre_p`/`modified_bessel_k1`）
>   - `2` 个：`isneginf`/`neg` 模块导入或签名问题
>   - `2` 个：`mish`/`tanh` 缺 `tanh` helper/常量
>   - `2` 个：缺 soft-fp 运行时符号（`__fixunssfdi`、`__floatundisf`）
>
> **当前仍未覆盖的上游 `FlagGems` 类别**：9+ 指针反向算子（待接 ABI v4）、`fp16`/`bf16`/`fp8`/`fp64` 算术、2D `reduce(axis=0/1)`/`trans`/`reshape`、`gather`/`scatter`/原子操作、以及其余冷门 `libdevice` 函数。

### C. 8 KiB ITCM 实测 `.text` 体积预算表（锁定 LLVM 24 RV32IMF）

很多开发者担心 8 KiB ITCM 装不下数学库和融合算子。下面是用锁定 LLVM 24 工具链（`--target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax`，含 `start.S`、`link.ld` 的 256B 对齐以及 [coral_libm.c](../../examples/ch08/coral_libm.c) + [PortableWorkloadLeaves.c](../../examples/ch08/PortableWorkloadLeaves.c)）实测 `llvm-size` 得到的 `.text` 字节数对照：

| 代表算子 | `-O2` + `--gc-sections`（推荐） | `-O2` 不带 `--gc-sections` | `-Os` 不带 `--gc-sections` | 占 8 KiB ITCM 比例（推荐配置） |
| --- | :---: | :---: | :---: | :---: |
| `scalar_add` | **256 B** | 5120 B（62.5%） | 3584 B | **3.1%** |
| `fp32_vector_add` | **256 B** | 5120 B（62.5%） | 3584 B | **3.1%** |
| `layernorm`（2-pass + `sqrtf`） | **512 B** | 5376 B（65.6%） | 3840 B | **6.3%** |
| `fused_softmax`（调 `expf`） | **768 B** | 5376 B（65.6%） | 3584 B | **9.4%** |
| `gelu`（调 `erff`） | **768 B** | 5120 B（62.5%） | 3584 B | **9.4%** |
| `fp16_matmul`（调 `coral_dot_f16_f32`） | **768 B** | 5120 B（62.5%） | 3584 B | **9.4%** |

> **关键结论**：
> 1. **必须开启 `-ffunction-sections` + 静态库归档 + `ld.lld --gc-sections`**：如果不裁剪，整包链接 `coral_libm.o` + `PortableWorkloadLeaves.o` 就会直接吃掉 **5.1–5.4 KiB（>65% ITCM）**，稍加循环展开就会报 `section '.text' will not fit in region 'ITCM'`。
> 2. **开启裁剪后空间极其充裕**：单个融合算子（含 `expf`/`erff`/`sqrtf` 或 FP16 点积叶函数）仅占 **512–768 B（<10% ITCM）**；若超复杂算子仍逼近 8 KiB，可依次启用 `-Os`、`-fno-unroll-loops`，以及 [12.2 节](../ch12-multicore-memory/02-profiling-baseline.md#6-进阶优化入口层内联与-ir-级包装thinlto-与-coralkernelentrypass) 的 ThinLTO / `CoralKernelEntryPass`。

下一节在 FP32 路线接入 Softmax、Dropout 与 LayerNorm：[8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md)。

## 完整的 ABI v4 设备头文件

在设备 runtime 中加入这份头文件。设备入口只在版本、大小和记录类型通过检查后读取变长参数表。第 4 章的 v2/v3 路径保留各自的入口与验证用例。

```c
#ifndef CORAL_ABI_V4_TABLE_H
#define CORAL_ABI_V4_TABLE_H

#include <stddef.h>
#include <stdint.h>

/* ABI v4（可扩展参数表协议）：
 * 解决 FlagGems / 官方教程中超过 v3 容量上限（8 指针 + 12 标量）的多参数算子
 * （例如 05-layer-norm.py 锁式反向需要 9 个指针形参）。
 *
 * 布局兼容约定：
 * - word 0..7 (byte 0..31)：与 ABI v2/v3 完全一致！
 *     abi (0), size (4), program_id[0..2] (8..16), grid[0..2] (20..28)
 *   因此 Ch03 的 ContextFieldLowering（offset word 2 / word 5）零修改直接复用！
 * - bindings_ptr / scalars_ptr 指向紧随其后（例如 DTCM 0x10040 起）或共享 SRAM 中的
 *   连续 uint32_t 数组，支持任意数量的指针与标量形参。
 */
#define NC_KERNEL_ABI_V4 4u

typedef struct {
  uint32_t abi;           /* 固定为 NC_KERNEL_ABI_V4 (4) */
  uint32_t size;          /* 固定为 sizeof(NcKernelArgsV4) == 56 */
  uint32_t program_id[3]; /* byte 8..16（与 v2/v3 偏移完全一致） */
  uint32_t grid[3];       /* byte 20..28（与 v2/v3 偏移完全一致） */
  uint32_t core_id;       /* byte 32 */
  uint32_t binding_count; /* byte 36：实际指针参数个数（无 8 上限） */
  uint32_t scalar_count;  /* byte 40：实际 32 位标量参数个数（无 12 上限） */
  uint32_t done;          /* byte 44：完成槽设备地址（与 v3 偏移一致） */
  uint32_t bindings_ptr;  /* byte 48：uint32_t[binding_count] 设备地址 */
  uint32_t scalars_ptr;   /* byte 52：uint32_t[scalar_count] 设备地址 */
} NcKernelArgsV4;

_Static_assert(sizeof(NcKernelArgsV4) == 56, "unexpected v4 header size");
_Static_assert(offsetof(NcKernelArgsV4, program_id) == 8, "v4 program_id offset drift");
_Static_assert(offsetof(NcKernelArgsV4, grid) == 20, "v4 grid offset drift");
_Static_assert(offsetof(NcKernelArgsV4, done) == 44, "v4 done offset drift");

/* 辅助读取函数：供 entry_codegen.py 在 ABI v4 下生成的 kernel_entry() 使用。 */
static inline uint32_t coral_v4_binding(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->bindings_ptr;
  return table[index];
}

static inline uint32_t coral_v4_scalar(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->scalars_ptr;
  return table[index];
}

#endif /* CORAL_ABI_V4_TABLE_H */
```

## 单算子快速实测 CLI（`run_one_flaggems.py`，`579f898286` Fresh Live RTL）

如果只想单独编译并验证某一个真实上游 `FlagGems` 算子（零环境变量、真实 `torch.Tensor`、自动加载 `FlagGems/src/flag_gems/ops/*.py` 并在 `coral-rvv-sim` RTL 上与 PyTorch 参考对比），直接运行（[同步副本](../../examples/ch08/run_one_flaggems.py)）：

```bash
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py --list
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py relu
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py silu --n 64
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py --all
```

`compiler-1 @ 579f898286`（与 `a8ac24c6af` 编译器代码完全一致）`--all` 实测 **9/9 PASS**：`relu`（`180c`, `err=0.00e+00`）、`add`（`194c`, `err=0.00e+00`）、`rms_norm`（`6649c`, `err=0.00e+00`）、`softmax`（`9144c`, `err=5.96e-08`）、`layernorm`（`9151c`, `err=2.98e-07`）、`silu`（`10379c`, `err=2.38e-07`）、`sigmoid`（`10930c`, `err=4.77e-07`）、`tanh`（`12576c`, `err=1.09e-06`）、`gelu`（`13962c`, `err=3.58e-07`）。

---

## 导航

- 上一节：[8.2 节：单核累计验收、ABI v4 变长参数与 FlagGems 算子适配](02-single-core-acceptance.md)
- 下一节：[8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
