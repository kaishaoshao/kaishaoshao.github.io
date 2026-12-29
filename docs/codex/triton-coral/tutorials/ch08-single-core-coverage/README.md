# 第 8 章：单核覆盖、FlagGems 实测与编译器优化总收口（阶段 S9）

在 [第 6 章（RVV 三路线自动代码生成）](../ch06-vector-rvv/README.md) 与 [第 7 章（纯 Zvt 矩阵后端）](../ch07-matrix-zvt/README.md) 打通核心向量/矩阵能力后，本章完成**官方单核阶段的综合验收与性能优化收口**：

1. **算子与数学库补齐（8.1 / 8.3 / 8.4）**：以零依赖 `coral_libm.c` + `libdevice.py` + `softfp_builtins.c` + `freestanding_mem.c` 补齐超越函数与运行时符号；
2. **协议与生态验收（8.2 / 8.2a）**：验收官方 Triton `01–11` 与真实上游 `FlagOpen/FlagGems`（`1636f35`），并给出 `ABI v4` 变长参数表与 `8 KiB ITCM` 实测预算；
3. **8 个单核 MLIR 优化 Pass 实测（8.5 / 8.5a–c）**：给出 `check_optimizations.py`（LLVM 24 零警告编译 + IR/`FileCheck`）与 `bench_opt_passes_rtl.py`（**真实 `coral-rvv-sim` Verilator RTL 成对前后周期对照**）。

> **代码索引与一键映射**：本章 40 个示例与基准脚本按四类索引在 **[examples/ch08/README.md](../../examples/ch08/README.md)**，与 `triton-coral/third_party/coral/`（`lib/Transforms/CoralOpt/`、`backend/runtime/`、`unittest/L08/`）保持 **1:1 映射**。

## 一、官方 Triton 算子与 FlagGems 实测汇总（`compiler-1 @ 579f898286`）

> 以下数据均在远程独立验证环境 `compiler-1:/home/compiler-1/work/coral-tutorial-verify/triton-coral`（分支 `tutorial-verify`，提交 `579f898286` → `origin/coral-tutorial-v1`）与锁定 LLVM 24 + `coral-rvv-sim` Verilator RTL 上实测或引用本分支已锁定的验收提交：

### 1. 官方 `python/tutorials/` 状态矩阵

| 官方教程算子 | 编译 / RTL 状态 | 实测摘要与路线说明 |
| --- | --- | --- |
| `01-vector-add.py`（`add_kernel`） | **PASS（Live RTL, RVV）** | Ch06 Route A/B `199` cycles；Ch08 `vec_add_s (N=37, B=64)` `direct 448c → structured 209c (2.14×)`, `err=0.0` |
| `02-fused-softmax.py`（`softmax_kernel`） | **PASS（Live RTL）** | 接 `coral_libm.c` + 1D 归约：`3×17`, `10240 B`, `max_err=1.03e-07`, `21874c` |
| `03-matrix-multiplication.py`（`matmul_kernel`） | **PASS（Live RTL + Zvt ELF）** | 默认无 `-DZVT_ON` 模拟器走 RVV `vfmacc.vf`（`16×16×16`: `114051 → 66522c`, `1.71×`, `err=0.00`）；纯 Zvt 路线 5 dtype 代码生成见 [7.4 节](../ch07-matrix-zvt/04-zvt-acceptance.md)（`6/6 PASS`） |
| `04-low-memory-dropout.py`（`_dropout` / `_seeded_dropout`） | **PASS（Live RTL / ELF）** | `_dropout`：`core0_gallery.py` 4/4 PASS；`_seeded_dropout`：`6256 B` RV32IMF ELF（Philox 10 轮 RNG） |
| `05-layer-norm.py`（`_layer_norm_fwd_fused`） | **PASS（Live RTL, ABI v3）** | `2×16`: `9484 B`, `max_err=1.69e-07`, `27045c`（依赖 `freestanding_mem.c` `memset`/`memcpy`） |
| `07-extern-functions.py`（`asin_kernel`） | **PASS（Live RTL）** | `N=37`: `9468 B`, `max_err=6.76e-05`, `8511c`（接 `libdevice.py` + `coral_libm.c`） |
| `06-fused-attention.py` | **不支持（硬件/架构边界）** | 依赖 TMA descriptor、`float8`、2D online softmax 及超 32 KiB DTCM 工作集 |
| `08/09/10`（Grouped/Persistent/Block-Scaled GEMM） | **不支持（硬件/架构边界）** | 依赖 TMA descriptor、`float8`/`fp4`、`tl.dot_scaled` 或持久化 `tl.range` |
| `11-programmatic-dependent-launch.py` | **不支持（硬件限制）** | 依赖 Hopper PDL 异步栅栏指令（仅禁用 PDL 分支可用） |

### 2. 上游 `FlagOpen/FlagGems`（`1636f35`）最新 Live RTL 实测（`run_one_flaggems.py --all`: **9/9 PASS**）

| 真实上游算子 | 周期 `core_cycles` | 最大误差 `max_err` |
| --- | ---: | ---: |
| `relu` | `180` | `0.00e+00` |
| `add` | `194` | `0.00e+00` |
| `rms_norm` | `6649` | `0.00e+00` |
| `layernorm` | `9151` | `2.98e-07` |
| `softmax` | `9144` | `5.96e-08` |
| `silu` | `10379` | `2.38e-07` |
| `sigmoid` | `10930` | `4.77e-07` |
| `tanh` | `12576` | `1.09e-06` |
| `gelu` | `13962` | `3.58e-07` |

> 全量 231 个上游逐元素算子自动化普查已完成 `174 / 231`（`75.3%`）+ 3 个独立 row kernel = **177 个真实算子在 `coral-rvv-sim` RTL 上跑通**（详见 [8.2a 节](02a-abi-v4-and-flaggems.md#b2-真实上游-flagopenflaggems1636f35live-rtl-实测表1010-全通过)）。

### 3. 中端结构化管线与 `CoralOpt` 实测亮点（`579f898286` Fresh Live RTL）

- **`test_coral_opt_and_dialects_e2e.py`**：**6/6 PASS**（`CORAL_ENABLE_OPT=1 + CORAL_ENABLE_RVV=1` Live RTL: `cycles=174, insns=108, err=0.0e+00`）。
- **`test_structured_pipeline_rtl.py`**（`direct` vs `structured + SliceFusion`，全部 `err=0.0e+00`）：
  - `vec_add_s (N=37, BLOCK=64)`：`448c/315i/5536B → 209c/119i/5792B`（**2.14×**）
  - `vec_add_s (N=100, BLOCK=128)`：`819c/587i/5536B → 365c/215i/5792B`（**2.24×**）
  - `fused_chain_s (N=100, BLOCK=128)`：`1476c/852i/5796B → 618c/294i/5796B`（**2.39×**，`linalg.generic 4 → 1`）
- **`bench_opt_passes_rtl.py`（`Opt1–Opt8` 成对 Live RTL 前后对照）**：**8/8 PASS**——`Opt1 Fusion 1.72×`、`Opt3 MemReuse 1.29×`、`Opt4 Pack LICM 1.05×`、`Opt5 SW Pipe 1.65×`、`Opt6 Loop Interchange 1.62×`、`Opt7 Entry Inline 1.14×`、`Opt8 QDQ Fusion 5.61×`；`Opt2 DTCM Tiling` 在 `16×16×16` 小块上为 **`0.34×`**（如实揭示单周期 SRAM 下显式 copy 的代价，它的真正价值是将 `64×64` 工作集 `80 KiB → 2 KiB` 防止溢出）。完整数据表见 [8.5 节](05-single-core-optimizations.md)。

> **当前主线真实边界（不再含糊）**：
> - `Ch06` 的 RVV 自动向量化/归约与 `Ch07` 的 `CoralZvtIntrinsicsPass` / `LowerCoralTile` **均已接入 `triton-coral` 主线**（不再只是离线原型）；
> - 本章 `Opt1–Opt8` 的 10 个 `.cpp` 文件也已编译进 `third_party/coral/lib/Transforms/CoralOpt/`；
> - 尚未默认开启/收口的部分：`ABI v4` 变长参数表（`9+` 指针反向 kernel）、`06/08/09/10/11` 中的 TMA/`float8`/PDL 硬件限制特性，以及 G9 形式化 `g9.json` 覆盖表里的全部负例边界（详见 8.1/8.2）。

## 二、本章小节目录

- [8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子](01-type-op-extension.md) `[部分已验证]`：`coral_libm.c` / `libdevice.py` / `ExternElementwiseLowering` 已 Live RTL 实测；扩展类型与全量负例按 `S9` 覆盖表收口。
- [8.2 节：单核累计验收与官方教程盘点](02-single-core-acceptance.md) `[部分已验证]`：固定 Triton 版本 API 盘点与 G9 覆盖表核销流程。
- [8.2a 节：ABI v4 变长参数表、FlagGems 适配与 ITCM 实测预算](02a-abi-v4-and-flaggems.md) `[已验证]`：`NcKernelArgsV4`（56 B）、`FlagOpen/FlagGems` **9/9** CLI 与 **174/231** 普查、8 KiB ITCM 裁剪实测表。
- [8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md) `[已验证]`：三类核心工作负载在 `compiler-1` 上全部跑通 Live RTL（反向锁式/9 指针待接 ABI v4）。
- [8.4 节：补齐 FP16 点积与官方矩阵工作负载](04-fp16-dot-and-attention.md) `[部分已验证]`：FP16 软件参考与 `03-matmul` 已验证（纯 Zvt `f16/bf16` 路径见 Ch07）；Attention/Grouped GEMM 待补 TMA 等效分块。
- [8.5 节：单核编译器进阶优化总览与 Live RTL 前后对照](05-single-core-optimizations.md) `[已验证]`：8 个优化 Pass 的**真实 RTL `core_cycles` 对照表**、`CORAL_PIPELINE=structured` `2.14×–2.39×`、`check_optimizations.py` 与 `bench_opt_passes_rtl.py` 一键复现。
  - [8.5a 节：算子融合、DTCM 自动 Tiling 与静态内存复用（Pass 1–3）](05a-opt-fusion-tiling-memory.md)
  - [8.5b 节：Layout/Packing 外提、软件流水与 RVV 循环交换（Pass 4–6）](05b-opt-layout-pipelining-interchange.md)
  - [8.5c 节：零 `entry.c` IR 级入口包装与 INT8 QDQ 融合（Pass 7–8）](05c-opt-entry-and-qdq.md)

## 导航

- 上一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 下一章（官方单核收官）：[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)
- 返回：[全书总目录](../../README.md)
