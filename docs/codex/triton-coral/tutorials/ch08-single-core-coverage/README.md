# 第 8 章：补齐单核语法与累计验收（阶段 S9）

按单核覆盖表逐项补齐类型、算子与官方 Triton 教程工作负载（FP32 Vector Add、Softmax、Dropout、LayerNorm、FP16 Dot/Attention），收口 G9 单核门禁。

> **可运行性**：`examples/ch08/` 的 19 项 RV32/QEMU 参考可直接运行；G9 的正式验收需要正式编译器、AOT/JIT 与设备证据。
>
> **本章定位**：阶段号说明：保留 `S9` 阶段编号作为进入多级存储和多核前的单核总验收门禁。原 8.3 官方 FP32 Vector Add 已合并升级到 [6.4 节](../ch06-vector-rvv/04-official-vector-add-rvv.md)；8.1/8.3/8.3 提供独立 RV32/宿主叶函数参考验证。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`libcoral_math.a`（8.1/8.3）、ABI v4 参数帧、`flaggems_adapter.py` 与 `examples/ch08/passes/` 下 8 个单核 MLIR 优化 Pass（8.5）；
> - **仅供对照/独立验证的 `examples/ch08/`**：`extended.c`/`run.py`（19 项 QEMU/RV32 数值参考）与 `check_optimizations.py`（LLVM 24 零警告编译 + `FileCheck` 门禁）。

## 官方 Triton 算子实测矩阵（`compiler-1` + `coral-rvv-sim` RTL）

在远程独立验证环境 `compiler-1:/home/compiler-1/work/coral-tutorial-verify/triton-coral`（本地分支 `tutorial-verify`，提交 `37c20f9010`）上的真实端到端实测状态：

| 官方教程算子 | 编译 / RTL 状态 | 实测结果（`elf / max_err / cycles / insns`） |
| --- | --- | --- |
| `01-vector-add.py`（`add_kernel`） | **PASS（Live RTL, RVV）** | `N=37`: `5484 B` / `0` / **`439` cycles** / `315` insns（相对 scalar 最高 **5.82×**，见 6.4 节） |
| `02-fused-softmax.py`（`softmax_kernel`） | **PASS（Live RTL）** | `3×17`: `10240 B` / **`1.03e-07`** / `21874` cycles / `14155` insns（接 `coral_libm.c` + 1D `scf.for`/`tt.reduce`） |
| `03-matrix-multiplication.py`（`matmul_kernel`） | **PASS（Live RTL）** | `16×16×16`: `14844 B`（`.text=5888 B <= 8 KiB`, `.bss=9096 B`） / **`0.00e+00`** / 标量 `114051` → **RVV `vfmacc.vf` `66522` cycles（1.71×）** / `48193` insns（`-Oz -fno-unroll-loops`） |
| `04-low-memory-dropout.py`（`_dropout`） | **PASS（Live RTL, RVV）** | `ch08/core0_gallery.py` 4/4 全绿（`vector.add.b64/b128`、`dropout.mask`、`pdl.disabled`） |
| `04-low-memory-dropout.py`（`_seeded_dropout`） | **PASS（RV32 ELF）** | `6256 B` RV32IMF ELF（Philox 10 轮 RNG，`tt.mulhiui` → 64 位无符号乘高 32 位） |
| `05-layer-norm.py`（`_layer_norm_fwd_fused`） | **PASS（Live RTL, ABI v3）** | `2×16`: `9484 B` / **`1.69e-07`** / `27045` cycles / `19300` insns（需 `freestanding_mem.c` `memset`/`memcpy`） |
| `07-extern-functions.py`（`asin_kernel`） | **PASS（Live RTL）** | `N=37`: `9468 B` / **`6.76e-05`** / `8511` cycles / `4946` insns（接 `libdevice.py` + `coral_libm.c`） |
| `06-fused-attention.py` | **不支持** | 依赖 `make_tensor_descriptor`（TMA）、`float8`、2D online softmax（`reduce(axis=1)` + `exp2` + `dot`）及超 32 KiB DTCM 工作集 |
| `08-grouped-gemm.py` | **不支持** | 依赖 TMA descriptor、`float8`、动态分组指针 |
| `09-persistent-matmul.py` | **不支持** | 依赖 TMA descriptor、`float8`、持久化 `tl.range` 循环 |
| `10-block-scaled-matmul.py` | **不支持** | 依赖 `tl.dot_scaled`（FP4/FP8 微缩放）与 TMA |
| `11-programmatic-dependent-launch.py` | **不支持（硬件限制）** | 依赖 NVIDIA Hopper PDL 异步栅栏指令（仅支持禁用 PDL 路径） |

> **为什么 `02/03/05/07` 和 FlagGems 目前仍是标量循环回退，没有直接跑 RVV/Zvt？**
> 教程 **第 6 章**（`RVVVectorizePipeline.cpp`、`CoralReduceToRvvPass.cpp`）、**第 7 章**（`Coral.td`、`LowerCoralTile.cpp`、`matmul.c` Zvt 叶）、**第 8.5 节**（8 个单核优化 Pass）与 **第 9 章**（RVV/Zvt 深度优化）均已给出完整代码和独立校验脚本，它们在 `examples/` 下通过 `mlir-opt`/Clang/`coral-rvv-sim` 分阶段验收。而在 `compiler-1` 上为尽快打通官方算子端到端正确性，`BlockLowering.cpp`（`Structured1DLowerer`）与 `Block2DDotLowering.cpp`（`Dot2DLowerer`）先采用 **标量循环 + 栈槽/`.bss` 正确性基线**（仅 `01-vector-add` 和 `04-_dropout` 直通 1D 算子走了 `BlockRvvLowering` 向量路径）。后续将已验收的 `CoralReduceToRvvPass` / `RVVVectorizePipeline` / `LowerCoralTile` 接到 `ConvertTritonCoralToLLVM` 主线即可把 `02/03/05` 周期再压低 4–8×。

## 本章小节目录

- [8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子](01-type-op-extension.md) `[待工程落地]`：覆盖浮点特殊值、gather/scatter、sort、scan、histogram、descriptor 与原子操作。
- [8.2 节：单核累计验收与官方教程盘点](02-single-core-acceptance.md) `[待工程落地]`：盘点固定 Triton 版本 API 与官方 `python/tutorials`，逐项核销 G9 覆盖表。
  - [8.2a 节：ABI v4 变长参数表、FlagGems 适配与 ITCM 实测预算](02a-abi-v4-and-flaggems.md) `[本地已验证]`：56 B 定长头变长参数表、`flaggems_adapter.py` 与 8 KiB ITCM 字节预算表。
- [8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md) `[待工程落地]`：构建可移植 FP32 设备数学、Philox 随机数与归一化叶函数参考。
- [8.4 节：补齐 FP16 点积与官方矩阵工作负载](04-fp16-dot-and-attention.md) `[待工程落地]`：扩展前端 FP16 dot 选项并建立 FP16 软件基线与矩阵/Attention 扩展路线。
- [8.5 节：单核编译器进阶优化总览与实测门禁](05-single-core-optimizations.md) `[本地已验证]`：8 大单核 MLIR 优化 Pass 收益汇总与统一验证入口，已按主题拆分为：
  - [8.5a 节：算子融合、DTCM 自动 Tiling 与静态内存复用（Pass 1–3）](05a-opt-fusion-tiling-memory.md)
  - [8.5b 节：Layout/Packing 外提、软件流水与 RVV 循环交换（Pass 4–6）](05b-opt-layout-pipelining-interchange.md)
  - [8.5c 节：零 `entry.c` IR 级入口包装与 INT8 QDQ 融合（Pass 7–8）](05c-opt-entry-and-qdq.md)

## 导航

- 上一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 下一章（官方单核收官）：[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)
- 返回：[全书总目录](../../README.md)
