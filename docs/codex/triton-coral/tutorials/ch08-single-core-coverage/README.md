# 第 8 章：补齐单核语法与累计验收（阶段 S9）

按单核覆盖表逐项补齐类型、算子与官方 Triton 教程工作负载（FP32 Vector Add、Softmax、Dropout、LayerNorm、FP16 Dot/Attention），收口 G9 单核门禁。

> **可运行性**：`examples/ch08/` 的 19 项 RV32/QEMU 参考可直接运行；G9 的正式验收需要正式编译器、AOT/JIT 与设备证据。
>
> **本章定位**：阶段号说明：保留 `S9` 阶段编号作为进入多级存储和多核前的单核总验收门禁。原 8.3 官方 FP32 Vector Add 已合并升级到 [6.4 节](../ch06-vector-rvv/04-official-vector-add-rvv.md)；8.1/8.3/8.3 提供独立 RV32/宿主叶函数参考验证。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`libcoral_math.a`（8.1/8.3）、ABI v4 参数帧、`flaggems_adapter.py` 与 `examples/ch08/passes/` 下 8 个单核 MLIR 优化 Pass（8.5）；
> - **仅供对照/独立验证的 `examples/ch08/`**：`extended.c`/`run.py`（19 项 QEMU/RV32 数值参考）与 `check_optimizations.py`（LLVM 24 零警告编译 + `FileCheck` 门禁）。

## 官方 Triton 算子实测矩阵（`compiler-1` + `coral-rvv-sim` RTL）

在独立验证环境 `compiler-1:/home/compiler-1/work/coral-tutorial-verify/` 将 Ch01–Ch06 主线与 Ch08 修复接入 `triton-coral` 后的真实状态：

| 官方教程算子 | 编译 / RTL 状态 | 实测结果与精确缺口 |
| --- | --- | --- |
| `01-vector-add.py`（`add_kernel`） | **PASS（Live RTL）** | Scalar 与 RVV（`vfadd.vv`）全通过，最高 **5.82×** 周期加速（详见 6.4 节） |
| `04-low-memory-dropout.py`（`_dropout`） | **PASS（Live RTL）** | `ch08/core0_gallery.py` 4/4 全绿（`vector.add.b64/b128`、`dropout.mask`、`pdl.disabled`）；需 `i8`、`tt.bitcast` 指针透传与 `runtime_abi.py` `canonical_arg_kind` |
| `04-low-memory-dropout.py`（`_seeded_dropout`） | **PASS（RV32 ELF）** | 补齐 `tt.mulhiui`（64 位无符号乘高 32 位）与整数转换后编译出 `6152 B` RV32IMF ELF（Philox 10 轮 RNG） |
| `02-fused-softmax.py`（`softmax_kernel`） | 待接入循环/归约/libm | 修复 `BlockLowering.cpp` 崩溃 bug 后干净报错；需接入 `scf.for` 块降级、`tt.reduce(maxnumf/addf)` 与 `coral_libm.c` `expf` |
| `03-matrix-multiplication.py`（`matmul_kernel`） | 待接入 dot 契约 | `CoralOptions` 补 `allowed_dot_input_precisions` 后推进至前端提示 `target doesn't provide lower shape bounds for dot.`（对应 7.1 节） |
| `05-layer-norm.py`（`_layer_norm_fwd_fused`） | 待接入循环/归约/sqrt | 需接入 `scf.for iter_args(tensor<64xf32>)` 块降级与 `tt.reduce(addf)`（对应 5/6/8.3 节） |
| `07-extern-functions.py`（`asin_kernel`） | 待接入 `libdevice` | 前端提示 `NameError('libdevice is not defined')`，需接入 8.1 节 `examples/ch08/libdevice.py` |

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
