# 第 8 章：补齐单核语法与累计验收（阶段 S9）

按单核覆盖表逐项补齐类型、算子与官方 Triton 教程工作负载（FP32 Vector Add、Softmax、Dropout、LayerNorm、FP16 Dot/Attention），收口 G9 单核门禁。

> **可运行性**：`examples/ch08/` 的 19 项 RV32/QEMU 参考可直接运行；G9 的正式验收需要正式编译器、AOT/JIT 与设备证据。
>
> **本章定位**：阶段号说明：保留 `S9` 阶段编号作为进入多级存储和多核前的单核总验收门禁。原 8.3 官方 FP32 Vector Add 已合并升级到 [6.4 节](../ch06-vector-rvv/04-official-vector-add-rvv.md)；8.1/8.3/8.3 提供独立 RV32/宿主叶函数参考验证。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`libcoral_math.a`（8.1/8.3）、ABI v4 参数帧、`flaggems_adapter.py` 与 `examples/ch08/passes/` 下 8 个单核 MLIR 优化 Pass（8.5）；
> - **仅供对照/独立验证的 `examples/ch08/`**：`extended.c`/`run.py`（19 项 QEMU/RV32 数值参考）与 `check_optimizations.py`（LLVM 24 零警告编译 + `FileCheck` 门禁）。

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
