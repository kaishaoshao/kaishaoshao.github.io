# 第 8 章：补齐单核语法与累计验收（阶段 S9）

按单核覆盖表逐项补齐类型、算子与官方 Triton 教程工作负载（FP32 Vector Add、Softmax、Dropout、LayerNorm、FP16 Dot/Attention），收口 G9 单核门禁。

> **可运行性**：`examples/ch08/` 的 19 项 RV32/QEMU 参考可直接运行；G9 的正式验收需要正式编译器、AOT/JIT 与设备证据。
>
> **本章定位**：阶段号说明：保留 `S9` 阶段编号作为进入多级存储和多核前的单核总验收门禁。8.3 提供直通 C++ Pass 最小垂直切片，8.1/8.4/8.5 提供独立 RV32/宿主叶函数参考验证。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`libcoral_math.a`（8.1/8.4）、ABI v4 参数帧、`flaggems_adapter.py` 与 `examples/ch08/passes/` 下 8 个单核 MLIR 优化 Pass（8.6）；
> - **仅供对照/独立验证的 `examples/ch08/`**：`extended.c`/`run.py`（19 项 QEMU/RV32 数值参考）与 `check_optimizations.py`（LLVM 24 零警告编译 + `FileCheck` 门禁）。

## 本章小节目录

- [8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子](01-type-op-extension.md) `[待工程落地]`：覆盖浮点特殊值、gather/scatter、sort、scan、histogram、descriptor 与原子操作。
- [8.2 节：单核累计验收、ABI v4 变长参数与 FlagGems 算子适配](02-single-core-acceptance.md) `[待工程落地]`：盘点固定 Triton 版本 API 与官方 `python/tutorials`，逐项核销 G9 覆盖表。
- [8.3 节：在 Coral 计算核运行官方 FP32 Vector Add](03-official-fp32-vector-add.md) `[待工程落地]`：以最小垂直切片跑通上游 FP32 `01-vector-add.py`，建立标量 FP32 基线。
- [8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](04-softmax-dropout-layernorm.md) `[待工程落地]`：构建可移植 FP32 设备数学、Philox 随机数与归一化叶函数参考。
- [8.5 节：补齐 FP16 点积与官方矩阵工作负载](05-fp16-dot-and-attention.md) `[待工程落地]`：扩展前端 FP16 dot 选项并建立 FP16 软件基线与矩阵/Attention 扩展路线。
- [8.6 节：单核编译器进阶优化总览与 IR 级入口内联](06-single-core-optimizations.md) `[本地已验证]`：汇总拆分到 Ch05–07 的 6 个优化 Pass 并落地 IR 级 `CoralKernelEntryPass`（零 `entry.c`，`.text` −30.6%），在最后 3 章多核之前完成单核编译器全栈闭环。

## 导航

- 上一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 下一章（官方单核收官）：[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)
- 返回：[全书总目录](../../README.md)
