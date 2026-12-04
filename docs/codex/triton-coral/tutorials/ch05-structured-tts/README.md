# 第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）（阶段 S4）

移植 Triton Ascend 最小 `tts` 方言子集，建立二维步长指针分析、动态循环/分支与 Tensor/Linalg → Bufferization → LLVM 结构化降级主线。

> **本章定位**：正式结构化编译主线设计 + 独立参考实验：`examples/ch05/` 包含结构化 MLIR 管道、C++ 构造片段和 QEMU 二维回读测试。

## 两个方言的接入点

| 步骤 | 写在哪 | 通过后看到什么 |
| --- | --- | --- |
| 5.2 表达内存视图 | `third_party/coral/lib/TritonCoralToLLVM/` 的结构化转换组件。已具备基地址、尺寸和 stride 的输入可以直接构造 `memref.subview`。 | 有效矩形和父缓冲区的行步长都有显式表示。 |
| 5.4 生成结构化运算 | 同一转换组件，在 Python 后端的 `make_structured()` 调用该 pass 并保存中间 IR。 | `linalg.generic` 用 indexing map 表达逐元素运算与广播。 |
| 5.5 为 tensor 确定缓冲 | `make_bufferized()` 调用 One-Shot Bufferize。 | Tensor 形式的 Linalg 改为 MemRef 形式的 Linalg，现有 buffer view 保留布局。 |
| 5.6 导出 RV32 | `triton_coral.cc` 注册方言与 pass，`make_llir()` 运行标准下降流水线。 | Linalg 展开成循环，MemRef 地址及描述符转换成 RV32 LLVM IR。公开 kernel 入口继续使用 Coral ABI。 |

前四章的标量与一维 Block 继续由已有 pass 支持。第 5 章先选一个二维算例，跑通并核对上述四个输出后再增加模式。Linalg 和 MemRef 使用锁定 LLVM SDK 已提供的 MLIR 方言。 [Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/) · [MemRef](https://mlir.llvm.org/docs/Dialects/MemRef/)

## 本章小节目录

- [5.1 节：移植 Triton Ascend 的最小 tts 子集](01-tts-subset.md) `[待工程落地]`：固定上游提交并移植最小 `tts` 方言声明与加载接口。
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](02-stride-layout.md) `[待工程落地]`：从 TTIR 提取二维矩阵的基址、动态偏移、步长与有效视图。
- [5.3 节：让循环状态与运行时分支保持源语义](03-loop-dynamic-branch.md) `[待工程落地]`：用 SCF `iter_args` 与动态分支保持跨迭代累加与地址步进语义。
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md) `[待工程落地]`：用 `linalg.generic` 的索引映射表达列广播与静态转置。
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](05-bufferization-llvm.md) `[待工程落地]`：完成 One-Shot Bufferize、DTCM scratch 预算检查与 RV32 LLVM 降级。
- [5.6 节：收敛到结构化主线（triton-shared + TTS 完整降级路线）](06-converge-structured.md) `[待工程落地]`：把标量/一维与二维用例统一到结构化流水线并通过 G4 门禁。

## 导航

- 上一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回：[全书总目录](../../README.md)
