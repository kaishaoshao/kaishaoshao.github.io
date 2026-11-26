# 第 5 章：二维结构化访存与循环（TTS / Linalg）（阶段 S4）

移植 Triton Ascend 最小 `tts` 方言子集，建立二维步长指针分析、动态循环/分支与 Tensor/Linalg → Bufferization → LLVM 结构化降级主线。

> **本章定位**：正式结构化编译主线设计 + 独立参考实验：`examples/ch05/` 包含结构化 MLIR 管道、C++ 构造片段和 QEMU 二维回读测试。

## 本章小节目录

- [5.1 节：移植 Triton Ascend 的最小 tts 子集](01-tts-subset.md) `[待工程落地]`：固定上游提交并移植最小 `tts` 方言声明与加载接口。
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](02-stride-layout.md) `[待工程落地]`：从 TTIR 提取二维矩阵的基址、动态偏移、步长与有效视图。
- [5.3 节：让循环状态与运行时分支保持源语义](03-loop-dynamic-branch.md) `[待工程落地]`：用 SCF `iter_args` 与动态分支保持跨迭代累加与地址步进语义。
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md) `[待工程落地]`：用 `linalg.generic` 的索引映射表达列广播与静态转置。
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](05-bufferization-llvm.md) `[待工程落地]`：完成 One-Shot Bufferize、DTCM scratch 预算检查与 RV32 LLVM 降级。
- [5.6 节：把早期 kernel 收敛到结构化主线](06-converge-structured.md) `[待工程落地]`：把标量/一维与二维用例统一到结构化流水线并通过 G4 门禁。

## 导航

- 上一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回：[全书总目录](../../README.md) · [总览与设计](../../tutorial.md) · [分节索引](../README.md)
