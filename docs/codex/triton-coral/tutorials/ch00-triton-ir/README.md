# 第 0 章：前置知识全景与学习路线

开始动手写 Triton Coral 后端之前，本章把第 1–12 章反复用到的**编译器基础、MLIR/TableGen、结构化 IR、RISC-V RV32 ABI/ELF、RVV/Zvt 硬件扩展以及分层存储/DMA/多核模型**集中整理为 8 节前置知识课。

不必一次性背完再开工：先通读 [0.1 节](01-triton-ir-basics.md) 学会看 TTIR 与调试产物，其余各节按下面对照表在进入对应章节前查阅即可。环境获取与工具链构建不在本章范围，见 [环境搭建与验收清单](../../setup.md)。

## 全书知识依赖地图

| 前置知识小节 | 核心内容 | 进入哪几章前必读 |
| --- | --- | --- |
| [0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](01-triton-ir-basics.md) | `@triton.jit` 编译期/运行时区分、逻辑 Grid、`tt.addptr`/`mask`/`other`、TTIR 导出与 `FileCheck` / `MLIR_ENABLE_DUMP` 调试 | **全书通用**（动手前必读） |
| [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](02-mlir-tablegen-and-passes.md) | Dialect/Op/Region/SSA、`Passes.td` TableGen、`LLVMTypeConverter`、`OpConversionPattern`、`applyFullConversion`、`nanobind` 与后端发现 | **第 1–3 章**（后端骨架与标量/Block 降级） |
| [0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](03-structured-ir-linalg-bufferization.md) | `tts` 步长指针分析、`scf.for` `iter_args`、`linalg.generic` `indexing_maps`、One-Shot Bufferize、MemRef 描述符与 `index-bitwidth=32` | **第 5 章**（二维结构化主线） |
| [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](04-riscv-rv32-abi-elf.md) | RV32IMF 与 ILP32 调用约定、`_start`/`mstatus.FS`、ABI v2/v3 帧、`fence rw,rw`、链接脚本 `FILL` 字节序、ELF `PT_LOAD` 与 `.bss` | **第 1–4 章、第 8 章**（ABI、ELF、JIT 与裸机 FP32） |
| [0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](05-rvv-zvt-and-numerics.md) | `VLEN`/`VLMAX`/`vsetvli` VLA 模型、RVV 归约与前缀扫描、Zvt `16×16×4` 与 `vsetvli` 状态冲突、IEEE-754 FP32/FP16 与 Philox RNG | **第 6–8 章**（RVV、Zvt 矩阵与单核算子扩展） |
| [0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](06-coral-memory-dma-multicore.md) | 设备局部地址与系统总线窗口、ITCM/DTCM/SRAM/3D DRAM/HBF 权限、显式 DMA 依赖链、有界队列/generation token、跨核双缓冲与 `mcycle` 剖析 | **第 10–12 章**（单核 DMA、多核调度与双缓冲优化） |
| [0.7 节：Triton 常用算子降级全景与 MLIR C++ Pass API 速查](07-api-lowering-cheatsheet.md) | `tl.*` → TTIR → 标量/Linalg/RVV/Zvt 完整降级对照表，以及锁定 LLVM 24 的 MLIR C++ Pass 常用 API 与避坑速查 | **全书常备**（写第 2–9 章 C++ Pass 时随时查阅） |
| [0.8 节：ABI、调用约定、栈帧与跨端参数帧基础概念](08-abi-stack-frame-basics.md) | 区分 API/ISA/ABI、ILP32 寄存器分工、真实 RV32 叶子/非叶子函数栈帧图解、ABI v2/v3 字节布局与演进原因、Python/Clang 双端 `_Static_assert` 对账脚本 | **第 1–4 章**（理解调用约定、栈帧与 ABI 演进必读） |

## 端到端技术链路总览

```text
Python @triton.jit 源码
  │  (0.1 Triton 前端：constexpr 特化、AST → TTIR)
  ▼
TTIR (tt.func / tt.make_range / tt.addptr / tt.load / tt.dot / tt.reduce)
  │  (0.2 MLIR Pass / TableGen / Dialect Conversion)
  │  (0.3 结构化主线：tts 指针分析 → scf / tensor / linalg → One-Shot Bufferize → memref)
  │  (0.5 向量与矩阵：vector → RVV 1.0；coral.tile_mma → Zvt)
  ▼
LLVM Dialect → RV32 LLVM IR (riscv32-unknown-unknown-elf, index=32)
  │  (0.4 Clang + LLD + start.S + entry.c + link.ld)
  ▼
静态 RV32 ELF (ITCM 8 KiB + DTCM 32 KiB)
  │  (0.6 AOT/JIT 装载 → 设备运行时 / 有界队列 / 显式 DMA)
  ▼
Coral NPU (core0..core3) 执行 → fence rw,rw → 共享完成槽 done=1 → 宿主读回
```

## 与总览文档的衔接

- 硬件约束与通用 RISC-V CPU 对比见 [核心设计与分层理念](../../README.md#核心设计与分层理念)。
- 上游 MLIR / AscendNPU-IR 方言选型参考见 [方言选型与学习路线](../../README.md#方言选型与学习路线)。
- 环境变量首次配置见 [第一次运行](../../README.md#第一次运行)。
- 遇到报错与 IR/ELF 排查见 [调试实战速查手册](../../debugging.md)。
- 随时查阅专业缩写定义见 [全书术语与缩写速查表](../../glossary.md)。

## 导航

- 立即开始：[0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](01-triton-ir-basics.md)
- 进入实战：[第 1 章：验证 Triton 后端发现与 C++ 插件骨架](../ch01-skeleton/README.md)
- 返回：[全书总目录](../../README.md)
