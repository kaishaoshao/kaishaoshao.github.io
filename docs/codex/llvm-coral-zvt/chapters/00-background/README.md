# 第 0 章 背景、Zvt 硬件与贯穿全书的 GEMM 微核

> **本章立意**：在改写第一行 TableGen 或 C++ 之前，先建立三个工程坐标系——**硬件状态坐标系**（`mt0-mt15`/`mtype`/`vtype`/`vl`）、**编译器流水线坐标系**（从 Clang 到 MC/SchedModel 的 10 个 IR 快照）、**验证坐标系**（MC/CodeGen/VSETVLI/Sched/RTL）。同时引入将贯穿全书 8 章的 **INT8 16×16 Tiled GEMM 微核**。

## 这一章解决什么问题

| 核心问题 | 本章落点 |
| --- | --- |
| 原始 Zvt 补丁到底留下了哪四个真实缺口？ | [L00.1 目标、四个真实缺口与四层验收边界](01-goal-and-verification.md) `[已验证]` |
| Zvt 引入了哪些架构状态与隐含依赖？ | [L00.2 Zvt 硬件状态机：`mt0-mt15`、`mtype`/`vtype`/`vl` 与指令族](02-zvt-hardware.md) `[已验证]` |
| 一个真实的矩阵核函数在 LLVM 后端会经历哪几层变形？ | [L00.3 贯穿全书的 INT8 Tiled GEMM 微核与 LLVM 后端全景流水线](03-running-kernel-and-pipeline.md) `[已验证]` |

## 进入本章时

- 有一套可增量构建的 LLVM `24.0.0git` RISCV 后端构建目录（`llc`、`llvm-mc`、`llvm-mca`、`llvm-objdump`、`opt`、`llvm-lit`）；
- 了解 RISC-V RV32IMF 与 RVV `vsetvli`（SEW/LMUL/VL）的基本概念。

## 离开本章时

- 能复现补丁基线的 4 个核心缺口（`-mcpu` 缺失、反汇编表缺失、GVN/VSETVLI 漏洞、`llvm-mca` 缺调度类）；
- 能清晰画出 Zvt 的 4 类硬件状态及各指令族的读写矩阵；
- 手握贯穿全书的 `examples/gemm_int8_16x16.ll`，并知道后面 7 章各自改造流水线中的哪一段。

## 上一章 / 下一章

- 下一章：[第 1 章 补丁解剖与 TableGen `.inc` 内部机制](../01-patch-and-tablegen/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
