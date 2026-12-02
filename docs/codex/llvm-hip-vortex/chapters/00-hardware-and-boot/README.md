# 第 0 章 HIP、Vortex 目标机与 LLVM 23 开发背景

> 本章立意：**动手改编译器前，把“要支持什么（HIP）”、“目标机长什么样（Vortex）”和“手里工具怎么运转（LLVM 23）”三块拼图一次对齐**。很多初学者卡在后端开发门口，不是 C++ 不会写，而是分不清 HIP 单源编译的分工、没读过 Vortex 硬件源码、也不知道 LLVM 的 TableGen / IR / SelectionDAG / MIR / MC 各自管哪一段。本章四节把这三块地基全部打牢。

## 这一章解决什么问题

| 板块 | 回答的核心问题 | 对应小节 |
|---|---|---|
| HIP 与 Vortex 支持全景 | HIP 单源异构程序怎么跑？Vortex 原有 chipStar 路径与本书原生 LLVM RISCV 路径有何区别？怎样才算“做完了”？ | [L00.1](01-architecture-and-ladder.md) |
| Vortex 硬件微架构与编译器影响 | Cluster/Socket/Core 6 级按序 SIMT 流水线、CUSTOM0 编码、`wctl_unit.cpp` IPDOM 栈，以及架构对 LLVM 后端影响最深的 8 个维度 | [L00.2](02-isa-csr-and-ipdom.md) |
| Vortex 引导与二进制 | `vx_start.S` 如何切每线程栈与 20B 重入窗口？`link64.ld` 与 `.vxbin`/`VXSYMTAB` 逐字节格式是什么？ | [L00.3](03-boot-chain-and-vxbin.md) |
| LLVM 23 后端开发背景 | Clang/IR/SelectionDAG/MIR/MC 整条流水线如何衔接？TableGen `.td`、LLVM Pass 开发与 `lit/FileCheck` 怎么上手？ | [L00.4](04-llvm-backend-primer.md) |

## 这一章不解决什么

不修改 LLVM/Clang 源码，不构建编译器，不运行 GPU kernel。它是全书的领域背景、硬件规格与 LLVM 23 开发者速查手册。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 会写 C++、了解基础计算机体系结构 | 清楚 HIP 单源编译模型与 Vortex 原生 RISCV 路线全貌 |
| 不要求事先精通 GPU 或 LLVM 后端 | 读懂 Vortex `wctl_unit.cpp`、`vx_start.S` 与 `.vxbin` 契约 |
| — | 看懂 TableGen `.td`、SelectionDAG/MIR/MC 分工、Pass 挂载与 `lit/FileCheck` 调试法 |

## 本章目录

- [L00.1 HIP 编程模型、Vortex 支持路线与八级能力阶梯](01-architecture-and-ladder.md)
- [L00.2 Vortex 微架构全景、ISA/CSR 编码与对编译器的八大深层影响](02-isa-csr-and-ipdom.md)
- [L00.3 引导链源码解剖：vx_start.S、每线程栈与 .vxbin 格式](03-boot-chain-and-vxbin.md)
- [L00.4 后面开发必备的 LLVM 23 后端背景](04-llvm-backend-primer.md)

## 开始前

无需等待 LLVM 全量编译（构建准备见 [build.md](../../build.md)），可直接对照本机 `/home/kaikai/vortex-word/vortex` 与 `llvm-project` 源码阅读本章。

## 完成这一章

- **通过条件** 能说清 HIP 双端编译与 Vortex 原有 chipStar 路径的区别；能对照 `wctl_unit.cpp` 推演 IPDOM 栈与四条硬件铁律；能说出 `vx_start.S` 栈切分与 `.vxbin` 布局；能说清 LLVM 23 中 IR / SelectionDAG / MIR / MC 四层各自负责什么、TableGen 生成哪几份 `.inc` 文件、如何用 `opt`/`llc`/`llvm-mc`/`FileCheck` 分层取证。
- **交付产物** 环境基线记录与一套七层产物取证速查表。

---

[全书目录](../../tutorial.md) · [下一章](../01-hip-frontend/README.md)
