# 第 4 章 Tile 寄存器表示、MachineVerifier 与寄存器分配

> **本章立意**：矩阵加速器后端与通用 CPU 后端最大的分水岭，就在**大尺寸 Tile 寄存器的建模**。本章从补丁复用的 `TR` 物理寄存器类出发，先看透 `-verify-machineinstrs` 如何守卫 MIR 合法性，再剖析固定物理寄存器对 `LiveIntervals`、Coalescing 和函数调用约定（ABI）的影响，最后给出一套**将静态 `TR` 演进为可分配虚拟 Tile 寄存器**的完整架构设计。

## 本章目录

- [L04.1 `TR` 寄存器类、`getTileReg` 与 `-verify-machineinstrs` 门禁](01-tr-physical-regs-and-verifier.md) `[已验证]`
- [L04.2 物理寄存器在 `LiveIntervals`、Coalescing 与调用约定（ABI）中的语义](02-liveness-coalescing-and-abi.md) `[已验证]`
- [L04.3 进阶架构设计：如何把静态 `TR` 演进为可分配的虚拟 Tile 寄存器](03-designing-allocatable-tile-regs.md) `[待工程落地]`

## 进入本章时

- 已读完 Ch03，知道 `RISCVISelDAGToDAG` 如何把 `ImmArg` 转为物理寄存器 `MT0`–`MT15`；
- 能用 `-stop-after=finalize-isel` 导出 MIR。

## 离开本章时

- 能解释 MIR 中 `$t0`（`MT0`）与虚拟寄存器 `%4:vr` 的本质区别；
- 养成在所有后端修改后必跑 `-verify-machineinstrs` 的工程习惯；
- 清楚若要支持编译器自动分配 16 个 Tile 寄存器，必须实现哪 4 个 LLVM Target 接口。

## 上一章 / 下一章

- 上一章：[第 3 章 从 Clang Builtins 到 SelectionDAG 指令选择](../03-builtins-and-isel/README.md)
- 下一章：[第 5 章 VSETVLI 数据流格与手写 Zvt Hazard Pass](../05-vsetvli-and-hazard-pass/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
