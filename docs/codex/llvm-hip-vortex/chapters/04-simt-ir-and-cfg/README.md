# 第 4 章 SIMT 编译器核心（上）：Uniformity 与 CFG 规整

> 本章立意：**把普通标量 RISC-V IR 升级成 SIMT 语义，前半场在 IR 层解决三个问题：谁是分歧源（Uniformity）、怎么把任意 CFG 规整成单出口结构化区域（`StructurizeCFG`）、以及如何在 IPDOM 按严格逆序插入 `vx_split`/`vx_join`**。本章不满足于给一段 30 行玩具代码，而是把真实带早退与嵌套分支的 kernel 的 IR 变换前后逐行扒开，并攻克“共享 IPDOM 块时 `vx_join` 顺序错位”这一经典深水区 Bug。

## 这一章解决什么问题

| 子系统 | LLVM 23 核心机制 | 不彻底解决的后果 |
|---|---|---|
| 线程坐标与分歧源 | CTA CSR Intrinsic + `RISCVTTIImpl::getValueUniformity` | `UniformityAnalysis` 失明，uniform 分支被乱插 split 或 divergent 分支被漏插 |
| 任意 CFG 规整 | `UnifyFunctionExitNodes` + `StructurizeCFG` | 早退、多出口、divergent 循环退出找不到合法汇合块 |
| 分歧插入与嵌套排序 | `RISCVVortexDivergencePass` + `DominatorTree` / `PostDominatorTree` | 两层 `if` 共享 IPDOM 块时外层先 join，硬件直接 `IPDOM stack is empty!` 崩溃 |

## 这一章不解决什么

IR 层产出的 `call @llvm.riscv.vortex.split` + `br i1 %cond` 还不能直接安全地交由标量 RISC-V ISel 和寄存器分配器随意调度——如何把它们原子绑定为 `PseudoVXSplitBeq` 并治理机器层新增分支，留给紧接着的[第 5 章](../05-simt-isel-and-mir/README.md)。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 2 章的 `vx_split`/`vx_join` MC 定义与第 3 章的 `KEntry` 入口 | 完整 12 枚 CTA CSR Intrinsic + `RISCVTTIImpl` LLVM 23 实现 |
| 理解 [L00.2](../00-hardware-and-boot/02-isa-csr-and-ipdom.md) 的硬件 IPDOM 状态机 | 读懂 `StructurizeCFG` 变换前后 IR（`Flow` 块与条件反转） |
| — | 能正确处理共享 IPDOM 排序与 `indirectbr` 拒绝的 `RISCVVortexDivergencePass.cpp` |

## 本章目录

- [L04.1 CTA 坐标 CSR Intrinsic 与 LLVM 23 ValueUniformity 分析](01-cta-and-uniformity.md)
- [L04.2 多出口合并、StructurizeCFG 与变换前后 IR 逐行解剖](02-structurize-cfg-walkthrough.md)
- [L04.3 分歧插入 Pass（RISCVVortexDivergencePass）：IPDOM 与共享汇合块逆序](03-divergence-pass.md)

## 开始前

本章所有 LLVM 代码均为基于本机 **LLVM 23.1.4 源码**的拟实现设计（尚未合入 `dev/vortex`），动手时按节逐步编译并跑对应 `llvm-lit` 测试。

## 完成这一章

- **通过条件** `opt -passes='print<uniformity>'` 精准标出 `threadIdx` 派生链为 `DIVERGENT`、`blockIdx/blockDim` 为 uniform；单臂 if、`if/else`、早退、双层共享 IPDOM 嵌套、divergent 循环五类 IR 经 `StructurizeCFG` + `RISCVVortexDivergencePass` 后均能通过 `opt -passes=verify` 且 `vx_join` 严格逆序。
- **交付产物** `IntrinsicsRISCVXVortex.td`、`RISCVTargetTransformInfo.cpp`、`RISCVVortexDivergencePass.cpp` 与全套 IR `lit` 回归集。

---

[上一章](../03-kernel-abi-and-image/README.md) · [全书目录](../../tutorial.md) · [下一章](../05-simt-isel-and-mir/README.md)
