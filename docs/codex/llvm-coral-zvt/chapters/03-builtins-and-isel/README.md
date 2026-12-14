# 第 3 章 从 Clang Builtins 到 SelectionDAG 指令选择

> **本章立意**：让 Zvt 真正能被 C/C++ 代码和编译器前端调用，必须吃透三条链：**Clang Builtins → LLVM IR Intrinsic → SelectionDAG 合法化（TypeLegalizer）→ 指令选择（`Pat` + 手写 `Select`）**。本章重点揭开一个让无数初学者崩溃的深坑——为什么在 RVV/Zvt 中定长向量 `<8 x i8>` 会让 `llc` 致命崩溃，而可伸缩向量 `<vscale x 8 x i8>` 却能丝滑通过。

## 本章目录

- [L03.1 在 Clang 中暴露 Zvt C Builtins：`BuiltinsRISCV.td`、`SemaRISCV` 与端到端 C→ELF](01-clang-builtins-lowering.md) `[已验证]`
- [L03.2 SelectionDAG 类型合法化：为什么 `<8 x i8>` 崩溃而 `<vscale x 8 x i8>` 通过](02-type-legalizer-scalable-vs-fixed.md) `[已验证]`
- [L03.3 `Pat` 与手写 `Select` 分工：Chain、FRM、`PseudoToVInst` 与 DAG 追踪](03-dag-isel-chains-and-pseudos.md) `[已验证]`

## 进入本章时

- `-mcpu=coral-rv32` 已可被 `llc` 与 `llvm-mc` 识别；
- 了解 `IntrinsicsRISCVZvt.td` 的 18 个重载 intrinsic 声明。

## 离开本章时

- 知道如何在 LLVM 24 Clang 中用 `BuiltinsRISCV.td` 与 `EmitRISCVBuiltinExpr` 暴露自定义矩阵 C Builtin；
- 彻底理解 RVV 可伸缩向量 `MVT::nxv*` 与 `SplitVectorOperand` 崩溃根因；
- 能用 `-debug-only=isel` 读懂 `Pat` 与 `RISCVDAGToDAGISel::Select` 的每一个操作数索引。

## 上一章 / 下一章

- 上一章：[第 2 章 Target 身份、`-mcpu=coral-rv32` 与 Clang Driver 全链路](../02-mcpu-and-driver/README.md)
- 下一章：[第 4 章 Tile 寄存器表示、MachineVerifier 与寄存器分配](../04-tile-registers-and-ra/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
