# 第 2 章 Target 身份、`-mcpu=coral-rv32` 与 Clang Driver 全链路

> **本章立意**：`-mcpu` 绝不是一个给用户省敲 `-mattr` 的字符串别名。在 LLVM 中，`-mcpu` 是 **ISA Feature 集合 + 调度模型 + Tune 策略 + 默认 `-march` + ELF `.riscv.attributes`** 的统一契约。本章打通从 `RISCVProcessors.td` → `RISCVTargetDefEmitter` → `llc`/`llvm-mc` → Clang Driver → 目标文件属性段的全链路。

## 本章目录

- [L02.1 `-march`/`-mcpu`/`-mattr`/`-mtune` 契约与 `RISCVTargetDefEmitter` 生成链](01-mcpu-contract-and-target-parser.md) `[已验证]`
- [L02.2 落地 `CORAL_RV32`、Feature 覆盖优先级与正负例验收矩阵](02-add-coral-rv32-and-verify.md) `[已验证]`
- [L02.3 Clang Driver、`cc1` 传递链与 ELF `.riscv.attributes` 透传](03-clang-driver-and-elf-attributes.md) `[已验证]`

## 进入本章时

- 已完成 Ch01.2 的 `Zvtbase -> Zve32x` 依赖拆分；
- 能复现 `'coral-rv32' is not a recognized processor`。

## 离开本章时

- `llc -mtriple=riscv32 -mcpu=help 2>&1 | grep coral-rv32` 能查到 `coral-rv32`；
- 能清晰解释 `-mcpu`/`-march`/`-mattr`/`-mtune` 四者冲突时的精确优先级；
- 能追踪 `clang --target=riscv32 -mcpu=coral-rv32` 如何一路落到 `-cc1`、LLVM IR 属性与 ELF `.riscv.attributes`。

## 上一章 / 下一章

- 上一章：[第 1 章 补丁解剖与 TableGen `.inc` 内部机制](../01-patch-and-tablegen/README.md)
- 下一章：[第 3 章 从 Clang Builtins 到 SelectionDAG 指令选择](../03-builtins-and-isel/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
