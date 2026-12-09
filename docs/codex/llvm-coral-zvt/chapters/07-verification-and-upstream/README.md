# 第 7 章 回归门禁、TableGen 调试大全、校准与衔接 Triton

> **本章立意**：个人调通不算交付，**可自动回归的 lit 矩阵 + 零上游退化 + 新指令 8 步扩展法 + 与上层 Triton/下层 RTL 的明确契约**才算工业级交付。本章收口全书 8 章的全部工程资产。

## 本章目录

- [L07.1 四层 lit 回归矩阵与 936 项上游零回归 CI 门禁](01-regression-matrix-and-ci.md)
- [L07.2 从零新增一条 Zvt 指令的 8 步走查与 TableGen 排错手册](02-add-instruction-and-tablegen-debug.md)
- [L07.3 RTL/QEMU 周期校准、上游评审红线与 `triton-coral` 契约衔接](03-calibration-upstream-and-triton-handoff.md)

## 进入本章时

- `-mcpu=coral-rv32` 与 `CoralZvtModel` 已构建通过；
- 熟悉 MC / CodeGen / VSETVLI / MachineScheduler / `llvm-mca` 五大工具。

## 离开本章时

- 拥有可直接放进 CI 的 7 项 Zvt lit 用例 + 936 项上游 RISCV 回归门禁；
- 能独立按 8 步闭环新增一条自定义矩阵指令，并掌握 5 个核心 TableGen 排错命令；
- 明确 LLVM 24 Coral SDK 与上层 `triton-coral` 及下层 QEMU/RTL 的边界契约。
