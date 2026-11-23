# 第 2 章 让 Clang 保留 kernel 身份

把 AST 的 `CUDAGlobalAttr` 传到设备 IR。用同一个输入区分 kernel、device helper 与 host stub。

## 本章目录

- [L02.1 设计逻辑 kernel 标记](01-kernel-marker-design.md)
- [L02.2 发射并核对标记](02-emit-kernel-marker.md)

## 开始前

已有 L01 的 AST 与设备 IR。完成 LLVM 23 构建，再看 Clang RISC-V CodeGen 的 `setTargetAttributes` hook。现有标记实现在 `d558c7fd0`，实验位于 LLVM 仓库的 `llvm/unittests/Vortex/102/`。[LLVM 构建步骤](../../build.md#llvm-build)

## 完成这一章

- **通过条件** 同一份 device IR 中，HIP kernel 有逻辑标记，helper 无标记。对照 host stub 和普通 RV64 输入的负例，在 `-O0/-O2` 核对。保留标记规则、消费者以及各正反例的结果。
- **交付产物** 带逻辑标记的 `store42.ll` 和变更记录。第 3 章在相同 kernel 上加入 CPU 和 ISA 配置，第 9 章再从标记找到要生成 wrapper 的函数。

---

[上一章](../01-hip-frontend/README.md) · [全书目录](../../tutorial.md) · [下一章](chapter-03-cpu-and-tmc.md)
