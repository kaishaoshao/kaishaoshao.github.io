# 第 5 章 VSETVLI 数据流格与手写 Zvt Hazard Pass

> **本章立意**：如果说加 `-mcpu` 和 `SchedModel` 是在写“声明式配置”，那么**读懂 `RISCVInsertVSETVLI` 的数据流算法、并亲手写一个 LLVM `MachineFunctionPass` + `ScheduleDAGMutation`**，才是真正迈入 LLVM 后端核心开发者的门槛。本章用我们在 Coral LLVM 24 上实测抓到的真实 `mixed_vadd_zvt` 干扰事故作为案发现场，手把手带你完成从原理分析到 Pass 落地的完整闭环。

## 本章目录

- [L05.1 `RISCVInsertVSETVLI` 三阶段数据流格、`TWiden` 与两处硬编码审查](01-vsetvli-dataflow-lattice.md) `[已验证]`
- [L05.2 真实事故现场：当 `vadd.vv` 混入 Zvt 区间触发 `vsetvli a0, zero, 1536`](02-zvt-vsetvli-interleaving-bug.md) `[已验证]`
- [L05.3 动手实现 `RISCVZvtHazardVerifier` Pass 与 `ScheduleDAGMutation` 屏障](03-writing-zvt-hazard-pass-and-dag-mutation.md) `[已验证]`

## 进入本章时

- 知道 `msetmtype` 会同时写 `mtype`/`vtype` 并清零 `vl`；
- 熟悉 `examples/mixed_vadd_zvt.ll` 与 `examples/zvt-vsetvli.mir`。

## 离开本章时

- 能讲清楚 `RISCVInsertVSETVLI` 的 Phase 1 / 2 / 3 数据流算法以及 Zvt 补丁的两个硬编码隐患；
- 能用 `-debug-only=riscv-vsetvli` 定位任何异常 `vsetvli` 插入；
- 掌握编写与注册 LLVM 24 `MachineFunctionPass`（含 `RISCVPassConfig` 挂点）和 `ScheduleDAGMutation` 的完整工程范式。

## 上一章 / 下一章

- 上一章：[第 4 章 Tile 寄存器表示、MachineVerifier 与寄存器分配](../04-tile-registers-and-ra/README.md)
- 下一章：[第 6 章 LLVM 24 调度模型、`MachineScheduler` 与微架构协同实验](../06-scheduling-and-codesign/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
