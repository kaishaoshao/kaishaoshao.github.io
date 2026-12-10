# 第 6 章 LLVM 24 调度模型、`MachineScheduler` 与微架构协同实验

> **本章立意**：调度模型不只是为了消除 `llvm-mca` 的 `unable to resolve scheduling class` 报错——它是编译器和芯片微架构对话的**唯一正式语言**。本章先拆解 `MachineScheduler` 如何使用 `SchedMachineModel`，再按 LLVM 24 最新 TableGen 规范（`ReleaseAtCycles` + 标量基线 + `VSETVLI` + Pseudo `InstRW`）落地 `RISCVSchedCoralZvt.td`，最后用双缓冲 GEMM 循环的真实 `llvm-mca -timeline` 甘特图做一组**软硬件协同（HW/SW Co-design）实验**。

## 本章目录

- [L06.1 `MachineScheduler` 原理：`ScheduleDAGMI`、`SUnit` 与 `MicroOpBufferSize`](01-machine-scheduler-and-sched-model.md) `[已验证]`
- [L06.2 编写 LLVM 24 `RISCVSchedCoralZvt.td`：`ReleaseAtCycles`、标量基线与 `InstRW`](02-coral-zvt-sched-model-llvm24.md) `[已验证]`
- [L06.3 双缓冲 GEMM 甘特图实战：顺序单发射 vs 乱序队列 vs 共享/独立端口协同实验](03-double-buffer-mca-and-hw-codesign.md) `[已验证]`

## 进入本章时

- `-mcpu=coral-rv32` 已能识别并编译 `examples/gemm_int8_16x16.ll`；
- 已复现 `llvm-mca` 在 `msetmtype` 上报 `unable to resolve scheduling class for write variant`。

## 离开本章时

- 落地完整可编译的 `RISCVSchedCoralZvt.td`，使纯 Zvt 与混合 `addi + vsetvli + Zvt` 序列在 `llvm-mca` 中全部零报错输出资源压力；
- 能读懂 `llvm-mca -timeline` 甘特图里的 `D/e/E` 标记，并解释为什么在 `MicroOpBufferSize = 0` 下独立硬件端口仍可能串行等待。

## 上一章 / 下一章

- 上一章：[第 5 章 VSETVLI 数据流格与手写 Zvt Hazard Pass](../05-vsetvli-and-hazard-pass/README.md)
- 下一章：[第 7 章 回归门禁、TableGen 调试大全、校准与衔接 Triton](../07-verification-and-upstream/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
