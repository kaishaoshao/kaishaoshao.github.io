# 第 11 章：共享 SRAM 上的多核调度（coral_rt）（实验篇 · 阶段 S6）

在共享 SRAM 上将已验收的单核 kernel 扩展到 1/2/4 物理核，引入 `coral_rt` 控制方言、有界任务队列与核内参数隔离，验证多核保持 Triton program 语义。

> **可运行性**：`examples/ch11/` 提供 `coral_rt` 方言编译与控制固件源码；G6 的正式验收需要真实多核设备/RTL。
>
> **本章定位（实验性质）**：面向自定义魔改多核 CoralNPU 实验（PicoRV32 控制核 + 1/2/4 物理 Coral 核），若仅支持官方单核 CoralNPU 可跳过。保留 `S6` 阶段编号，置于单核全量语法/工业优化（第 8–9 章）和单核 DMA（第 10 章）之后。本章基于固件队列与契约校验器展开，多核端到端执行依赖 G6 适配器。

本章首次引入物理 Coral 核分派。当前多核 RTL 参考使用 PicoRV32 运行控制固件，提交和回收任务。被选中的 Coral 计算核执行 Triton kernel。单核阶段交付的 kernel、ABI 和逻辑 Grid 语义在这里作为回归基线。

## 本章小节目录

- [11.1 节：参数化核数及有效核掩码](01-core-mask.md) `[待工程落地]`：按 TargetSpec 参数化可用核数并校验 core_mask（1、3、15）。
- [11.2 节：定义可验证的 coral_rt 启动与依赖计划](02-coral-rt-dialect.md) `[待工程落地]`：设计 `coral_rt.launch/wait/join` 控制计划与合法性 verifier。
- [11.3 节：接通有界队列、核内隔离及回收](03-bounded-queue-isolation.md) `[待工程落地]`：对接控制核有界队列、generation token、核内参数隔离与 FIFO 回收。
- [11.4 节：验证多核调度保持 Triton program 语义](04-multicore-semantics.md) `[待工程落地]`：对比 1/2/4 核与 core0 的三维 Grid 和矩阵结果，完成 G6 门禁验收。

## 导航

- 上一章：[第 10 章：单核多级存储与显式 DMA（coral_mem）](../ch10-single-core-memory/README.md)
- 下一章：[第 12 章：多核分层与执行优化](../ch12-multicore-memory/README.md)
- 返回：[全书总目录](../../README.md)
