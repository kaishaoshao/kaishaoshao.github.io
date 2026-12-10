# 第 10 章：单核多级存储与显式 DMA（coral_mem）（实验篇 · 阶段 S7）

为 HBF、3D DRAM、共享 SRAM 与核私有 DTCM 建立区域权限和容量模型，从 mask/stride 推导合法 DMA 段，在 core0 验证完整搬入、计算、写回与故障恢复。

> **可运行性**：`examples/ch10/` 的 68 项 DMA 模型与 Coral ELF 生成可直接运行；G7 的正式验收需要真实 DMA 与设备/RTL。
>
> **本章定位（实验性质）**：从本章起进入**自定义魔改硬件实验篇（第 10–12 章）**——在官方单核 CoralNPU（第 1–9 章已完整收口）之外，实验性扩展 HBF / 3D DRAM / 共享 SRAM 显式 DMA 层级。保留 `S7` 阶段编号，`examples/ch10/` 提供宿主 DMA 模型与 Coral RV32 ELF 构建。

## 本章小节目录

- [10.1 节：定义存储区域、权限、owner 及容量](01-region-resource-model.md) `[待工程落地]`：建模 HBF 只读、3D DRAM、共享 SRAM 与 DTCM 地址窗口及预检规则。
- [10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](02-tile-dma-range.md) `[待工程落地]`：将逻辑有效区间转换为满足对齐与边界约束的物理 DMA 拷贝段。
- [10.3 节：把 copy、launch、wait 和回写串成有序计划](03-dma-ordering-visibility.md) `[待工程落地]`：用 `coral_mem` 与事件依赖串联搬入、核启动与结果写回。
- [10.4 节：先让一核完整搬入、计算并写回](04-single-core-tiered.md) `[待工程落地]`：生成 Coral ELF、输入数据与串行 DMA 计划，验收 G7 单核分层闭环。

## 导航

- 上一章（官方单核收官）：[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)
- 下一章：[第 11 章：共享 SRAM 上的多核调度（coral_rt）](../ch11-multicore-rt/README.md)
- 返回：[全书总目录](../../README.md)
