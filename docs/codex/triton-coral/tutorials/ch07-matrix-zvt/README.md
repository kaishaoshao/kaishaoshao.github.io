# 第 7 章：单核矩阵语义与 Zvt（阶段 S8）

定义 Coral INT8 `tl.dot` 形状与类型契约，设计 `coral.tile_mma` 表示，对接固定 SDK 的 Zvt 指令生成并在 core0 验收矩阵与状态切换。

> **本章定位**：阶段号说明：原计划先多核后矩阵，调整顺序优先收口单核后保留了 `S8` 任务编号。`examples/ch07/` 提供基于固定 Zvt 叶微内核的 C 参考包装与反汇编验证。

## 本章小节目录

- [7.1 节：提供 Coral 真实 dot 形状和类型契约](01-dot-contract.md) `[待工程落地]`：接入 `min_dot_size` 与 tile verifier，约束 INT8 矩阵下界。
- [7.2 节：为合法矩阵建立可验证的 tile 表示](02-tile-representation.md) `[待工程落地]`：定义 `coral.tile_mma` 拟议 IR、数据打包与尾块零填充规则。
- [7.3 节：按固定 SDK 生成可执行的 Zvt 指令](03-zvt-instruction-gen.md) `[待工程落地]`：对接锁定 LLVM Zvt 补丁与设备微内核，生成可执行的 Zvt ELF。
- [7.4 节：验收 core0 矩阵、尾块与指令状态](04-single-core-matrix.md) `[待工程落地]`：验证对齐块、尾块与同会话 RVV→Zvt→RVV 状态切换。

## 导航

- 上一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md) · [总览与设计](../../tutorial.md) · [分节索引](../README.md)
