# 第 3 章 配置 Vortex CPU 并定义 TMC

接通 `-mcpu=vortex`、`xvortex` 和 RV64 ABI，在 MC 层完成第一条专用指令的编解码。

## 本章目录

- [L02.3 接通 CPU、feature 和 ABI 选择](03-cpu-and-features.md)
- [L02.4 实现第一条专用指令 TMC](04-tmc-mc.md)
- [L02.5 生成第一个设备对象](05-device-object.md)

## 开始前

先用普通 RISC-V 函数核对目标参数，再读 `RISCVFeatures.td`、`RISCVProcessors.td` 和 TMC 定义。用户分支中的 CPU 改动为 `2cbb216a2`，TMC 改动为 `0d3d3fcd2`。记录源码 HEAD、二进制版本和实际参数。[目标配置](../../architecture.md#isa-config)

## 完成这一章

- **通过条件** CPU 与 ABI 参数一致，TMC 汇编与反汇编能往返，关闭扩展时有诊断。对照原始字节、最终 `target-features` 和对象头。
- **交付产物** 保留 `store42.ll`、`store42.o`、MC 测试与编译命令。第 4 章用该对象做独立 ELF，第 5 章将同一个 kernel 接进 SDK。对应 T01、T02.2/T02.3/T02.6 的相关验收。

---

[上一章](README.md) · [全书目录](../../tutorial.md) · [下一章](../03-store42/README.md)
