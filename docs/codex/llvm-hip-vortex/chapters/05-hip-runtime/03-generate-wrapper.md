# L05.3 自动生成 wrapper 与参数描述

把第 5 章手写的参数解包变为编译器产物。先用只有一个指针的 `store42` 验证生成，再增加有混合参数的 vecadd。

> 这是实现练习。wrapper 与参数描述按同一设备布局生成。

## 先沿用 SDK 验证自动生成的入口

1. 从第 2 章的逻辑 kernel 标记找出需要包装的函数定义。生成遵循现有 native ABI 的入口，`a0` 接收参数区地址。由 wrapper 依次读取形参并调用原函数。
2. 依据设备 DataLayout 记录每个参数的 kind、size、alignment、offset，并记录总大小和格式版本。让该描述、wrapper 与入口符号一起进入 device 产物。
3. 保留第 8 章的显式模块加载。先把 `store42` 的手写 wrapper 换为生成版本，查看 IR 和 ELF 入口并读回 42。通过后加入四参数 vecadd。

## 逐字节验收

- `store42(int*)` 只有一个设备地址，offset 为 0。生成入口从该槽位读取 8 字节。
- vecadd 采用本教程的 32 字节示例时，三个地址在 0/8/16，`n=37` 在 24 写入小端 `25 00 00 00`，尾部按约定对齐。两个签名都执行并检查实际读值。[参数布局](../../compiler-sim-contract.md#hip-参数布局示例拟定契约待实现)
- 给加载方未知版本、越界或重叠的描述，期望在提交前失败。

host 的 `void**` 保存各参数值在 host 内存中的位置。runtime 逐个读取值，再按表序列化。支持零形参时核对 SDK 在 `args_size=0` 下的路径和前次参数的生命周期。交付生成的 IR、入口表和 ABI 测试供下一节的 host stub 使用。

---

[上一节 · L05.2](02-module-launch.md) · [本章目录](chapter-09-offload.md) · [下一节 · L05.4](04-host-stub.md)
