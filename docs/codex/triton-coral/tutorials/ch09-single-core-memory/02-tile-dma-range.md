# 9.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段

## 1. 这节课做什么

`S7-02` 把有效逻辑元素转换成合法 DMA 区间，本章先做 `i32` 和 core0。每个 program 的计算基址继续使用 `pid*BLOCK`，搬运计划只准备该段实际需要的数据。

## 2. 代码和边界

[plan.py](../../examples/ch09/plan.py) 用 `build_plan(n, block)` 生成四步任务，每步使用显式字节区间。`row_spans()` 处理二维 strided 矩形，生成逐行的连续区间。stride 以元素计，提交时乘 4 转成字节。对只有一项有效数据的尾块，四字节拷贝已经满足物理 DMA 粒度。

`N=257, BLOCK=16` 时，一共有 17 个逻辑 program，最后一个只访问索引 256。若改为 i8 访存，须先证明扩展后的 padding 落在同一合法分配或改走其他搬运方式。逻辑 mask 的权限保持不变。

## 3. 验证

执行 [9.4 参考测试](04-single-core-tiered.md#2-生成计划与设备镜像)。检查 `plan.json` 的 68 个任务，每个 tile 依次搬入、计算、回写，最后一个 DMA 只有 4 字节。二维参考使用两行、三列、stride=7，产生两个 12 字节段。非法 owner、越界和未对齐的操作在模型的 preflight 全部拒绝。
