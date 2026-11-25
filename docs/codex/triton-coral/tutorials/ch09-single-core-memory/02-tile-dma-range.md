# 9.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段

## 1. 这节课做什么

`S7-02` 把有效逻辑元素转换成合法 DMA 区间，本章先做 `i32` 和 core0。每个 program 的计算基址继续使用 `pid*BLOCK`，搬运计划只准备该段实际需要的数据。

## 2. 代码和边界

[plan.py](../../examples/ch09/plan.py) 用 `build_plan(n, block)` 生成四步任务，每步使用显式字节区间。`row_spans()` 处理二维 strided 矩形，生成逐行的连续区间。stride 以元素计，提交时乘 4 转成字节。对只有一项有效数据的尾块，四字节拷贝已经满足物理 DMA 粒度。

`N=257, BLOCK=16` 时，一共有 17 个逻辑 program，最后一个只访问索引 256。若改为 i8 访存，须先证明扩展后的 padding 落在同一合法分配或改走其他搬运方式。逻辑 mask 的权限保持不变。

这段代码可复制到存储计划转换中。先算每个 program 的有效元素数，再用 `row_spans()` 生成物理区间，交给 9.1 的区间、权限和 owner 检查。零列不生成 DMA。

```python
def row_spans(base, rows, columns, row_stride):
    """Convert a strided i32 rectangle into exact byte spans."""
    if rows < 0 or columns < 0 or row_stride < columns:
        raise ValueError("invalid positive row stride")
    if not columns:
        return []
    return [(base + row * row_stride * 4, columns * 4) for row in range(rows)]

assert row_spans(0x60000000, 2, 3, 7) == [(0x60000000, 12), (0x6000001c, 12)]
assert row_spans(0x60000000, 1, 0, 7) == []
```

上面的断言可直接交给 `python3` 运行。每行发起独立的字节区间，因此 stride 中间的 padding 不进入 DMA。

## 3. 验证

执行 [9.4 参考测试](04-single-core-tiered.md#2-生成计划与设备镜像)。检查 `plan.json` 的 68 个任务，每个 tile 依次搬入、计算、回写，最后一个 DMA 只有 4 字节。二维参考使用两行、三列、stride=7，产生两个 12 字节段。非法 owner、越界和未对齐的操作在模型的 preflight 全部拒绝。
