# 3.3 节：让 core0 顺序执行一至三维逻辑 Grid

`S2-03` 用早期 ABI 帧传入 `program_id(axis)` 和 `num_programs(axis)`，每次等待上一提交结束，再更新帧并重复启动。逻辑坐标由 Grid 决定，整个本节的物理核号为 0。非法 axis 或尺寸超出表示范围须在编译或提交时诊断。

| 用例 | 要观察什么 |
| --- | --- |
| `S2.abi-grid-tail` | `N=17`、`BLOCK=16`，两次启动，第二次只读写索引 16。 |
| `S2.grid.2d` | `5×13×1` 共 65 个坐标，每个回写一次。 |
| `S2.grid.3d` | `3×5×5` 共 75 个坐标，`(2,4,4)` 写下标 74，值为 5442。 |

网格 kernel 与 [物理调度章](../ch10-multicore-rt/01-core-mask.md) 共用一套源码。先看三维 TTIR 再核对实际适配器的执行。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.grid.3d --output "$CORAL_TEST_OUT/s2-grid-ir"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S2 \
  --case S2.abi-grid-tail --case S2.grid.2d --case S2.grid.3d \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s2-grid"
```

启动轨迹核对逻辑坐标、core0 和写回范围。针对全假 mask 同时核对实际访存，避免空结果掩盖越界读取。然后进入 [3.4 边界回归](04-block-boundary.md)。
