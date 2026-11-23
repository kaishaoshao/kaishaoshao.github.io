# 11.1 节：验证多核分层执行与恢复

`S7-05` 保留既有任务 ID，本课属于 `S10`。结合 [core0 多级存储](../ch09-single-core-memory/04-single-core-tiered.md) 与 [共享 SRAM 多核调度](../ch10-multicore-rt/04-multicore-semantics.md)，先验证四核分层正确性。

- 用 `S7.tiers.mask15.jit` 核对 257 元素分层向量结果，对照 core0，检查每次搬运的 owner、版本与写回。
- 用 `S8.dot.17x19x35.mask15.jit` 对照单核和共享 SRAM 的矩阵结果。按 M/N 唯一分派输出 tile，检查 padding 与逐核矩阵状态。
- 用 `S10.dma-mid` 保留部分 DMA 失败、停止、旧句柄失效和重启的证据。先确认资源停止，再回收并重新提交。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S10 \
  --case S7.tiers.mask15.jit --case S8.dot.17x19x35.mask15.jit \
  --case S10.dma-mid \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s10-correctness"
```

通过后带着同一输入和目标设置进入 [11.2 性能基线](02-profiling-baseline.md)。
