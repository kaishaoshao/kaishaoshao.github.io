# 11.1 节：验证多核分层执行与恢复

## 1. 这节课做什么
- **功能目标**：组合 [第 9 章 core0 多级存储](../ch09-single-core-memory/04-single-core-tiered.md) 与 [第 10 章共享 SRAM 多核调度](../ch10-multicore-rt/04-multicore-semantics.md)，先验证四核分层执行的数值正确性与 DMA 故障恢复。
- **支持语法**：四核分层向量（`HBF → 3D DRAM → DTCM → 3D DRAM`）、四核分层矩阵与部分 DMA 故障注入恢复。
- **所属章节**：第 11 章（CLI 门禁参数：`--stage S10`）
- **实现注意**：多核分层沿用单核 DMA 协议与多核隔离约定，明确每块 DTCM 副本的 `owner`、数据版本与唯一写入者；故障发生后必须先确认计算核与 DMA 通道完全停止，再回收资源并重新提交。

## 2. 组合验证要点与恢复契约

本节对应的三个阶段用例定义在 [examples/stage_cases/s10_tiered.py](../../examples/stage_cases/s10_tiered.py)：

| 用例 | 路径 / 核掩码 | 验证要点 |
| --- | --- | --- |
| `S7.tiers.mask15.jit` | `HBF → DRAM → DTCM → DRAM`，`core_mask=15` | 257 元素分层向量在四核执行（单缓冲基线），结果与 core0 单核分层完全一致，核对每次搬运的 `owner`、版本、尾块与保护字。 |
| `S8.dot.17x19x35.mask15.jit` | `DRAM` 分层矩阵，`core_mask=15` | 复用单核 Zvt 矩阵 kernel，按 M/N 唯一分派输出 tile，核对尾块 padding、逐核 Zvt 指令状态及与单核结果一致性。 |
| `S10.dma-mid` | `HBF → DRAM → DTCM → DRAM`，`after_bytes=16` | 在四核分层计划中注入部分 DMA 故障，返回 `NC_DMA_ERROR`；保留停止确认、旧句柄失效与新会话可重启恢复的证据。 |

[trace_contract.py](../../examples/trace_contract.py) 同时约束：单通道 DMA 不得重入超订，同核上 DMA 与 kernel 不得重叠，所有传入核本地 DTCM 的输入均须有先行的生产者 DMA 事件。

### DMA 部分写入故障的 5 步安全恢复状态机

当 `S10.dma-mid` 在四核分层搬运中途注入部分写入故障（例如 `after_bytes=16`）时，控制固件与宿主驱动必须严格按以下 5 步状态机恢复，绝不能带病复用队列或把脏数据当合法输出：

```text
[1. 检测到部分写/进度不符]  DMA DONE_TAG/PROGRESS 异常 -> 返回 NC_DMA_ERROR
        │
        ▼
[2. 立即停止新任务入队]    禁止再调用 nc_submit()，保留当前队列与输出缓冲现场供审计
        │
        ▼
[3. 硬件静默排空（Quiesce）] 等待全部在途 DMA 与 4 颗计算核确认进入空闲/WFI（否则触发核复位）
        │
        ▼
[4. 失效旧句柄 + 代际递增]  释放残留事件槽并递增外层会话 generation（旧 Event token 永远返回 NC_STALE）
        │
        ▼
[5. 新会话重新提交并覆盖]  重新初始化 NcQueue，重新完整搬入/计算/写回并覆盖受损输出区
```

## 3. 测试与验证代码

先在宿主上运行 DMA 依赖与失效句柄契约测试，并生成 S10 请求核对用例字段：

```bash
"$CORAL_PYTHON" -B -m unittest discover -s "$CORAL_TUTORIAL"   -p test_suite.py -k "dma or replica" -v

"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S10   --case S7.tiers.mask15.jit --case S8.dot.17x19x35.mask15.jit   --case S10.dma-mid --emit-only --output "$CORAL_TEST_OUT/s10-requests"
```

接通四核分层设备适配器后，执行真实设备验收：

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S10   --case S7.tiers.mask15.jit --case S8.dot.17x19x35.mask15.jit   --case S10.dma-mid --adapter "$CORAL_ADAPTER"   --output "$CORAL_TEST_OUT/s10-correctness"
```

通过后带着同一输入、配置和单缓冲结果进入 [11.2 性能基线](02-profiling-baseline.md)。

## 4. 故障分支和重跑代码

[check_dispatch.c](../../examples/ch11/check_dispatch.c) 的 `check_recovery()` 对输出 DMA 注入部分写，测试等待返回错误、旧 token 无效，以及重新运行后覆盖完整输出。另一个负例把 pump 预算设为 0，验证函数返回时队列仍持有未完成任务。设备错误时保留队列和 buffer，只有确认 DMA 和 core 已经停止，再回收任务并清掉旧会话。若重建 `NcQueue`，还需更新外层会话标识，因为 `nc_queue_init` 会清零队列内 generation。命令见 [11.3](03-double-buffering-overlap.md)。
