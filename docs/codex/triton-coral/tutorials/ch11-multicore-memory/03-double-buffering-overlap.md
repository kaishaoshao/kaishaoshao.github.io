# 11.3 节：证明跨核搬运和计算有实际重叠

## 1. 这节课做什么
- **功能目标**：在四核分层正确性与单缓冲基线（[11.2 节](02-profiling-baseline.md)）成立后，引入双缓冲调度，证明跨核 DMA 搬运与计算存在真实的硬件时间轴重叠，并与单缓冲对比分项耗时。
- **支持语法**：双缓冲流水线（`buffer_policy="double"`）与跨核计算/DMA 重叠优化。
- **涉及方言**：`coral_mem` / `coral_rt` 双缓冲调度计划与 G10 重叠验收。
- **任务标记**：`S9-02`（历史保留任务 ID，归属阶段 `S10`：第 11 章 多核分层与执行优化）。
- **实现注意**：严格保护正在被计算核消费的 DTCM 缓冲区；继续遵守单 DMA 通道与同核 DMA/计算互斥约束；用设备时间轴证据区分“重叠成立”与“端到端性能收益”。

## 2. 核心设计：双缓冲隔离与跨核重叠契约

在当前 Coral 多核模型中，系统拥有 **1 个 DMA 引擎**和 **4 个计算核（core0–core3）**。同一核内不做 DMA 与计算并发，而是利用**核间错峰 + 双缓冲槽位**隐藏搬运延迟：当核 A 正在消费已搬入的 DTCM 数据执行计算时，DMA 通道为核 B 预取下一块输入或写回核 C 已完成的结果。

[trace_contract.py](../../examples/trace_contract.py) 对带有 `overlap` 特性的用例（如 `S9.overlap.jit`）检查以下四条硬性契约：

```python
# 1. 单通道 DMA 不能并发超订：任意两条 DMA 时间区间互不重叠。
need(not any(overlap(transfer, other) for other in transfers[i + 1:]),
     "single DMA channel is oversubscribed")

# 2. 同核 DMA 与 kernel 互斥：保护正在消费或写入的核私有 DTCM。
need(not any(transfer["core"] == e["core"] and overlap(transfer, e) for e in launches),
     "same-core DMA/kernel overlap is not enabled")

# 3. 输入搬入必须先于对应 kernel 执行，输出写回必须晚于对应 kernel 完成。
# 4. 必须存在真实的跨核搬运/计算重叠（某核的 DMA 与另一核的 launch 时间区间相交）：
need(any(t["core"] != e["core"] and overlap(t, e) for t in transfers for e in launches),
     "no cross-core transfer/compute overlap")
```

用例 `S9.overlap` / `S9.overlap.jit` 定义在 [examples/stage_cases/s10_tiered.py](../../examples/stage_cases/s10_tiered.py)，使用与 `S7.tiers.mask15.jit` 完全相同的 257 元素分层向量输入，并设置 `buffer_policy="double"` 与 `compare_single_buffer=True`，确保对比口径完全一致。

## 3. 解释说明与注释

- **安全回收与缓冲保护**：每份 DTCM 缓冲槽绑定明确的事件 token 与 `owner`。只有在对应计算事件与写回事件均完成后，控制核才能释放并复用该槽位；避免预取覆盖仍在消费中的数据。
- **区分“重叠成立”与“性能收益”**：
  - **重叠成立**由设备时间轴证明（至少存在跨核 `dma` 事件与 `launch` 事件的 `[start_cycle, end_cycle]` 相交）。
  - **性能收益**通过同一输入下的双缓冲全局周期跨度对比 [11.2 节](02-profiling-baseline.md) 的单缓冲基线得出。在小规模输入（如 257 元素）下，控制核调度与队列开销可能抵消部分收益，因此报告必须分别给出时间轴重叠证据与分项周期对比，不把两者混为一谈。
- **当前原型边界**：本仓库已具备双缓冲请求生成与时间轴契约校验器；真实的双缓冲固件调度与周期采样需在支持多核分层执行的 G10 适配器上验收。

### 把任务提交补成可编译的固件

- [tile_queue.c](../../examples/ch11/tile_queue.c) 定义 `submit_tile` 和 `retire_tile`，每个 slot 保留自己的 DRAM staging 和 DTCM input/output。通过 copy-out 事件回收之前的三个前驱，下一次使用同一 slot 才可能开始。
- [tile_add.c](../../examples/ch11/tile_add.c) 是 RV32 设备叶函数。参数帧传私有 tile 的局部地址和有效长度，仍保留全局 PID 供调度检查。首版做加 7。
- [controller.c](../../examples/ch11/controller.c) 装入 ELF 的 ITCM 段并提交队列，最后检查 17 次 launch、257 项结果和两个 guard。两 lane 放在两个不同 core 上，现有队列仍限制只有一条 DMA 并保护同核资源。

在教程仓库根目录执行：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch11/check_firmware.py \
  --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install" \
  --coralnpu "$workspace/coralnpu" \
  --out "$(mktemp -d /tmp/coral-tile-queue-XXXXXX)"
```

先得到 `PASS firmware queue host test`，再得到 `PASS RV32 link`。输出同时包含 `hbf-input.bin`。芯片仿真器需要在复位前把这些数据预载到 HBF 地址 `0x80008000`，然后加载对应的 controller 镜像。课程通过该接口构建设备代码，实际 RTL 跟踪和 G10 验收需要接入仿真 loader。

## 4. 测试与验证代码

先生成双缓冲验收请求，核对 `buffer_policy="double"`、`compare_single_buffer=true` 与 `S7.tiers.mask15.jit` 输入一致：

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S10   --case S9.overlap.jit --emit-only --output "$CORAL_TEST_OUT/s10-overlap-req"
```

接通真实 G10 多核分层适配器后，执行完整 S10 阶段门禁（同时回归单缓冲、矩阵、故障恢复与双缓冲重叠）：

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S10 --cumulative   --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g10"
```

通过条件：
1. `S9.overlap.jit` 的 257 元素输出结果与 `S7.tiers.mask15.jit`（单缓冲）及独立参考逐项一致；
2. 轨迹通过单通道 DMA 不超订、同核互斥与跨核 `dma`/`launch` 时间区间重叠校验；
3. 报告分别记录设备全局周期跨度、单/双缓冲分项耗时与宿主仿真耗时。
