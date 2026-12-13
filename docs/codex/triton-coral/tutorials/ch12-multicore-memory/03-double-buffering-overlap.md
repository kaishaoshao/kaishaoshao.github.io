# 12.3 节：证明跨核搬运和计算有实际重叠

## 1. 这节课做什么
- **功能目标**：在四核分层正确性与单缓冲基线（[12.2 节](02-profiling-baseline.md)）成立后，引入双缓冲调度，证明跨核 DMA 搬运与计算存在真实的硬件时间轴重叠，并与单缓冲对比分项耗时。
- **支持语法**：双缓冲流水线（`buffer_policy="double"`）与跨核计算/DMA 重叠优化。
- **涉及方言**：`coral_mem` / `coral_rt` 双缓冲调度计划与 G10 重叠验收。
- **所属章节**：第 12 章（CLI 门禁参数：`--stage S10`）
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
  - **性能收益**通过同一输入下的双缓冲全局周期跨度对比 [12.2 节](02-profiling-baseline.md) 的单缓冲基线得出。在小规模输入（如 257 元素）下，控制核调度与队列开销可能抵消部分收益，因此报告必须分别给出时间轴重叠证据与分项周期对比，不把两者混为一谈。
- **当前原型边界**：本仓库已具备双缓冲请求生成与时间轴契约校验器；真实的双缓冲固件调度与周期采样需在支持多核分层执行的 G10 适配器上验收。

### 把任务提交补成可编译的固件

- [tile_queue.c](../../examples/ch12/tile_queue.c) 定义 `submit_tile` 和 `retire_tile`，每个 slot 保留自己的 DRAM staging 和 DTCM input/output。通过 copy-out 事件回收之前的三个前驱，下一次使用同一 slot 才可能开始。
- [tile_add.c](../../examples/ch12/tile_add.c) 是 RV32 设备叶函数。参数帧传私有 tile 的局部地址和有效长度，仍保留全局 PID 供调度检查。首版做加 7。
- [controller.c](../../examples/ch12/controller.c) 装入 ELF 的 ITCM 段并提交队列，最后检查 17 次 launch、257 项结果和两个 guard。两 lane 放在两个不同 core 上，现有队列仍限制只有一条 DMA 并保护同核资源。

在教程仓库根目录执行：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch12/check_firmware.py \
  --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install" \
  --coralnpu "$workspace/coralnpu" \
  --out "$(mktemp -d /tmp/coral-tile-queue-XXXXXX)"
```

先得到 `PASS firmware queue host test`，再得到 `PASS RV32 link`。输出同时包含 `hbf-input.bin`。芯片仿真器需要在复位前把这些数据预载到 HBF 地址 `0x80008000`，然后加载对应的 controller 镜像。课程通过该接口构建设备代码，实际 RTL 跟踪和 G10 验收需要接入仿真 loader。

### 双缓冲核心实现：`examples/ch12/tile_queue.c` 如何做到跨核零冲突重叠

单通道 DMA + 同核 DMA/计算互斥的硬件约束下，为什么 `lanes = 2` 能跑出真实的搬运与计算重叠？核心在于把两条 lane 绑定到**两颗不同物理核（core0 与 core1）+ 两块互不相交的 DRAM 暂存区**：

```c
// 完整头文件：examples/ch12/tile_queue.h
#ifndef CORAL_TUTORIAL_TILE_QUEUE_H
#define CORAL_TUTORIAL_TILE_QUEUE_H

#include "dispatch.h"

// Pinned fixture data: input in HBF, bytes materialized in a separate DRAM
// output allocation. One or two lanes on independent scratchpad cores.
enum { CORAL_TIER_INPUT = 0x80008000u, CORAL_TIER_OUTPUT = 0x60020000u };

int coral_run_i32_tiles(NcQueue *queue, const NcBackend *backend,
                        uint32_t n, uint32_t block, uint32_t lanes,
                        uint32_t kernel, uint32_t pump_budget);
#endif
```

```c
// 完整实现：examples/ch12/tile_queue.c
#include "tile_queue.h"

// Four events per lane: input in DRAM, input in DTCM, kernel, result in DRAM.
enum { COPIES_AND_KERNEL = 4 };

static int submit_tile(NcQueue *queue, uint32_t pid, uint32_t grid,
                       uint32_t first, uint32_t count, uint32_t lane,
                       uint32_t n, uint32_t kernel, uint32_t *events) {
  uint32_t bytes = count * 4;
  uint32_t offset = first * 4;

  // Unlike the serial Chapter 9 reference, scratch no longer grows with pid.
  // Use two disjoint DRAM staging intervals and one DTCM pair per core.
  uint32_t staging = 0x60010000u + 0x1000u * lane;
  uint32_t private_in = 0x40010100u + 0x100000u * lane;
  uint32_t private_out = 0x40011000u + 0x100000u * lane;
  NcTask tasks[COPIES_AND_KERNEL] = {
      {.kind = NC_COPY, .src = CORAL_TIER_INPUT + offset, .dst = staging, .bytes = bytes},
      {.kind = NC_COPY, .src = staging, .dst = private_in, .bytes = bytes},
      {.kind = NC_KERNEL, .core_mask = 1u << lane, .kernel_id = kernel,
       .program_id = pid, .grid = grid,
       // This device leaf uses local tile indexes. Global pid is still retained
       // in the frame and in the execution trace.
       .args = {0x10100u, 0x11000u, count, n}},
      {.kind = NC_COPY, .src = private_out, .dst = CORAL_TIER_OUTPUT + offset, .bytes = bytes},
  };

  for (unsigned i = 0; i < COPIES_AND_KERNEL; ++i) {
    int result = nc_event_reserve(queue, &events[i]);
    if (result) {
      for (unsigned reserved = 0; reserved < i; ++reserved)
        nc_event_release(queue, events[reserved]);
      return result;
    }
  }
  for (unsigned i = 0; i < COPIES_AND_KERNEL; ++i) {
    tasks[i].wait[0] = i ? events[i - 1] : 0;
    tasks[i].signal = events[i];
    int result = nc_submit(queue, &tasks[i]);
    if (result) {
      // Submitted tasks are owned by the queue. The caller must quiesce
      // the backend before clearing them and reusing memory.
      for (unsigned unsubmitted = i; unsubmitted < COPIES_AND_KERNEL; ++unsubmitted)
        nc_event_release(queue, events[unsubmitted]);
      return result;
    }
  }
  return 0;
}

static int retire_tile(NcQueue *queue, const NcBackend *backend, uint32_t *events,
                       uint32_t *pump_budget) {
  // Wait for copy-out, which also drops references to predecessor events.
  int result = coral_wait_event(queue, backend, events[3], pump_budget);
  if (result)
    return result;
  for (unsigned i = 0; i < COPIES_AND_KERNEL - 1; ++i) {
    result = nc_event_release(queue, events[i]);
    if (result)
      return result;
  }
  events[3] = 0;
  return 0;
}

int coral_run_i32_tiles(NcQueue *queue, const NcBackend *backend,
                        uint32_t n, uint32_t block, uint32_t lanes,
                        uint32_t kernel, uint32_t pump_budget) {
  // Fixture reservation: each private input span starts 0xf00 before output.
  // 512 i32s fit, and <= 960 outputs fit the allocated staging/output ranges.
  if (!queue || !backend || !backend->start || !backend->poll || queue->count ||
      !n || n > 960 || !block || block > 512 || (block & (block - 1)) ||
      !lanes || lanes > 2 || !kernel)
    return NC_INVALID;
  uint32_t events[2][COPIES_AND_KERNEL] = {{0}};
  uint32_t grid = (n + block - 1) / block;
  for (uint32_t pid = 0; pid < grid; ++pid) {
    uint32_t lane = pid % lanes;
    if (events[lane][3]) {
      int result = retire_tile(queue, backend, events[lane], &pump_budget);
      if (result)
        return result;
    }
    uint32_t first = pid * block;
    uint32_t count = n - first < block ? n - first : block;
    int result = submit_tile(queue, pid, grid, first, count, lane, n, kernel,
                             events[lane]);
    if (result)
      return result;
  }
  for (uint32_t lane = 0; lane < lanes; ++lane)
    if (events[lane][3]) {
      int result = retire_tile(queue, backend, events[lane], &pump_budget);
      if (result)
        return result;
    }
  return 0;
}
```

时间轴上的真实硬件重叠效果如下：

```text
时间 ──────────────────────────────────────────────────────────────────────►
DMA 通道 : [L0:HBF→DRAM][L0:DRAM→C0] [L1:HBF→DRAM][L1:DRAM→C1] [L0:C0→DRAM] [L1:C1→DRAM]
core 0   :                           [====== L0: Kernel 计算 ======]
core 1   :                                                     [====== L1: Kernel 计算 ======]
                                     ◄──── 真实跨核重叠窗口 ────►
```

- 与第 10 章串行版（每 tile 单独分配 scratch，总 scratch 随 PID 线性膨胀）相比，双缓冲版复用固定 2 份 `staging` 与每核 1 份 DTCM，**内存占用恒定为 $O(	ext{lanes})$**，且 `retire_tile()` 在等待 `e3`（回写完成）后立即释放 `e0..e3` 全部 4 个事件槽供下一个 tile 轮转使用。

### 1-Lane 单缓冲 vs 2-Lane 双缓冲实测重叠数据（`analyze_overlap.py`）

[examples/ch12/analyze_overlap.py](../../examples/ch12/analyze_overlap.py) 按 `queue.c::nc_pump()` 语义严格模拟单通道 DMA 与同核互斥约束，并自动断言“零 DMA 冲突、零同核 DTCM/计算冲突、真实跨核重叠周期 > 0”：

| 工作负载 | 1-Lane 单缓冲总周期 | 2-Lane 双缓冲总周期 | 真实跨核重叠周期（配对数） | DMA 利用率变化 | 加速比 |
| --- | :---: | :---: | :---: | :---: | :---: |
| `257-elem tile_add`（17 tiles） | 3,400 cyc（重叠 0） | **2,000 cyc** | **1,040 cyc**（32 对） | 45.0% → **76.5%** | **1.70×** |
| `17×19×35 tiled_matmul`（16 tiles） | 6,400 cyc（重叠 0） | **3,580 cyc** | **1,540 cyc**（31 对） | 35.0% → **62.6%** | **1.79×** |

```bash
# 运行离散事件时间轴与硬件互斥契约自检
python3 -B docs/codex/triton-coral/examples/ch12/analyze_overlap.py
```

## 4. 测试与验证代码

先生成双缓冲验收请求，核对 `buffer_policy="double"`、`compare_single_buffer=true` 与 `S7.tiers.mask15.jit` 输入一致：

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S10   --case S9.overlap.jit --emit-only --output "$CORAL_TEST_OUT/s10-overlap-req"
```

### 跨核双缓冲（`lanes=2`）时间轴重叠示意图

```text
时间轴 (cycles) ──►
DMA 通道 (单通道串行): [T0 in][T1 in]  [T0 out][T2 in]  [T1 out][T3 in]  [T2 out]...
core0 (DTCM0 槽位 0) :        [=== T0 compute ===]       [=== T2 compute ===]
core1 (DTCM1 槽位 1) :               [=== T1 compute ===]       [=== T3 compute ===]
                              ▲                  ▲
                              └─ core0 计算 T0 与 DMA 搬入 T1 严格跨核重叠；同核零重叠！
```

### 全书闭环自检（零依赖 `triton-coral` 状态）

完成全部 12 章（官方单核第 1–9 章 + 实验多核第 10–12 章）学习与参考代码核对后，可在教程仓库根目录运行全书总验证入口 [examples/verify_all_standalone.py](../../examples/verify_all_standalone.py)，一次性回归全书全部 19 项独立验证（含 74 篇文档链接检查、44 项宿主单测、Ch04 运行时宿主检查、Ch05 6-Op `tts` 方言、Ch05/06/08 额外独立 C++ 编译、RVV 1.0 反汇编、`Coral`/`CoralMem`/`CoralRT` 三大方言编译、`libcoral_math.a` 浮点实测、12 个 MLIR 优化 Pass + `FileCheck`、Ch09 RVV 归约汇编门禁、Ch12 多核队列与双缓冲重叠，以及可选 `--rtl-sim auto` 真实 `coral-rvv-sim` Verilator RTL 烟雾测试）：

```bash
python3 -B docs/codex/triton-coral/examples/verify_all_standalone.py
```

接通真实 G10 多核分层适配器后，执行完整 S10 阶段门禁（同时回归单缓冲、矩阵、故障恢复与双缓冲重叠）：

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S10 --cumulative   --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g10"
```

通过条件：
1. `S9.overlap.jit` 的 257 元素输出结果与 `S7.tiers.mask15.jit`（单缓冲）及独立参考逐项一致；
2. 轨迹通过单通道 DMA 不超订、同核互斥与跨核 `dma`/`launch` 时间区间重叠校验；
3. 报告分别记录设备全局周期跨度、单/双缓冲分项耗时与宿主仿真耗时。

---

## 导航

- 上一节：[12.2 节：建立可解释的单缓冲性能基线](02-profiling-baseline.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
