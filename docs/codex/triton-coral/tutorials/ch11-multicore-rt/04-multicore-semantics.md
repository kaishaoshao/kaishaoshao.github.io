# 11.4 节：验证多核调度保持 Triton program 语义

## 1. 这节课做什么
- **功能目标**：对比 core0 与共享 SRAM 多核（1/2/4 核）执行结果，验收多核调度严格保持 Triton program 语义。
- **支持语法**：三维逻辑 Grid（`3×5×5 = 75` programs）与共享 SRAM 矩阵（`17×19×35`）多核分派。
- **涉及方言**：`coral_rt` 与 G6 验收门禁。
- **所属章节**：第 11 章（CLI 门禁参数：`--stage S6`）
- **实现注意**：在整个执行轨迹中检查每个逻辑 program 的唯一执行、合法 `core_id`、正确的逻辑坐标映射以及同核不重叠约束。继续保持一个 program 由一个核完整执行。

## 2. 核心验证逻辑与轨迹契约

G6 门禁复用已验收的单核 Grid kernel（[s6_grid.py](../../examples/kernels/s6_grid.py)）与单核矩阵 kernel（[s8_dot.py](../../examples/kernels/s8_dot.py)），在共享 SRAM 上验证 1/2/4 核（`core_mask = 1, 3, 15`）结果与 core0 一致。

[trace_contract.py](../../examples/trace_contract.py) 对多核 `schedule` 轨迹强制执行以下不变量：

```python
# 1. 允许使用的物理核集合由 core_mask 位图决定，禁止派发到掩码外的核。
cores = {i for i in range(case["core_mask"].bit_length()) if case["core_mask"] & (1 << i)}

# 2. 当逻辑 program 数 >= 可用核数时，所有允许的物理核都必须实际参与执行。
# 3. 同一个物理核上的任意两次 launch 时间区间不得重叠：
need(not any(a["core"] == b["core"] and overlap(a, b) for b in launches[i + 1:]),
     "two programs overlap on one core")

# 4. 逻辑 Grid 中的每个坐标 (x, y, z) 恰好执行一次，不重不漏。
```

本节核心验收用例见 [examples/stage_cases/s6_grid.py](../../examples/stage_cases/s6_grid.py)：

| 用例 | 核掩码 | 验收重点 |
| --- | --- | --- |
| `S6.grid.5x13.mask1` / `mask3` / `mask15` | 1 / 3 / 15 | 65 个二维逻辑 program 跨 1/2/4 核分派，检查有界队列循环复用与唯一写入。 |
| `S6.grid.3d` / `S6.grid.3d.jit` | 15 | `3×5×5 = 75` 个三维 program，核对逻辑坐标 `(2, 4, 4)` 写入下标 `74`、值为 `5442`，其余 74 项逐一匹配。 |
| `S6.dot.shared.mask15` / `S6.dot.shared.mask15.jit` | 15 | 在共享 SRAM 上复用第 7 章单核 Zvt 矩阵 kernel（`17×19×35`），核对每个输出 tile 的唯一写入、尾块 padding 保护与 core0 数值完全一致。 |

## 3. 解释说明与注释

- **逻辑坐标与物理核解耦**：多核调度只改变 program 落到哪一个物理核以及执行顺序，不改变 `tl.program_id(0/1/2)` 与 `tl.num_programs(0/1/2)` 的语义。`core_id` 仅用于资源隔离与轨迹审计，不能替代逻辑坐标。
- **跨核并发边界**：本节验收的 Grid 与矩阵输出按 program / tile 互不相交。若后续启用跨核原子竞争、共享内存序或跨核协作进展，必须补充专门的并发与内存序测试用例，不能由无竞争用例代替签核。
- **当前原型边界**：本仓库当前提供完整的宿主轨迹契约单测与请求生成器（`--emit-only`）；真实多核硬件/RTL 数值与轨迹验证需通过 G6 设备适配器完成。

### 硬件控制面握手：`examples/ch11/mmio_backend.c` 如何把逻辑 PID 写入指定物理核

多核语义不漂移的关键，在于控制核固件 [mmio_backend.c](../../examples/ch11/mmio_backend.c) 严格区分**逻辑三维坐标**与**目标物理核寄存器窗口**：

```c
/* 节选自 examples/ch11/mmio_backend.c::start_task() */
unsigned core = (unsigned)__builtin_ctz(task->core_mask); // 每次提交严格单比特选中 1 颗核
CoralGrid coord;
if (coral_grid_coord(context->grid, task->program_id, &coord)) return NC_INVALID;

uint32_t done = SHARED_BASE + 0xc00u + 4u * core;         // 每核独立完成槽：0x20000C00 + 4*core
write32(done, 0);
const uint32_t frame[] = {
    2, sizeof(NcKernelArgs),
    coord.x, coord.y, coord.z,                            // 写入逻辑 program_id[0..2]
    context->grid.x, context->grid.y, context->grid.z,    // 写入逻辑 num_programs[0..2]
    core, task->args[0], task->args[1], 0,
    task->args[2], task->args[3], 0, 0, done,
};
/* 将 ABI v2 参数帧逐字写入核 core 的独立 DTCM 总线窗口，再拉高核启动掩码 */
for (unsigned i = 0; i < 17; ++i)
  write32(coral_address(core, NC_ARGS_ADDRESS + 4u * i), frame[i]);
coral_start_mask(task->core_mask);
```

`poll_task()` 则同时轮询目标核完成字 `done == 1`、硬件 `WFI` 状态以及全局 `SYS_FAULT` / 核内异常 CSR，确保任一物理核异常都能被立即隔离上报。

## 4. 测试与验证代码

先在宿主上运行多核轨迹校验器的正负单测，并生成 G6 请求检查 `grid`、`core_mask` 和期望契约（按 [第一次运行](../../README.md#第一次运行) 设置环境变量）：

```bash
# 1. 验证多核轨迹契约（错核、漏执行、同核重叠与方向校验）
"$CORAL_PYTHON" -B -m unittest discover -s "$CORAL_TUTORIAL"   -p test_suite.py -k test_grid -v

# 2. 生成 S6.grid.3d 与 S6.dot.shared.mask15 的源码 TTIR 与执行请求预览
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/dump_ttir.py" --stage S6   --case S6.grid.3d --case S6.dot.shared.mask15   --output "$CORAL_TEST_OUT/s6-ttir"

"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S6   --case S6.grid.3d.jit --case S6.dot.shared.mask15.jit   --emit-only --output "$CORAL_TEST_OUT/s6-requests"
```

接通支持 1/2/4 核分派的真实 Coral 适配器后，运行完整 G6 阶段门禁：

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/run_stage.py" --stage S6 --cumulative   --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g6"
```

通过条件：`test_grid` 单测全通过；真实 G6 报告中 `S6.grid.*` 与 `S6.dot.shared.mask15.jit` 的全部输出与独立参考逐项一致，且轨迹证明每个 program 在合法核上唯一执行、同核无重叠。通过后进入 [第 12 章：多核分层与执行优化](../ch12-multicore-memory/README.md)。

## 4.5 `LowerMulticorePlan.cpp` 如何把逻辑 Grid 降成四核轮转 + `coral_rt.join`

在 [11.2 节](02-coral-rt-dialect.md) 的 `LowerControlPlan.cpp` 验证完单核串行事件链后，[examples/ch11/LowerMulticorePlan.cpp](../../examples/ch11/LowerMulticorePlan.cpp) 进一步把多个独立 `coral_rt.launch` 按 `core_mask` 展开成真正的多核并发提交并在出口用 `coral_rt.join` 收口：

```mlir
// 降级前（逻辑并行 Grid：4 个无数据依赖的 tile）：
%t0 = coral_rt.launch @vector_add() {pid = 0 : i32} : () -> !coral_rt.event
%t1 = coral_rt.launch @vector_add() {pid = 1 : i32} : () -> !coral_rt.event
%t2 = coral_rt.launch @vector_add() {pid = 2 : i32} : () -> !coral_rt.event
%t3 = coral_rt.launch @vector_add() {pid = 3 : i32} : () -> !coral_rt.event

// LowerMulticorePlan (core_mask = 15) 降级后：分配独立物理核号并显式汇聚
%e0 = coral_rt.launch @vector_add() {core = 0 : i32, pid = 0 : i32} : () -> !coral_rt.event
%e1 = coral_rt.launch @vector_add() {core = 1 : i32, pid = 1 : i32} : () -> !coral_rt.event
%e2 = coral_rt.launch @vector_add() {core = 2 : i32, pid = 2 : i32} : () -> !coral_rt.event
%e3 = coral_rt.launch @vector_add() {core = 3 : i32, pid = 3 : i32} : () -> !coral_rt.event
%done = coral_rt.join %e0, %e1, %e2, %e3 : (!coral_rt.event, !coral_rt.event, !coral_rt.event, !coral_rt.event) -> !coral_rt.event
coral_rt.wait %done : !coral_rt.event
```

编译校验整套控制方言与多核降级 Pass（包含 `CoralMem`、`CoralRT`、`EmitTieredDmaPlan`、`LowerControlPlan` 与 `LowerMulticorePlan`）：

```bash
python3 -B docs/codex/triton-coral/examples/ch11/check_dialects.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}" \
  --out /tmp/coral-ch11-dialects
```

## 5. 区分控制队列通过和 kernel 运行通过

[宿主测试](../../examples/ch12/check_dispatch.c) 从真实队列的 start/poll 回调读取 PID 和 core，检查 75 个坐标各执行一次，并断言选中的核都被使用。这一层能发现调度与 ABI 参数中的问题。G6 还需要用设备轨迹和原始 `tl.program_id` kernel 结果证明地址和写回正确。

---

## 导航

- 上一节：[11.3 节：接通有界队列、核内隔离及回收](03-bounded-queue-isolation.md)
- 下一章：[第 12 章：多核分层与执行优化](../ch12-multicore-memory/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
