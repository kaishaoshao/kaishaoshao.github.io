# 10.3 节：把 copy、launch、wait 和回写串成有序计划

## 1. 这节课做什么
- **功能目标**：把 copy、launch、wait 和回写串成有序计划。
- **支持语法**：`coral_mem.copy` 与数据版本依赖
- **涉及方言**：DMA 计划方言
- **所属章节**：第 10 章（CLI 门禁参数：`--stage S7`）
- **实现注意**：消费者等待生产者可见完成。每次搬入和回写都要关联实际 buffer 版本。

## 2. 生成单核串行计划

单核 fixture 的执行路径是 HBF 搬到 3D DRAM，再搬到 core0 的 DTCM。运行时等两次 DMA 完成后启动 core0，等计算完成后把结果回写 3D DRAM。以下测试在教程仓库根目录运行，从实际 `plan.py` 取一个逻辑 program 的任务，核对顺序以及每步传递的完成编号。

```bash
python3 -B - <<'PY'
import sys
sys.path.insert(0, "docs/codex/triton-coral/examples/ch10")
from plan import build_plan, validate

tasks = build_plan(n=16, block=16)
validate(tasks)
assert [task.kind for task in tasks] == ["copy", "copy", "kernel", "copy"]
assert [(task.source.region, task.target.region) for task in tasks] == [
    ("hbf", "dram"), ("dram", "dtcm"), ("dtcm", "dtcm"), ("dtcm", "dram"),
]
assert [(task.wait, task.signal) for task in tasks] == [(0, 1), (1, 2), (2, 3), (3, 4)]
assert all(task.pid == 0 for task in tasks)
assert tasks[2].source.owner == tasks[2].target.owner == 0
print("PASS: core0 serial DMA plan")
PY
```

## 3. 解释说明与注释

[controller.c](../../examples/ch10/controller.c) 给出单核串行执行器。它先写 DMA 地址、长度和 tag，再启动并等待最终状态、tag 与 progress。到达可见完成后才放行后继。kernel 用 v2 帧启动 core0，等待 done 和 WFI 后才回写。任一任务出错立刻终止本次计划；平台必须确认停止或复位后才重启下一会话。
DMA 校验地址和长度至少 4 字节对齐、范围合法且不重叠。最后一个写响应成功后发布完成。固件同时核对 `DONE_TAG` 与搬运进度，再让依赖开始。本章严格限定在单核 core0 串行执行（每个 tile 固定提交 4 步任务：3 次 DMA + 1 次 core0 计算）；满四核分层调度（28 个任务、24 次 DMA）见 [12.1 节](../ch12-multicore-memory/01-multicore-recovery.md)。Triton 端的 copy/launch/wait lowering 仍需要对接这套 C 接口。

控制器真正消费的是 `PlanTask` 数组。下面是 [controller.c](../../examples/ch10/controller.c) 中的串行调度入口。只有 `copy_sync()` 或 `launch_sync()` 成功返回才推进 `completed`，下一条任务才能使用新版本的数据。

```c
uint32_t run_plan(const PlanTask *tasks, unsigned count, uint32_t entry,
                  uint32_t n, uint32_t grid, uint32_t timeout) {
  // Caller validates the entire generated plan, loads the kernel and preloads HBF.
  uint32_t completed = 0;
  for (unsigned i = 0; i < count; ++i) {
    const PlanTask *task = &tasks[i];
    if (task->wait != completed || task->signal != completed + 1)
      return DIE_BAD_CONFIG;
    uint32_t error;
    if (task->kind == TASK_COPY)
      error = copy_sync(task, timeout);
    else if (task->kind == TASK_KERNEL)
      error = launch_sync(task, entry, n, grid, timeout);
    else
      return DIE_BAD_CONFIG;
    if (error)
      return error;  // Stop submitting. Caller resets/revalidates before reuse.
    completed = task->signal;
  }
  return 0;
}
```

### 主线编译器如何对接这套 4 步有序计划？

第 2–8 章生成的计算核 ELF **完全不用重写**——核内 kernel 仍然假设输入/输出已在自己本地 DTCM（`0x00010100` / `0x00011000`）。第 10 章在宿主/控制面新增的是一层**外层数据搬运与启动计划**：

```text
Triton Kernel (Ch05/Ch08 已编译为 core0 ELF) + 10.2 节推导出的合法 Tile/DMA 段
  │
  ▼ 控制面计划构造 (coral_mem + coral_rt IR -> PlanTask[] 数组)
  │   Step 1: %e1 = coral_mem.copy  HBF[src]  -> DRAM[stage]       (wait=0, signal=1)
  │   Step 2: %e2 = coral_mem.copy  DRAM[stage] -> DTCM0[in]       (wait=1, signal=2, owner=0)
  │   Step 3: %e3 = coral_rt.launch @kernel core_mask=1 args=(...) (wait=2, signal=3)
  │   Step 4: %e4 = coral_mem.copy  DTCM0[out] -> DRAM[dst]        (wait=3, signal=4, owner=0)
  │   Step 5:       coral_rt.wait   %e4
  ▼
PicoRV32 控制固件 controller.c::run_plan() 严格按 wait==completed 推进并核对 DONE_TAG
```

- **同核严格串行**：在 core0 单核模式下，Step 2 搬入 DTCM 完成后才允许 Step 3 启动 core0，Step 3 看到 `done=1` 且 core0 进入 `WFI` 后才允许 Step 4 回写，彻底杜绝 DMA 与计算核争用同一块 DTCM。
- **向上演进到第 12 章双缓冲**：第 12.3 节只需把同一个 4 步模板复制到两个不同核（core0 + core1）的两条 lane，就能在不违反同核互斥的前提下让一条 lane 的 DMA 与另一条 lane 的计算真正硬件重叠。

## 4. 测试与验证代码

用现有 runner 准备一核分层请求，核对源区域、目标区域和 core mask。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S7 \
  --case S7.tiers.mask1 --emit-only --output "$CORAL_TEST_OUT/s7-copy-plan"
```

主机自检 `test_legal_dma_chain`、`test_rejects_input_dma_after_kernel` 和 `test_rejects_output_dma_before_kernel` 可以检查依赖判定。接通 core0 后，再运行 `S7.tiers.mask1` 与 JIT 镜像，核对真实搬运、数值与回写。已有的硬件回归可用于对照控制接口。

构建控制器镜像和运行设备测试的命令见 [10.4 节](04-single-core-tiered.md)。核对同一组数据的三次可见完成和一次 kernel 完成，确认任意一步失败后下游都不会继续执行。

### 具体 MLIR IR 示例：`EmitTieredDmaPlan.cpp` 产出的 4 步有序事件链

[examples/ch10/EmitTieredDmaPlan.cpp](../../examples/ch10/EmitTieredDmaPlan.cpp) 将每个逻辑 tile 的片外搬运与 core0 启动发射为可被 MLIR Verifier 检查的显式事件链（SSA 值 `%e1..%e4` 强制定义先于使用，从源头杜绝乱序 DMA）：

```mlir
// 单核 core0（owner = 0, core_mask = 1）单个 64B tile 的有序计划 IR：
%e1 = coral_mem.copy {src_region = "hbf",  dst_region = "dram", bytes = 64 : i32} : () -> !coral_rt.event
%e2 = coral_mem.copy %e1 {src_region = "dram", dst_region = "dtcm", owner = 0 : i32, bytes = 64 : i32} : (!coral_rt.event) -> !coral_rt.event
%e3 = coral_rt.launch @add7(%e2) {core_mask = 1 : i32, pid = 0 : i32} : (!coral_rt.event) -> !coral_rt.event
%e4 = coral_mem.copy %e3 {src_region = "dtcm", dst_region = "dram", owner = 0 : i32, bytes = 64 : i32} : (!coral_rt.event) -> !coral_rt.event
coral_rt.wait %e4 : !coral_rt.event
```

用 [examples/ch11/check_dialects.py](../../examples/ch11/check_dialects.py) 可在宿主直接编译校验 `CoralMem`、`CoralRT` 与 `EmitTieredDmaPlan.cpp`：

```bash
python3 -B docs/codex/triton-coral/examples/ch11/check_dialects.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}" \
  --out /tmp/coral-ch10-dialects
```

预期输出：`PASS control dialects, tiered DMA emitter, and serial/multicore lowering (TableGen and C++ objects)`。

下一节在 core0 上跑通完整分层搬入、计算与写回闭环：[10.4 节：先让一核完整搬入、计算并写回](04-single-core-tiered.md)。
