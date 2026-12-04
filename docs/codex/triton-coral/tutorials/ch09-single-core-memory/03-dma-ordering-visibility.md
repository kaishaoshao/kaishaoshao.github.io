# 9.3 节：把 copy、launch、wait 和回写串成有序计划

## 1. 这节课做什么
- **功能目标**：把 copy、launch、wait 和回写串成有序计划。
- **支持语法**：`coral_mem.copy` 与数据版本依赖
- **涉及方言**：DMA 计划方言
- **阶段标记**：`S7-03`（所属章节：第 9 章：单核多级存储与显式 DMA（coral_mem））
- **实现注意**：消费者等待生产者可见完成。每次搬入和回写都要关联实际 buffer 版本。

## 2. 生成单核串行计划

单核 fixture 的执行路径是 HBF 搬到 3D DRAM，再搬到 core0 的 DTCM。PicoRV32 等两次 DMA 完成后启动 core0，等计算完成后把结果回写 3D DRAM。以下测试在教程仓库根目录运行，从实际 `plan.py` 取一个逻辑 program 的任务，核对顺序以及每步传递的完成编号。

```bash
python3 -B - <<'PY'
import sys
sys.path.insert(0, "docs/codex/triton-coral/examples/ch09")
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

[controller.c](../../examples/ch09/controller.c) 给出单核串行执行器。它先写 DMA 地址、长度和 tag，再启动并等待最终状态、tag 与 progress。到达可见完成后才放行后继。kernel 用 v2 帧启动 core0，等待 done 和 WFI 后才回写。任一任务出错立刻终止本次计划；平台必须确认停止或复位后才重启下一会话。ch10 再把这套依赖翻译到多核队列和带 generation 的事件。
DMA 校验地址和长度至少 4 字节对齐、范围合法且不重叠。最后一个写响应成功后发布完成。固件同时核对 `DONE_TAG` 与搬运进度，再让依赖开始。满四核的分层用例提交 28 个任务，包含 24 次 DMA。最后的 SRAM 搬运供测试台读回。Triton 端的 copy/launch/wait lowering 仍需要对接这套 C 接口。

控制器真正消费的是 `PlanTask` 数组。下面是 [controller.c](../../examples/ch09/controller.c) 中的串行调度入口。只有 `copy_sync()` 或 `launch_sync()` 成功返回才推进 `completed`，下一条任务才能使用新版本的数据。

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

## 4. 测试与验证代码

用现有 runner 准备一核分层请求，核对源区域、目标区域和 core mask。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S7 \
  --case S7.tiers.mask1 --emit-only --output "$CORAL_TEST_OUT/s7-copy-plan"
```

主机自检 `test_legal_dma_chain`、`test_rejects_input_dma_after_kernel` 和 `test_rejects_output_dma_before_kernel` 可以检查依赖判定。接通 core0 后，再运行 `S7.tiers.mask1` 与 JIT 镜像，核对真实搬运、数值与回写。已有的硬件回归可用于对照控制接口。

构建控制器镜像和运行设备测试的命令见 [9.4 节](04-single-core-tiered.md)。核对同一组数据的三次可见完成和一次 kernel 完成，确认任意一步失败后下游都不会继续执行。

## 5. 可选参考：为后续队列复用 `coral_mem`

这一版 ODS 使用 `!coral_rt.event`，其联合注册和 IR 测试放在第 10 章。第 9 章的单核串行控制器直接消费 `PlanTask`。

完整可编译源码位于 [examples/ch09/CoralMem.td](../../examples/ch09/CoralMem.td)、[CoralMem.h](../../examples/ch09/CoralMem.h) 与 [CoralMem.cpp](../../examples/ch09/CoralMem.cpp)（已在锁定 LLVM 24 SDK 通过 `mlir-tblgen` 与 `clang++` 编译校验）。

#### 1) TableGen 定义：`include/Dialect/CoralMem/CoralMem.td`

```tablegen
#ifndef CORAL_MEM_TD
#define CORAL_MEM_TD
include "CoralRT.td"

// 声明 coral_mem 方言，并声明依赖 coral_rt（复用统一的 !coral_rt.event 事件类型）。
def CoralMem_Dialect : Dialect {
  let name = "coral_mem";
  let cppNamespace = "::mlir::coral::mem";
  let dependentDialects = ["::mlir::coral::rt::CoralRTDialect"];
}

// coral_mem.copy：描述一次显式 DMA 搬运，返回完成事件 !coral_rt.event。
// - source / target : 源与目的 32 位系统总线地址
// - bytes           : 搬运字节数（必须 > 0 且 4 字节对齐）
// - from_region / to_region : 存储区域（只允许 hbf->dram、dram->dtcm、dtcm->dram）
// - owner           : 当任一端是私有 DTCM 时必须指定目标核号（0..3）
// - dependencies    : 最多 2 个不重复的前驱完成事件，保证生产者可见性
def CoralMem_CopyOp : Op<CoralMem_Dialect, "copy"> {
  let arguments = (ins I32:$source, I32:$target, I32Attr:$bytes,
                       StrAttr:$from_region, StrAttr:$to_region,
                       OptionalAttr<I32Attr>:$owner, Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
#endif
```

#### 2) 核心 Verifier：`lib/Dialect/CoralMem/CoralMem.cpp`

`CopyOp::verify()` 在 IR 层面把 5 条硬件存储契约全部锁死，非法计划在生成控制固件前就被拦截：
1. **合法路线与 HBF 只读保护**：只允许 `hbf→dram`、`dram→dtcm`、`dtcm→dram`，任何以 `hbf` 为目的端的写操作直接失败；
2. **非零且 4 字节对齐**：`bytes > 0 && bytes % 4 == 0`，且常量地址必须 4 字节对齐；
3. **DTCM `owner` 约束**：仅当 `from_region == "dtcm"` 或 `to_region == "dtcm"` 时必须提供 `owner ∈ [0, 3]`；
4. **队列硬件前驱上限**：`dependencies.size() <= 2` 且两个前驱事件不能相同（对应 `NcTask.wait[2]`）。

#### 3) 接入 `third_party/coral/` CMake 与 `load_dialects()`

按 [7.2 节](../ch07-matrix-zvt/02-tile-representation.md#step-3-接入-third_partycoral-构建链与-load_dialects) 相同的 `mlir_tablegen` 模板在 `include/Dialect/CoralMem/CMakeLists.txt` 生成 `CoralMemDialect.{h,cpp}.inc` 与 `CoralMemOps.{h,cpp}.inc`，再在 `triton_coral.cc` 的 `load_coral_dialects()` 中加载：

```cpp
context.loadDialect<mlir::coral::rt::CoralRTDialect,
                    mlir::coral::mem::CoralMemDialect>();
```

需要查看两种控制方言联合注册、事件依赖和队列计划时，使用第 10 章的完整用例。[10.2 节](../ch10-multicore-rt/02-coral-rt-dialect.md)

下一节在 core0 上跑通完整分层搬入、计算与写回闭环：[9.4 节：先让一核完整搬入、计算并写回](04-single-core-tiered.md)。
