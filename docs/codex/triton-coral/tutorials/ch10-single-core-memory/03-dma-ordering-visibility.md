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

### 完整源码：`controller.c` 与 `EmitTieredDmaPlan.cpp`

```c
// examples/ch10/controller.c
#include "platform.h"

enum { TASK_COPY = 1, TASK_KERNEL = 2 };
enum { DMA_BASE = 0x50000100u };
enum { CTRL=0, STATUS=4, SRC=8, DST=12, BYTES=16, TAG=20, DONE_TAG=24, PROGRESS=32 };

typedef struct {
  uint32_t kind, src, dst, bytes, wait, signal, pid;
} PlanTask;

static uint32_t copy_sync(const PlanTask *task, uint32_t timeout) {
  if (read32(DMA_BASE + STATUS) & 1u)
    return DIE_BAD_CONFIG;
  write32(DMA_BASE + SRC, task->src);
  write32(DMA_BASE + DST, task->dst);
  write32(DMA_BASE + BYTES, task->bytes);
  write32(DMA_BASE + TAG, task->signal);
  memory_fence();
  write32(DMA_BASE + CTRL, 1);
  uint32_t begin = read32(SYSTEM_BASE + SYS_CYCLES);
  uint32_t status;
  while ((status = read32(DMA_BASE + STATUS)) & 1u)
    if (read32(SYSTEM_BASE + SYS_CYCLES) - begin >= timeout)
      return DIE_WAIT_TIMEOUT;
  if ((status & 6u) != 2u || read32(DMA_BASE + DONE_TAG) != task->signal ||
      read32(DMA_BASE + PROGRESS) != task->bytes)
    return DIE_BAD_RESULT;
  memory_fence();  // Success is published only after the writes complete.
  return 0;
}

static uint32_t launch_sync(const PlanTask *task, uint32_t entry, uint32_t n,
                            uint32_t grid, uint32_t timeout) {
  uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  uint32_t done = SHARED_BASE + 0xc00u;
  // Use the bases of full-size private views. The kernel computes pid*BLOCK.
  const uint32_t words[] = {2u, 68u, task->pid, 0u, 0u, grid, 1u, 1u, 0u,
                            0x10100u, 0x11000u, 0u, n, 0u, 0u, 0u, done};
  write32(csr, 3);
  write32(csr + 4, entry);
  write32(done, 0);
  for (unsigned i = 0; i < sizeof(words)/sizeof(words[0]); ++i)
    write32(coral_address(0, 0x10000u + 4u*i), words[i]);
  coral_start_mask(1);
  uint32_t result = coral_wait_mask(1, timeout);
  if (result)
    write32(csr, 3);
  return result;
}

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

```cpp
// examples/ch10/EmitTieredDmaPlan.cpp
// Coral Ch10：将单核分块任务描述自动构造成可验证的 coral_mem + coral_rt 分层 DMA 计划。
// 对应硬件路径：HBF (只读) -> 3D DRAM (暂存) -> core0 DTCM -> core0 Kernel -> 3D DRAM (输出)。
// 本文件编译链接自 CoralMem.td 与 CoralRT.td 生成的 TableGen 头文件，零手拼文本 IR。

#include "CoralMem.h"
#include "CoralRT.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include <cstdint>

namespace mlir::coral {

struct TieredTileSpec {
  uint32_t hbfInputAddr;     // HBF 只读源地址（如 0x80008000 + offset）
  uint32_t dramStageAddr;    // 3D DRAM 暂存地址（如 0x60010000）
  uint32_t dtcmInBusAddr;    // core0 DTCM 输入总线窗口（如 0x40010100）
  uint32_t dtcmOutBusAddr;   // core0 DTCM 输出总线窗口（如 0x40011000）
  uint32_t dramOutputAddr;   // 3D DRAM 最终输出地址（如 0x60020000 + offset）
  uint32_t localInAddr;      // core0 核内局部输入指针（0x00010100）
  uint32_t localOutAddr;     // core0 核内局部输出指针（0x00011000）
  uint32_t bytes;            // 本 tile 有效字节数（必须 > 0 且 4 字节对齐）
  uint32_t elemCount;        // 本 tile 有效元素数（传给 kernel 防越界）
  uint32_t totalElems;       // 全局张量元素数 N
  uint32_t gridX;            // 逻辑 Grid X 维大小
};

// 在单个 func::FuncOp 中按顺序发射一个 core0 分层 tile 的 5 条控制面 IR：
//   %e1 = coral_mem.copy  hbf -> dram
//   %e2 = coral_mem.copy  dram -> dtcm (owner=0, deps=[%e1])
//   %e3 = coral_rt.launch @kernel core_mask=1 (deps=[%e2])
//   %e4 = coral_mem.copy  dtcm -> dram (owner=0, deps=[%e3])
//         coral_rt.wait   %e4
// 生成完毕后自动受 CoralMem::CopyOp::verify() 与 CoralRT::LaunchOp::verify() 静态校验。
LogicalResult emitCore0TieredPlan(OpBuilder &builder,
                                  Location loc,
                                  StringRef kernelSymbol,
                                  const TieredTileSpec &tile) {
  if (tile.bytes == 0 || (tile.bytes & 3u) != 0)
    return failure();

  auto i32Ty = builder.getI32Type();
  auto eventTy = rt::EventType::get(builder.getContext());
  auto c32 = [&](uint32_t v) -> Value {
    return arith::ConstantIntOp::create(builder, loc, i32Ty, static_cast<int64_t>(v));
  };

  auto hbfAttr = builder.getStringAttr("hbf");
  auto dramAttr = builder.getStringAttr("dram");
  auto dtcmAttr = builder.getStringAttr("dtcm");
  auto bytesAttr = builder.getI32IntegerAttr(static_cast<int32_t>(tile.bytes));
  auto core0Owner = builder.getI32IntegerAttr(0);

  // Step 1: HBF -> 3D DRAM（无前驱依赖，不涉及 DTCM 故 owner 为空）
  auto copyInDram = mem::CopyOp::create(
      builder, loc, eventTy, c32(tile.hbfInputAddr), c32(tile.dramStageAddr),
      bytesAttr, hbfAttr, dramAttr, IntegerAttr{}, ValueRange{});

  // Step 2: 3D DRAM -> core0 DTCM（等待 Step 1 完成，强制标记 owner = 0）
  auto copyInDtcm = mem::CopyOp::create(
      builder, loc, eventTy, c32(tile.dramStageAddr), c32(tile.dtcmInBusAddr),
      bytesAttr, dramAttr, dtcmAttr, core0Owner, ValueRange{copyInDram.getDone()});

  // Step 3: 启动 core0 计算核（等待 Step 2 完成，core_mask = 1，传入核内局部地址）
  SmallVector<Value> kernelArgs = {
      c32(tile.localInAddr),
      c32(tile.localOutAddr),
      c32(tile.elemCount),
      c32(tile.totalElems),
  };
  auto launch = rt::LaunchOp::create(
      builder, loc, eventTy,
      FlatSymbolRefAttr::get(builder.getContext(), kernelSymbol),
      builder.getDenseI32ArrayAttr({static_cast<int32_t>(tile.gridX), 1, 1}),
      builder.getI32IntegerAttr(1), // core_mask = 0b0001（严格单核 core0）
      kernelArgs, ValueRange{copyInDtcm.getDone()});

  // Step 4: core0 DTCM -> 3D DRAM 回写（等待 core0 计算完成并进入 WFI）
  auto copyOutDram = mem::CopyOp::create(
      builder, loc, eventTy, c32(tile.dtcmOutBusAddr), c32(tile.dramOutputAddr),
      bytesAttr, dtcmAttr, dramAttr, core0Owner, ValueRange{launch.getDone()});

  // Step 5: 显式等待回写可见完成
  rt::WaitOp::create(builder, loc, copyOutDram.getDone());
  return success();
}

} // namespace mlir::coral
```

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

---

## 导航

- 上一节：[10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](02-tile-dma-range.md)
- 下一节：[10.4 节：先让一核完整搬入、计算并写回](04-single-core-tiered.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
