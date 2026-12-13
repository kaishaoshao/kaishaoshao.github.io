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
// 完整源码：examples/ch11/mmio_backend.c
// Build in the PicoRV32 control firmware against the pinned platform header.
#include "dispatch.h"
#include "platform.h"
#include "../../device/task_abi.h"

enum { DMA_BASE = 0x50000100u };
enum { CTRL = 0, STATUS = 4, SRC = 8, DST = 12, BYTES = 16,
       TAG = 20, DONE_TAG = 24, PROGRESS = 32 };
enum { DMA_BUSY = 1, DMA_DONE = 2, DMA_FAILED = 4 };
enum { CORAL_DMA_ERROR = -20, CORAL_CORE_ERROR = -21 };

// The context lives in the dispatcher for its entire submission. Grid and
// kernel ID describe the one device image already loaded on each chosen core.
static int start_task(void *opaque, const NcTask *task) {
  const CoralLaunchContext *context = opaque;
  if (task->kind == NC_COPY) {
    if (read32(DMA_BASE + STATUS) & DMA_BUSY)
      return 1;
    write32(DMA_BASE + SRC, task->src);
    write32(DMA_BASE + DST, task->dst);
    write32(DMA_BASE + BYTES, task->bytes);
    write32(DMA_BASE + TAG, task->signal);
    memory_fence();
    write32(DMA_BASE + CTRL, 1);
    return 0;
  }

  if (!task->core_mask || (task->core_mask & (task->core_mask - 1)) ||
      task->kernel_id != context->kernel)
    return NC_INVALID;
  unsigned core = (unsigned)__builtin_ctz(task->core_mask);
  CoralGrid coord;
  if (coral_grid_coord(context->grid, task->program_id, &coord))
    return NC_INVALID;
  uint32_t done = SHARED_BASE + 0xc00u + 4u * core;
  write32(coral_address(core, CLUSTER_CSR_ADDRESS), 3);
  write32(done, 0);
  // This lesson's frame maps args[0:2] to pointers, args[2:4] to i32 scalars.
  const uint32_t frame[] = {
      2, sizeof(NcKernelArgs),
      coord.x, coord.y, coord.z, context->grid.x, context->grid.y, context->grid.z,
      core, task->args[0], task->args[1], 0,
      task->args[2], task->args[3], 0, 0, done,
  };
  _Static_assert(sizeof(frame) == sizeof(NcKernelArgs), "unexpected v2 frame layout");
  for (unsigned i = 0; i < sizeof(frame) / sizeof(frame[0]); ++i)
    write32(coral_address(core, NC_ARGS_ADDRESS + 4u * i), frame[i]);
  coral_start_mask(task->core_mask);
  return 0;
}

static int poll_task(void *opaque, const NcTask *task) {
  (void)opaque;
  if (task->kind == NC_COPY) {
    unsigned status = read32(DMA_BASE + STATUS);
    if (status & DMA_BUSY)
      return 0;
    if (!(status & DMA_DONE) || (status & DMA_FAILED) ||
        read32(DMA_BASE + DONE_TAG) != task->signal ||
        read32(DMA_BASE + PROGRESS) != task->bytes)
      return CORAL_DMA_ERROR;
  } else {
    unsigned core = (unsigned)__builtin_ctz(task->core_mask);
    if ((read32(SYSTEM_BASE + SYS_FAULT) & task->core_mask) ||
        read32(coral_address(core, CLUSTER_CSR_ADDRESS + 0x10c)))
      return CORAL_CORE_ERROR;
    if (read32(SHARED_BASE + 0xc00u + 4u * core) != 1 ||
        !(read32(SYSTEM_BASE + SYS_WFI) & task->core_mask))
      return 0;
  }
  memory_fence();
  return 1; // nc_pump publishes the event after this return.
}

NcBackend coral_mmio_backend(CoralLaunchContext *context) {
  return (NcBackend){.context = context, .start = start_task, .poll = poll_task};
}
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

### 完整 C++ 源码：`examples/ch11/LowerMulticorePlan.cpp`

```cpp
// Coral Ch11：多核 DAG 控制面降级（支持 coral_rt.join 双事件合流与 1..15 多核掩码）
// 相比基础串行版 LowerControlPlan.cpp，本 Pass 完整支持：
//   1) 多条独立 lane 并行派发（每个 CopyOp / LaunchOp 绑定独立事件槽号 token）；
//   2) coral_rt.join(%e1, %e2) 双前驱事件合流 -> 直接映射到硬件 NcTask.wait[0..1]；
//   3) 降级为非阻塞入队接口 coral_rt_submit_copy / coral_rt_submit_launch 与同步点 coral_rt_wait_event，
//      直接对接 examples/ch11/dispatch.c 与 coralnpu/experiments/multicore/die/firmware/queue.c！

#include "CoralMem.h"
#include "CoralRT.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"

#include <cstdint>

namespace mlir::coral {
namespace {

static unsigned encodeRegion(StringRef name) {
  return llvm::StringSwitch<unsigned>(name)
      .Case("hbf", 1).Case("dram", 2).Case("dtcm", 3).Default(0);
}

// 声明或复核多核控制固件外部 ABI 函数（全部使用 i32 参数，匹配 RV32 PicoRV32 控制核）。
static LogicalResult ensureRuntimeDecl(ModuleOp module,
                                       OpBuilder &builder,
                                       Location loc,
                                       StringRef symName,
                                       unsigned numI32Args,
                                       bool returnsToken) {
  auto i32Ty = builder.getI32Type();
  SmallVector<Type> argTys(numI32Args, i32Ty);
  SmallVector<Type> resTys;
  if (returnsToken)
    resTys.push_back(i32Ty);
  auto expectedTy = builder.getFunctionType(argTys, resTys);

  if (auto existing = module.lookupSymbol<func::FuncOp>(symName)) {
    if (existing.getFunctionType() != expectedTy)
      return existing.emitError("multicore control ABI signature mismatch for ") << symName;
    return success();
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto decl = func::FuncOp::create(builder, loc, symName, expectedTy);
  decl.setPrivate();
  return success();
}

// 将一个依赖列表（最多 2 个前驱事件，可穿透 coral_rt.join）解析为 (wait0, wait1) 两个 i32 token。
static LogicalResult resolveWaitPair(
    Operation *op,
    ValueRange deps,
    const DenseMap<Value, Value> &eventToToken,
    const DenseMap<Value, std::pair<Value, Value>> &joinPairs,
    Value zeroToken,
    Value &wait0,
    Value &wait1) {
  SmallVector<Value, 2> flatTokens;
  for (Value dep : deps) {
    if (auto joinIt = joinPairs.find(dep); joinIt != joinPairs.end()) {
      flatTokens.push_back(joinIt->second.first);
      flatTokens.push_back(joinIt->second.second);
    } else if (auto tokIt = eventToToken.find(dep); tokIt != eventToToken.end()) {
      flatTokens.push_back(tokIt->second);
    } else {
      return op->emitError("unresolved predecessor coral_rt.event in DAG plan");
    }
  }
  if (flatTokens.size() > 2)
    return op->emitError("Coral NcTask hardware queue supports at most 2 wait dependencies");
  wait0 = flatTokens.size() >= 1 ? flatTokens[0] : zeroToken;
  wait1 = flatTokens.size() >= 2 ? flatTokens[1] : zeroToken;
  return success();
}

} // namespace

// 将含多核并发与 join 合流的 coral_mem/coral_rt 计划降级为有界队列提交调用：
//   %tok = func.call @coral_rt_submit_copy(queue, src, dst, bytes, from, to, owner, wait0, wait1)
//   %tok = func.call @coral_rt_submit_launch(queue, kid, gx, gy, gz, mask, a0, a1, a2, a3, wait0, wait1)
//          func.call @coral_rt_wait_event(queue, tok)
LogicalResult lowerMulticoreControlPlan(func::FuncOp function,
                                        const llvm::StringMap<unsigned> &kernelIds) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()) ||
      function.getNumArguments() == 0 || !function.getArgument(0).getType().isInteger(32))
    return function.emitError("multicore plan expects single-block function with i32 queue handle");

  ModuleOp module = function->getParentOfType<ModuleOp>();
  if (!module)
    return function.emitError("expected enclosing ModuleOp");

  OpBuilder builder(function.getContext());
  Location loc = function.getLoc();

  constexpr StringRef kSubmitCopy = "coral_rt_submit_copy";
  constexpr StringRef kSubmitLaunch = "coral_rt_submit_launch";
  constexpr StringRef kWaitEvent = "coral_rt_wait_event";

  if (failed(ensureRuntimeDecl(module, builder, loc, kSubmitCopy, 9, /*returnsToken=*/true)) ||
      failed(ensureRuntimeDecl(module, builder, loc, kSubmitLaunch, 12, /*returnsToken=*/true)) ||
      failed(ensureRuntimeDecl(module, builder, loc, kWaitEvent, 2, /*returnsToken=*/false)))
    return failure();

  Block &block = function.getBody().front();
  Value queueHandle = block.getArgument(0);
  auto i32Ty = builder.getI32Type();

  builder.setInsertionPointToStart(&block);
  Value zero = arith::ConstantIntOp::create(builder, loc, i32Ty, 0);

  DenseMap<Value, Value> eventToToken;
  DenseMap<Value, std::pair<Value, Value>> joinPairs;
  SmallVector<Operation *> toErase;

  for (Operation &op : llvm::make_early_inc_range(block.without_terminator())) {
    builder.setInsertionPoint(&op);
    auto c32 = [&](int64_t v) -> Value {
      return arith::ConstantIntOp::create(builder, op.getLoc(), i32Ty, v);
    };

    if (auto join = dyn_cast<rt::JoinOp>(op)) {
      auto lIt = eventToToken.find(join.getLeft());
      auto rIt = eventToToken.find(join.getRight());
      if (lIt == eventToToken.end() || rIt == eventToToken.end())
        return join.emitError("coral_rt.join operands must be defined prior events");
      // 将双输入 join 零开销记录为 (tokL, tokR)，直接映射到下游 NcTask.wait[0..1]！
      joinPairs[join.getDone()] = {lIt->second, rIt->second};
      toErase.push_back(&op);
    } else if (auto copy = dyn_cast<mem::CopyOp>(op)) {
      Value w0, w1;
      if (failed(resolveWaitPair(&op, copy.getDependencies(), eventToToken, joinPairs, zero, w0, w1)))
        return failure();
      int64_t owner = copy.getOwner().value_or(0);
      SmallVector<Value> args = {
          queueHandle, copy.getSource(), copy.getTarget(),
          c32(copy.getBytes()), c32(encodeRegion(copy.getFromRegion())),
          c32(encodeRegion(copy.getToRegion())), c32(owner), w0, w1,
      };
      auto call = func::CallOp::create(builder, op.getLoc(), kSubmitCopy, TypeRange{i32Ty}, args);
      eventToToken[copy.getDone()] = call.getResult(0);
      toErase.push_back(&op);
    } else if (auto launch = dyn_cast<rt::LaunchOp>(op)) {
      auto kidIt = kernelIds.find(launch.getKernel());
      if (kidIt == kernelIds.end())
        return launch.emitError("unknown kernel symbol in multicore launch: ") << launch.getKernel();
      Value w0, w1;
      if (failed(resolveWaitPair(&op, launch.getDependencies(), eventToToken, joinPairs, zero, w0, w1)))
        return failure();
      auto grid = launch.getGrid();
      SmallVector<Value> args = {
          queueHandle, c32(kidIt->second),
          c32(grid[0]), c32(grid[1]), c32(grid[2]),
          c32(launch.getCoreMask()),
      };
      for (unsigned i = 0; i < 4; ++i)
        args.push_back(i < launch.getArgs().size() ? launch.getArgs()[i] : zero);
      args.push_back(w0);
      args.push_back(w1);
      auto call = func::CallOp::create(builder, op.getLoc(), kSubmitLaunch, TypeRange{i32Ty}, args);
      eventToToken[launch.getDone()] = call.getResult(0);
      toErase.push_back(&op);
    } else if (auto wait = dyn_cast<rt::WaitOp>(op)) {
      Value w0, w1;
      if (failed(resolveWaitPair(&op, ValueRange{wait.getEvent()}, eventToToken, joinPairs, zero, w0, w1)))
        return failure();
      if (w0 != zero)
        func::CallOp::create(builder, op.getLoc(), kWaitEvent, TypeRange{}, ValueRange{queueHandle, w0});
      if (w1 != zero)
        func::CallOp::create(builder, op.getLoc(), kWaitEvent, TypeRange{}, ValueRange{queueHandle, w1});
      toErase.push_back(&op);
    }
  }

  for (Operation *dead : llvm::reverse(toErase))
    dead->erase();
  return success();
}

} // namespace mlir::coral
```

## 5. 区分控制队列通过和 kernel 运行通过

[宿主测试](../../examples/ch12/check_dispatch.c) 从真实队列的 start/poll 回调读取 PID 和 core，检查 75 个坐标各执行一次，并断言选中的核都被使用。这一层能发现调度与 ABI 参数中的问题。G6 还需要用设备轨迹和原始 `tl.program_id` kernel 结果证明地址和写回正确。

---

## 导航

- 上一节：[11.3 节：接通有界队列、核内隔离及回收](03-bounded-queue-isolation.md)
- 下一章：[第 12 章：多核分层与执行优化](../ch12-multicore-memory/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
