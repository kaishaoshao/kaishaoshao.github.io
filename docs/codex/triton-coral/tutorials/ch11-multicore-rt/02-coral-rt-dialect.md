# 11.2 节：定义可验证的 coral_rt 启动与依赖计划

## 1. 这节课做什么

任务 `S6-02` 将标准 Triton 的逻辑 Grid 变成设备运行时可提交的任务。用 `coral_rt.launch` 描述 kernel 符号、设备参数、逻辑 Grid、允许的物理核与前驱。`wait` 消费完成事件，`join` 可以汇总多个事件。

## 2. 实现控制方言和串行 lowering

| 位置 | 完整代码和职责 |
| --- | --- |
| `include/Dialect/CoralRT/` 与 `lib/Dialect/CoralRT/` | [CoralRT.td](../../examples/ch11/CoralRT.td)、[CoralRT.h](../../examples/ch11/CoralRT.h)、[CoralRT.cpp](../../examples/ch11/CoralRT.cpp) 定义启动、等待、合流和事件类型。 |
| `include/Dialect/CoralMem/` 与 `lib/Dialect/CoralMem/` | [CoralMem.td](../../examples/ch10/CoralMem.td)、[CoralMem.h](../../examples/ch10/CoralMem.h)、[CoralMem.cpp](../../examples/ch10/CoralMem.cpp) 定义 DMA 并复用 RT 的事件类型。 |
| 现有 Coral 转换库 | [LowerControlPlan.h](../../examples/ch11/LowerControlPlan.h)、[LowerControlPlan.cpp](../../examples/ch11/LowerControlPlan.cpp) 从单 block 的 plan 生成两种控制固件调用。 |
| 多核模型的 PicoRV32 控制固件 | [control_abi.h](../../examples/ch11/control_abi.h)、[control_abi.c](../../examples/ch11/control_abi.c) 实现实际调用，用 [dispatch.c](../../examples/ch11/dispatch.c) 分派任务。 |

TableGen 的输入、输出命名和各个开关见 [check_dialects.py](../../examples/ch11/check_dialects.py)。采用项目 CMake 时沿用 [第 5.1 节](../ch05-structured-tts/01-tts-subset.md) 的 `mlir_tablegen` 和生成目标依赖模式。把两个 dialect 注册进控制侧 pass 的 registry。若要直接用 `triton-opt` 测试，也要将注册和库链接加到该工具。

### 1) TableGen 定义：`include/Dialect/CoralRT/CoralRT.td`（附逐行注释）

```tablegen
#ifndef CORAL_RT_TD
#define CORAL_RT_TD
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

// 声明 coral_rt 控制面方言；useDefaultTypePrinterParser = 1 自动生成 !coral_rt.event 的解析/打印。
def CoralRT_Dialect : Dialect {
  let name = "coral_rt";
  let cppNamespace = "::mlir::coral::rt";
  let useDefaultTypePrinterParser = 1;
}

// 自定义事件类型 !coral_rt.event：在 SSA 图中把 DMA 搬运与核启动串联成无环依赖图。
def CoralRT_Event : TypeDef<CoralRT_Dialect, "Event"> {
  let mnemonic = "event";
  let assemblyFormat = "";
}

class CoralRT_Op<string mnemonic, list<Trait> traits = []>
    : Op<CoralRT_Dialect, mnemonic, traits>;

// coral_rt.launch：描述一次多核 kernel 派发。
// - AttrSizedOperandSegments：因为同时存在两个可变长操作数段（args 和 dependencies），
//   必须加此 Trait，由 operandSegmentSizes 属性区分参数和前驱事件的分界。
def CoralRT_LaunchOp : CoralRT_Op<"launch", [AttrSizedOperandSegments]> {
  let arguments = (ins FlatSymbolRefAttr:$kernel, DenseI32ArrayAttr:$grid,
                       I32Attr:$core_mask, Variadic<I32>:$args,
                       Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}

def CoralRT_WaitOp : CoralRT_Op<"wait"> {
  let arguments = (ins CoralRT_Event:$event);
}

def CoralRT_JoinOp : CoralRT_Op<"join"> {
  let arguments = (ins CoralRT_Event:$left, CoralRT_Event:$right);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
#endif
```

### 2) 接入 `third_party/coral/` CMake 与 `triton_coral.cc`

在 `include/Dialect/CoralRT/CMakeLists.txt` 生成 6 个 `.inc` 文件（相比 `Coral.td` 多了 `Types.{h,cpp}.inc` 以支持自定义类型 `!coral_rt.event`）：

```cmake
set(LLVM_TARGET_DEFINITIONS CoralRT.td)
mlir_tablegen(CoralRTDialect.h.inc   -gen-dialect-decls  -dialect=coral_rt)
mlir_tablegen(CoralRTDialect.cpp.inc -gen-dialect-defs   -dialect=coral_rt)
mlir_tablegen(CoralRTTypes.h.inc     -gen-typedef-decls  -typedefs-dialect=coral_rt)
mlir_tablegen(CoralRTTypes.cpp.inc   -gen-typedef-defs   -typedefs-dialect=coral_rt)
mlir_tablegen(CoralRTOps.h.inc       -gen-op-decls       -op-include-regex=coral_rt\..*)
mlir_tablegen(CoralRTOps.cpp.inc     -gen-op-defs        -op-include-regex=coral_rt\..*)
add_public_tablegen_target(TritonCoralRTDialectIncGen)
```

在 `triton_coral.cc` 的 `load_coral_dialects()`（[7.2 节](../ch07-matrix-zvt/02-tile-representation.md#step-3-接入-third_partycoral-构建链与-load_dialects)）中追加注册，使 Triton Python 前端和 `triton-opt` 都能直接解析三个 Coral 专属方言：

```cpp
context.loadDialect<mlir::coral::CoralDialect,
                    mlir::coral::rt::CoralRTDialect,
                    mlir::coral::mem::CoralMemDialect>();
```

```cpp
registry.insert<mlir::coral::rt::CoralRTDialect,
                mlir::coral::mem::CoralMemDialect>();
```

[control-plan.mlir](../../examples/ch11/control-plan.mlir) 是可解析的完整示例。启动有四个 i32 参数和一个已完成的搬运依赖：

```mlir
%done = "coral_rt.launch"(%out, %private, %n, %delta, %ready) {
  kernel = @grid_ids, grid = array<i32: 5, 13, 1>, core_mask = 1 : i32,
  operandSegmentSizes = array<i32: 4, 1>
} : (i32, i32, i32, i32, !coral_rt.event) -> !coral_rt.event
"coral_rt.wait"(%done) : (!coral_rt.event) -> ()
```

这份计划有 65 个逻辑 program。[grid_ids.c](../../examples/ch11/grid_ids.c) 是标准 Triton 用例的 C 参照，读取首个绑定 `%out`，另外三个字作为本次控制 ABI 的占位。mask 为 1 表示仅 core0，改成 3 可分派到 core0 和 core1。verifier 检查维度、积是否溢出、掩码和依赖数量。`lowerSerialControlPlan(function, kernelIds)` 从第一参数取控制上下文句柄。加载器给预装 ELF 分配数值 ID，并通过 `kernelIds` 传给转换。调用控制程序前初始化 `CoralControl` 及队列。串行版的每个 C 调用会等写入对消费者可见才返回，编译器在这条路径移除局部 `wait/join`。需要退出串行或支持事件逃逸时再引入异步的控制任务表示。

### 3) 完整方言与串行降级源码：`CoralRT.h`、`CoralRT.cpp`、`LowerControlPlan.{h,cpp}`

```cpp
// examples/ch11/CoralRT.h
#ifndef CORAL_RT_H
#define CORAL_RT_H
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "CoralRTDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "CoralRTTypes.h.inc"
#define GET_OP_CLASSES
#include "CoralRTOps.h.inc"
#endif
```

```cpp
// examples/ch11/CoralRT.cpp
#include "CoralRT.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include <cstdint>

#include "CoralRTDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "CoralRTTypes.cpp.inc"
#define GET_OP_CLASSES
#include "CoralRTOps.cpp.inc"

using namespace mlir;
using namespace mlir::coral::rt;

void CoralRTDialect::initialize() {
  addTypes<EventType>();
  addOperations<
#define GET_OP_LIST
#include "CoralRTOps.cpp.inc"
      >();
}

LogicalResult LaunchOp::verify() {
  auto dimensions = getGrid();
  if (dimensions.size() != 3)
    return emitOpError("requires a three-dimensional grid");
  uint32_t total = 1;
  for (int32_t dimension : dimensions) {
    if (dimension <= 0 || total > UINT32_MAX / uint32_t(dimension))
      return emitOpError("requires a nonempty grid with a 32-bit program count");
    total *= uint32_t(dimension);
  }
  if (getCoreMask() == 0 || getCoreMask() > 15)
    return emitOpError("requires a nonzero four-bit core mask");
  if (getArgs().size() != 4)
    return emitOpError("requires four v2 argument words for the queue lesson");
  auto deps = getDependencies();
  if (deps.size() > 2 || (deps.size() == 2 && deps[0] == deps[1]))
    return emitOpError("requires at most two distinct predecessor events");
  return success();
}

LogicalResult JoinOp::verify() {
  if (getLeft() == getRight())
    return emitOpError("requires two distinct events");
  return success();
}
```

```cpp
// examples/ch11/LowerControlPlan.h
#ifndef CORAL_TUTORIAL_LOWER_CONTROL_PLAN_H
#define CORAL_TUTORIAL_LOWER_CONTROL_PLAN_H
#include "llvm/ADT/StringMap.h"
#include "mlir/Support/LLVM.h"

namespace mlir::func { class FuncOp; }
namespace mlir::coral {
LogicalResult lowerSerialControlPlan(func::FuncOp function,
                                     const llvm::StringMap<unsigned> &kernelIds);
}
#endif
```

```cpp
// examples/ch11/LowerControlPlan.cpp
#include "CoralMem.h"
#include "LowerControlPlan.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::coral {
namespace {
bool isPlanOp(Operation *op) {
  return isa<mem::CopyOp, rt::LaunchOp, rt::WaitOp, rt::JoinOp>(op);
}

unsigned memoryRegion(StringRef name) {
  // Match the firmware ABI constants in control_abi.h.
  return llvm::StringSwitch<unsigned>(name)
      .Case("hbf", 1).Case("dram", 2).Case("dtcm", 3).Default(0);
}
} // namespace

LogicalResult lowerSerialControlPlan(func::FuncOp function,
                                     const llvm::StringMap<unsigned> &kernelIds) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()) ||
      function.getNumArguments() == 0 || !function.getArgument(0).getType().isInteger(32))
    return function.emitError("control plan requires one block and an i32 control handle");

  Block &block = function.getBody().front();
  SmallVector<Operation *> plan;
  for (Operation &op : block) {
    if (!isPlanOp(&op))
      continue;
    for (Value operand : op.getOperands())
      if (isa<rt::EventType>(operand.getType()) &&
          (!operand.getDefiningOp() || operand.getDefiningOp()->getBlock() != &block ||
           !isPlanOp(operand.getDefiningOp())))
        return op.emitError("event must be local to the serial plan");
    for (Operation *user : op.getUsers())
      if (user->getBlock() != &block || !isPlanOp(user))
        return op.emitError("event escapes the serial plan");
    if (auto launch = dyn_cast<rt::LaunchOp>(&op)) {
      auto id = kernelIds.find(launch.getKernel());
      if (id == kernelIds.end() || id->second == 0)
        return op.emitError("no preloaded image ID for kernel ") << launch.getKernel();
    }
    plan.push_back(&op);
  }
  if (plan.empty())
    return success();

  auto module = function->getParentOfType<ModuleOp>();
  if (!module)
    return function.emitError("control plan requires a module symbol table");
  OpBuilder builder(function.getContext());
  constexpr StringLiteral copySymbol = "coral_plan_copy";
  constexpr StringLiteral launchSymbol = "coral_plan_launch";
  for (auto [name, count] : {std::pair<StringRef, unsigned>{copySymbol, 7}, {launchSymbol, 10}}) {
    auto type = builder.getFunctionType(SmallVector<Type>(count, builder.getI32Type()), {});
    if (auto existing = module.lookupSymbol(name)) {
      auto declaration = dyn_cast<func::FuncOp>(existing);
      if (!declaration || declaration.getFunctionType() != type)
        return function.emitError("control ABI symbol conflicts: ") << name;
    }
  }
  for (auto [name, count] : {std::pair<StringRef, unsigned>{copySymbol, 7}, {launchSymbol, 10}})
    if (!module.lookupSymbol(name)) {
      builder.setInsertionPointToStart(module.getBody());
      auto type = builder.getFunctionType(SmallVector<Type>(count, builder.getI32Type()), {});
      func::FuncOp::create(builder, function.getLoc(), name, type).setPrivate();
    }

  auto handle = function.getArgument(0);
  for (Operation *op : plan) {
    builder.setInsertionPoint(op);
    auto word = [&](unsigned value) -> Value {
      return arith::ConstantIntOp::create(builder, op->getLoc(), value, 32);
    };
    if (auto copy = dyn_cast<mem::CopyOp>(op)) {
      Value args[] = {handle, copy.getSource(), copy.getTarget(), word(copy.getBytes()),
                      word(memoryRegion(copy.getFromRegion())), word(memoryRegion(copy.getToRegion())),
                      word(copy.getOwner().value_or(0))};
      func::CallOp::create(builder, op->getLoc(), copySymbol, TypeRange{}, args);
    } else if (auto launch = dyn_cast<rt::LaunchOp>(op)) {
      auto grid = launch.getGrid();
      SmallVector<Value> args = {handle, word(kernelIds.lookup(launch.getKernel())),
                                 word(grid[0]), word(grid[1]), word(grid[2]), word(launch.getCoreMask())};
      llvm::append_range(args, launch.getArgs());
      func::CallOp::create(builder, op->getLoc(), launchSymbol, TypeRange{}, args);
    }
  }
  // Both calls wait for device-visible completion and trap on failure.
  // Therefore wait/join and their local token operands can be erased here.
  for (Operation *op : llvm::reverse(plan))
    op->erase();
  return success();
}
} // namespace mlir::coral
```

## 3. 测试与验证

先从教程仓库根目录编译方言与 lowering：

```bash
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"
python3 -B docs/codex/triton-coral/examples/ch11/check_dialects.py \
  --sdk "$sdk" --out "$(mktemp -d /tmp/coral-dialects-XXXXXX)"
```

预期 `PASS control dialects and serial conversion`。注册工具以后在同一命令附加 `--verify-opt /实际构建目录/bin/triton-opt`，执行 [control-plan.mlir](../../examples/ch11/control-plan.mlir) 的合法计划和三个诊断测试。控制侧 pass 调用 `lowerSerialControlPlan` 后，打印的 IR 应出现 `call @coral_plan_copy`、`call @coral_plan_launch`，且无局部 event。

然后准备标准 Triton 用例的执行请求。接通设备后用它对照 1/2/4 核的数值和逻辑坐标。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S6 \
  --case S6.grid.5x13.mask3 --emit-only --output "$CORAL_TEST_OUT/s6-launch-plan"
```

用 `S6.grid.3d.jit` 核对 75 个坐标不重不漏。用 `S6.dot.shared.mask15.jit` 复用 [单核矩阵](../ch07-matrix-zvt/04-single-core-matrix.md) 并检查物理核分派。队列回收与失效用例见 [11.3](03-bounded-queue-isolation.md)。

[10.3 的存储计划](../ch10-single-core-memory/03-dma-ordering-visibility.md) 与控制计划共用事件。若后续选用两个自定义方言，可以把搬运操作也放进 `coral_rt`，用同一套队列 lowering。静态区域标记仍可由 memref 的内存空间属性承载。

## 补充：将第 10 章的 DMA 计划接入事件队列

第 10 章的单核串行控制器直接消费 `PlanTask`。本章把相同的搬运约束接进 `coral_mem.copy`，通过 `!coral_rt.event` 连接核分派和完成事件。

完整可编译源码位于 [examples/ch10/CoralMem.td](../../examples/ch10/CoralMem.td)、[CoralMem.h](../../examples/ch10/CoralMem.h) 与 [CoralMem.cpp](../../examples/ch10/CoralMem.cpp)（已在锁定 LLVM 24 SDK 通过 `mlir-tblgen` 与 `clang++` 编译校验）。

### 1) TableGen 定义：`include/Dialect/CoralMem/CoralMem.td`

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

### 2) 核心 Verifier：`lib/Dialect/CoralMem/CoralMem.cpp`

`CopyOp::verify()` 在 IR 层面把 5 条硬件存储契约全部锁死，非法计划在生成控制固件前就被拦截：
1. **合法路线与 HBF 只读保护**：只允许 `hbf→dram`、`dram→dtcm`、`dtcm→dram`，任何以 `hbf` 为目的端的写操作直接失败；
2. **非零且 4 字节对齐**：`bytes > 0 && bytes % 4 == 0`，且常量地址必须 4 字节对齐；
3. **DTCM `owner` 约束**：仅当 `from_region == "dtcm"` 或 `to_region == "dtcm"` 时必须提供 `owner ∈ [0, 3]`；
4. **队列硬件前驱上限**：`dependencies.size() <= 2` 且两个前驱事件不能相同（对应 `NcTask.wait[2]`）。

### 3) 接入 `third_party/coral/` CMake 与 `load_dialects()`

按 [7.2 节](../ch07-matrix-zvt/02-tile-representation.md#step-3-接入-third_partycoral-构建链与-load_dialects) 相同的 `mlir_tablegen` 模板在 `include/Dialect/CoralMem/CMakeLists.txt` 生成 `CoralMemDialect.{h,cpp}.inc` 与 `CoralMemOps.{h,cpp}.inc`，再在 `triton_coral.cc` 的 `load_coral_dialects()` 中加载：

```cpp
context.loadDialect<mlir::coral::rt::CoralRTDialect,
                    mlir::coral::mem::CoralMemDialect>();
```

## 进阶：从串行降级升级到多核 DAG 队列降级（`LowerMulticorePlan.cpp`）

上面的 `LowerControlPlan.cpp` 先把单核串行计划跑通；当进入多核并发（`core_mask = 1..15`）并需要用 `coral_rt.join(%e1, %e2)` 汇总两条独立流水线的完成事件时，[examples/ch11/LowerMulticorePlan.cpp](../../examples/ch11/LowerMulticorePlan.cpp) 将控制面 IR 降级为**非阻塞队列入队调用**：

- **`coral_rt.join(%left, %right)` 零开销映射**：不生成任何运行时调用，直接把 `(tokL, tokR)` 记录到 `joinPairs`，下游 `CopyOp` / `LaunchOp` 自动把两个事件槽号填进硬件 `NcTask.wait[0..1]`（若扇入超过硬件上限 2 个前驱则编译期直接报错拒绝）；
- **统一非阻塞控制固件 ABI**：
  - `%tok = func.call @coral_rt_submit_copy(queue, src, dst, bytes, from, to, owner, wait0, wait1)`
  - `%tok = func.call @coral_rt_submit_launch(queue, kid, gx, gy, gz, mask, a0, a1, a2, a3, wait0, wait1)`
  - `func.call @coral_rt_wait_event(queue, tok)`

运行 `examples/ch11/check_dialects.py` 会将 `CoralRT.cpp`、`CoralMem.cpp`、`LowerControlPlan.cpp`、`EmitTieredDmaPlan.cpp` 与 `LowerMulticorePlan.cpp` 全部通过锁定 LLVM 24 `-Wall -Wextra -Werror` 编译成真实目标文件 `.o`。

---

## 导航

- 上一节：[11.1 节：参数化核数及有效核掩码](01-core-mask.md)
- 下一节：[11.3 节：接通有界队列、核内隔离及回收](03-bounded-queue-isolation.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

### LLVM 24 静态库编译约束（必加）

与 `Coral` / `tts` 方言一致，将 `CoralRT` 编为静态库并链接进 `libtriton.so` 时需加：

```cmake
target_compile_options(CoralRTDialect PRIVATE -fno-rtti -fno-exceptions)
```

### 完整头文件 `control_abi.h`

对应 [examples/ch11/control_abi.h](../../examples/ch11/control_abi.h)（控制核与生成计划之间的 C ABI 声明）：

```c
#ifndef CORAL_TUTORIAL_CONTROL_ABI_H
#define CORAL_TUTORIAL_CONTROL_ABI_H
#include "dispatch.h"

typedef struct {
  NcQueue *queue;
  CoralLaunchContext launch;
  uint32_t pump_budget;
} CoralControl;
enum { CORAL_MEMORY_HBF=1, CORAL_MEMORY_DRAM=2, CORAL_MEMORY_DTCM=3 };

// Parameters in the generated RV32 control program are all i32 words.
void coral_plan_copy(uint32_t handle, uint32_t src, uint32_t dst, uint32_t bytes,
                     uint32_t from, uint32_t to, uint32_t owner);
void coral_plan_launch(uint32_t handle, uint32_t kernel, uint32_t gx, uint32_t gy,
                       uint32_t gz, uint32_t mask, uint32_t x, uint32_t y,
                       uint32_t n, uint32_t delta);
#endif
```
