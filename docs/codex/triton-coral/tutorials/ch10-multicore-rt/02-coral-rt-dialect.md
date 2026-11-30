# 10.2 节：定义可验证的 coral_rt 启动与依赖计划

## 1. 这节课做什么

任务 `S6-02` 将标准 Triton 的逻辑 Grid 变成可由 PicoRV32 控制核提交的任务。用 `coral_rt.launch` 描述 kernel 符号、设备参数、逻辑 Grid、允许的物理核与前驱。`wait` 消费完成事件，`join` 可以汇总多个事件。

## 2. 实现控制方言和串行 lowering

| 位置 | 完整代码和职责 |
| --- | --- |
| `include/Dialect/CoralRT/` 与 `lib/Dialect/CoralRT/` | [CoralRT.td](../../examples/ch10/CoralRT.td)、[CoralRT.h](../../examples/ch10/CoralRT.h)、[CoralRT.cpp](../../examples/ch10/CoralRT.cpp) 定义启动、等待、合流和事件类型。 |
| `include/Dialect/CoralMem/` 与 `lib/Dialect/CoralMem/` | [CoralMem.td](../../examples/ch09/CoralMem.td)、[CoralMem.h](../../examples/ch09/CoralMem.h)、[CoralMem.cpp](../../examples/ch09/CoralMem.cpp) 定义 DMA 并复用 RT 的事件类型。 |
| 现有 Coral 转换库 | [LowerControlPlan.h](../../examples/ch10/LowerControlPlan.h)、[LowerControlPlan.cpp](../../examples/ch10/LowerControlPlan.cpp) 从单 block 的 plan 生成两种控制固件调用。 |
| PicoRV32 控制固件 | [control_abi.h](../../examples/ch10/control_abi.h)、[control_abi.c](../../examples/ch10/control_abi.c) 实现实际调用，用 [dispatch.c](../../examples/ch10/dispatch.c) 分派任务。 |

TableGen 的输入、输出命名和各个开关见 [check_dialects.py](../../examples/ch10/check_dialects.py)。采用项目 CMake 时沿用 [第 5.1 节](../ch05-structured-tts/01-tts-subset.md) 的 `mlir_tablegen` 和生成目标依赖模式。把两个 dialect 注册进控制侧 pass 的 registry。若要直接用 `triton-opt` 测试，也要将注册和库链接加到该工具。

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

[control-plan.mlir](../../examples/ch10/control-plan.mlir) 是可解析的完整示例。启动有四个 i32 参数和一个已完成的搬运依赖：

```mlir
%done = "coral_rt.launch"(%out, %private, %n, %delta, %ready) {
  kernel = @grid_ids, grid = array<i32: 5, 13, 1>, core_mask = 1 : i32,
  operandSegmentSizes = array<i32: 4, 1>
} : (i32, i32, i32, i32, !coral_rt.event) -> !coral_rt.event
"coral_rt.wait"(%done) : (!coral_rt.event) -> ()
```

这份计划有 65 个逻辑 program。[grid_ids.c](../../examples/ch10/grid_ids.c) 是标准 Triton 用例的 C 参照，读取首个绑定 `%out`，另外三个字作为本次控制 ABI 的占位。mask 为 1 表示仅 core0，改成 3 可分派到 core0 和 core1。verifier 检查维度、积是否溢出、掩码和依赖数量。`lowerSerialControlPlan(function, kernelIds)` 从第一参数取控制上下文句柄。加载器给预装 ELF 分配数值 ID，并通过 `kernelIds` 传给转换。调用控制程序前初始化 `CoralControl` 及队列。串行版的每个 C 调用会等写入对消费者可见才返回，编译器在这条路径移除局部 `wait/join`。需要退出串行或支持事件逃逸时再引入异步的控制任务表示。

## 3. 测试与验证

先从教程仓库根目录编译方言与 lowering：

```bash
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"
python3 -B docs/codex/triton-coral/examples/ch10/check_dialects.py \
  --sdk "$sdk" --out "$(mktemp -d /tmp/coral-dialects-XXXXXX)"
```

预期 `PASS control dialects and serial conversion`。注册工具以后在同一命令附加 `--verify-opt /实际构建目录/bin/triton-opt`，执行 [control-plan.mlir](../../examples/ch10/control-plan.mlir) 的合法计划和三个诊断测试。控制侧 pass 调用 `lowerSerialControlPlan` 后，打印的 IR 应出现 `call @coral_plan_copy`、`call @coral_plan_launch`，且无局部 event。

然后准备标准 Triton 用例的执行请求。接通设备后用它对照 1/2/4 核的数值和逻辑坐标。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S6 \
  --case S6.grid.5x13.mask3 --emit-only --output "$CORAL_TEST_OUT/s6-launch-plan"
```

用 `S6.grid.3d.jit` 核对 75 个坐标不重不漏。用 `S6.dot.shared.mask15.jit` 复用 [单核矩阵](../ch07-matrix-zvt/04-single-core-matrix.md) 并检查物理核分派。队列回收与失效用例见 [10.3](03-bounded-queue-isolation.md)。

[9.3 的存储计划](../ch09-single-core-memory/03-dma-ordering-visibility.md) 与控制计划共用事件。若后续选用两个自定义方言，可以把搬运操作也放进 `coral_rt`，用同一套队列 lowering。静态区域标记仍可由 memref 的内存空间属性承载。
