# 5.3 节：让循环状态与运行时分支保持源语义

## 1. 这节课做什么

`S4-03` 在已有转换组件中，重建 `loop_sum` 的 `scf.for` 和 `scalar_while` 的 `scf.while`。前者携带元素偏移和累加值，后者携带循环索引和动态分支计算的值。改写函数体时，以原 op 的 region 与 SSA 值为基准更新 `iter_args`、`yield` 和外部使用者。

## 2. 写出循环和分支的参考 IR

完整文件是 [dynamic-control.mlir](../../examples/ch05/dynamic-control.mlir)。[5.5 的验收](05-bufferization-llvm.md#5-运行完整参考测试与-live-rtl-验收) 会自动读取它。若单独执行下文命令，先将文件复制到 `"$CORAL_TEST_OUT/dynamic-control.mlir"`。`loop_sum` 的内层循环展示单个有效列并逐行搬动元素偏移，外层跳过屏蔽列。此版本要求输入/输出独立，或由别名分析证明按列写回安全。

```mlir
func.func @loop_sum(%x: memref<?xi32>, %y: memref<?xi32>,
                    %n: index, %rounds: index, %stride: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %init = arith.constant 0 : i32
  %active = arith.minsi %n, %eight : index
  scf.for %col = %zero to %active step %one {
    // 第 r 轮的 offset 为 col+r*stride。第 0 轮从 col 开始。
    %last, %total = scf.for %r = %zero to %rounds step %one
        iter_args(%offset = %col, %sum = %init) -> (index, i32) {
      %value = memref.load %x[%offset] : memref<?xi32>
      %next_sum = arith.addi %sum, %value : i32
      %next_offset = arith.addi %offset, %stride : index
      scf.yield %next_offset, %next_sum : index, i32
    }
    memref.store %total, %y[%col] : memref<?xi32>
  }
  return
}

func.func @scalar_while(%initial: i32, %rounds: i32, %flag: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %flag_set = arith.cmpi ne, %flag, %zero : i32
  %final_i, %final_value = scf.while (%i = %zero, %value = %initial)
      : (i32, i32) -> (i32, i32) {
    %more = arith.cmpi slt, %i, %rounds : i32
    scf.condition(%more) %i, %value : i32, i32
  } do {
  ^bb0(%i: i32, %value: i32):
    // if 的两个分支都交回一个新值，供 while 回边使用。
    %next_value = scf.if %flag_set -> i32 {
      %increased = arith.addi %value, %two : i32
      scf.yield %increased : i32
    } else {
      %decreased = arith.subi %value, %one : i32
      scf.yield %decreased : i32
    }
    %next_i = arith.addi %i, %one : i32
    scf.yield %next_i, %next_value : i32, i32
  }
  return %final_value : i32
}
```

`scalar_while` 示例只展开计算，正式转换还要保留源函数的初始 load 和最终 store。`rounds=0` 时，`loop_sum` 仍向有效列写入初始累加值 0，`scalar_while` 写回原输入。整个循环的状态应在重写后保留，即使某个结果随后被 DCE 消除。

## 3. 在转换组件构造循环体

将下面的函数放在 5.2 的 builder 旁边。先在外层生成有效列循环，再把当前 `col`、`R` 和 `STRIDE` 传入。三个值都转换成 `index`，累加值保留 i32。使用 `loop.getResult(1)` 生成输出 store。`R=0` 时该结果来自初始值，循环体的 load 不执行。 [完整 C++ 文件](../../examples/ch05/StructuredBuilders.cpp)

```cpp
Value emitColumnSum(OpBuilder &builder, Location loc, Value input,
                    Value col, Value rounds, Value rowStride) {
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  Value initial = arith::ConstantIntOp::create(builder, loc, 0, 32);
  // Carry both the element offset and the value; zero rounds return initial.
  auto loop = scf::ForOp::create(
      builder, loc, zero, rounds, one, ValueRange{col, initial},
      [&](OpBuilder &body, Location at, Value, ValueRange state) {
        Value data = memref::LoadOp::create(body, at, input, ValueRange{state[0]});
        Value offset = arith::AddIOp::create(body, at, state[0], rowStride);
        Value sum = arith::AddIOp::create(body, at, state[1], data);
        scf::YieldOp::create(body, at, ValueRange{offset, sum});
      });
  return loop.getResult(1);
}
```

`scalar_while` 的源 TTIR 已经含有 `scf.while`、`scf.condition` 和 `scf.if`。其状态都是标量 i32，首版保留原 region，只转换入口、load 和 store。核对 before/after region 参数顺序一致，并用标准 SCF-to-CF 降低。与 `loop_sum` 的张量指针状态相比，此例无需把迭代参数改成 MemRef。

## 4. 对照源码和结构化 IR

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/dynamic-control.mlir" \
  --convert-scf-to-cf -o "$CORAL_TEST_OUT/dynamic-control.cf.mlir"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 \
  --case S4.loop.r0 --case S4.loop.r1 --case S4.loop.r3 --case S4.while.1 \
  --output "$CORAL_TEST_OUT/s4-control"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=LOOP \
  --input-file="$CORAL_TEST_OUT/s4-control/S4.loop.r3.0.ttir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=WHILE \
  --input-file="$CORAL_TEST_OUT/s4-control/S4.while.1.0.ttir"
```

完成本节转换并复制 `dynamic-control.mlir` 后，预期：`mlir-opt`、`dump_ttir.py` 与两次 `FileCheck` 均退出码 0；`FileCheck` 成功时不输出内容。

检查回边参数的数量、顺序和类型。`R=1` 保持运行时值，避免整数 1 被 JIT 隐式特化。真实 AOT/JIT 用例逐项对照 R 为 0、1、3 以及 FLAG 为 0、1 的结果。 [用例和参考](../../examples/stage_cases/s4_structured.py)

## 完整的循环状态检查代码

这段组件检查循环状态与分支结果。使用前先生成实际 SCF 循环，循环迭代值来自 TTIR SSA。5.6 的动态循环样例可用于核对零次和多次迭代。完整视图及循环构造器见 [5.2](02-stride-layout.md)。

### `ResolveStructuredState.cpp`

> **目标路径**：`third_party/coral/lib/Conversion/TritonToStructured/ResolveStructuredState.cpp`（同步自 [examples/ch05/ResolveStructuredState.cpp](../../examples/ch05/ResolveStructuredState.cpp)，在 `lib/Conversion/TritonToStructured/CMakeLists.txt` 中编入 `TritonCoralTritonToStructured`）。

```cpp
#include "Dialect/TritonStructured/TritonStructured.h"
#include "mlir/IR/PatternMatch.h"

static mlir::LogicalResult resolveStructuredState(
    mlir::tts::GetStructuredStateOp op, mlir::Value structured,
    mlir::ValueRange offsets, mlir::ValueRange strides,
    mlir::PatternRewriter &rewriter) {
  if (structured.getType() != op.getStructured().getType() ||
      !llvm::equal(offsets.getTypes(), op.getOffsets().getTypes()) ||
      !llvm::equal(strides.getTypes(), op.getStrides().getTypes()))
    return rewriter.notifyMatchFailure(op, "inconsistent structured pointer state");

  // 结果顺序与 TableGen 一致。替换后 scf.for 直接引用真实 offset/stride。
  llvm::SmallVector<mlir::Value> replacements{structured};
  llvm::append_range(replacements, offsets);
  llvm::append_range(replacements, strides);
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}
```

<details>
<summary>归档：早期 Python 模板原型（<code>loop_lowering.py</code> + <code>dynamic-control.mlir</code>，非正式主线）</summary>

在正式 C++ `ResolveStructuredState.cpp` / `TritonToStructuredPass.cpp` 落地前，教程曾用 [loop_lowering.py](../../examples/ch05/loop_lowering.py) 匹配单个循环用例并填充 [dynamic-control.mlir](../../examples/ch05/dynamic-control.mlir)。**它不参与 `triton-coral` 正式编译**，详见 [examples/ch05/README.md](../../examples/ch05/README.md)。

</details>

### 关联验证脚本

- 宿主结构化参考验证：[examples/ch05/run.py](../../examples/ch05/run.py)
- 原生 C++/MLIR 校验：[examples/ch05/check_native.py](../../examples/ch05/check_native.py)

---

## 导航

- 上一节：[5.2 节：分析二维指针的基址、偏移、步长和有效范围](02-stride-layout.md)
- 下一节：[5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
