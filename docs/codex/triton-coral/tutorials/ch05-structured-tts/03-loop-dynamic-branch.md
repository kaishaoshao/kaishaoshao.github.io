# 5.3 节：让循环状态与运行时分支保持源语义

## 1. 这节课做什么

`S4-03` 在已有转换组件中，重建 `loop_sum` 的 `scf.for` 和 `scalar_while` 的 `scf.while`。前者携带元素偏移和累加值，后者携带循环索引和动态分支计算的值。改写函数体时，以原 op 的 region 与 SSA 值为基准更新 `iter_args`、`yield` 和外部使用者。

## 2. 写出循环和分支的参考 IR

完整文件是 [dynamic-control.mlir](../../examples/ch05/dynamic-control.mlir)。[5.6 的脚本](06-converge-structured.md#4-运行完整参考测试) 会自动读取它。若单独执行下文命令，先将文件复制到 `"$CORAL_TEST_OUT/dynamic-control.mlir"`。`loop_sum` 的内层循环展示单个有效列并逐行搬动元素偏移，外层跳过屏蔽列。此版本要求输入/输出独立，或由别名分析证明按列写回安全。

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

## 3. 对照源码和结构化 IR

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

检查回边参数的数量、顺序和类型。`R=1` 保持运行时值，避免整数 1 被 JIT 隐式特化。真实 AOT/JIT 用例逐项对照 R 为 0、1、3 以及 FLAG 为 0、1 的结果。 [用例和参考](../../examples/stage_cases/s4_structured.py)
