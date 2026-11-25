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
