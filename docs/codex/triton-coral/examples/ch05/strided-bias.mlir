func.func @strided_bias(%x: memref<?x?xi32, strided<[?, 1], offset: ?>>,
                        %bias: memref<?xi32>,
                        %y: memref<?x?xi32, strided<[?, 1], offset: ?>>,
                        %m: index, %n: index, %pid: index) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %row = arith.muli %pid, %c4 : index
  %rest = arith.subi %m, %row : index
  %rows = arith.minsi %rest, %c4 : index
  %cols = arith.minsi %n, %c8 : index
  %has_rows = arith.cmpi sgt, %rows, %c0 : index
  %has_cols = arith.cmpi sgt, %cols, %c0 : index
  %nonempty = arith.andi %has_rows, %has_cols : i1
  scf.if %nonempty {
    // 行偏移和列尺寸使用元素单位。subview 继承各自的动态行 stride。
    %xt = memref.subview %x[%row, 0] [%rows, %cols] [1, 1]
      : memref<?x?xi32, strided<[?, 1], offset: ?>>
      to memref<?x?xi32, strided<[?, 1], offset: ?>>
    %bt = memref.subview %bias[0] [%cols] [1]
      : memref<?xi32> to memref<?xi32, strided<[1]>>
    %yt = memref.subview %y[%row, 0] [%rows, %cols] [1, 1]
      : memref<?x?xi32, strided<[?, 1], offset: ?>>
      to memref<?x?xi32, strided<[?, 1], offset: ?>>
    linalg.generic {
      indexing_maps = [affine_map<(r, c) -> (r, c)>,
                       affine_map<(r, c) -> (c)>,
                       affine_map<(r, c) -> (r, c)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%xt, %bt : memref<?x?xi32, strided<[?, 1], offset: ?>>,
                    memref<?xi32, strided<[1]>>)
      outs(%yt : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
    ^bb0(%xval: i32, %bval: i32, %old: i32):
      %sum = arith.addi %xval, %bval : i32
      linalg.yield %sum : i32
    }
  }
  return
}
