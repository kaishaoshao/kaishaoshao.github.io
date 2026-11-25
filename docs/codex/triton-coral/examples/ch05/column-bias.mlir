func.func @column_bias(%x: tensor<2x3xi32>, %bias: tensor<3xi32>,
                       %out: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %result = linalg.generic {
    indexing_maps = [
      affine_map<(i, j) -> (i, j)>,
      affine_map<(i, j) -> (j)>,  // 两行共享同一列的 bias。
      affine_map<(i, j) -> (i, j)>
    ],
    iterator_types = ["parallel", "parallel"]
  } ins(%x, %bias : tensor<2x3xi32>, tensor<3xi32>)
    outs(%out : tensor<2x3xi32>) {
  ^bb0(%value: i32, %offset: i32, %old: i32):
    // 每个逻辑坐标重新计算。%old 不参与这一算子的结果。
    %sum = arith.addi %value, %offset : i32
    linalg.yield %sum : i32
  } -> tensor<2x3xi32>
  return %result : tensor<2x3xi32>
}
