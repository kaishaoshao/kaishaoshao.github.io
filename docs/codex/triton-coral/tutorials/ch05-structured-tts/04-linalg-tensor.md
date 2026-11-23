# 5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作

## 1. 这节课做什么
- **功能目标**：把二维计算和转置表示为 Tensor/Linalg 操作。
- **支持语法**：`tl.trans, tl.reshape 转置与张量重排`
- **涉及方言**：linalg.generic / tensor 方言
- **阶段标记**：`S4-04`（所属章节：第 5 章：二维结构化访存与循环（TTS / Linalg））
- **实现注意**：转置用例将 2×4 输入重排为 4×2。形状、步长和计算必须沿流水线传递。

## 2. 用索引映射表达列广播

先把下面的示例保存为 `"$CORAL_TEST_OUT/column-bias.mlir"`。取二维输入 `x[i,j]`，加上一维偏置 `bias[j]`。`ins` 和 `outs` 的三张映射分别定义输入、偏置与输出的逻辑下标。计算 Region 每次接收元素级值。

```mlir
func.func @column_bias(%x: tensor<2x3xi32>, %bias: tensor<3xi32>,
                       %out: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %result = linalg.generic {
    indexing_maps = [
      affine_map<(i, j) -> (i, j)>,
      affine_map<(i, j) -> (j)>,
      affine_map<(i, j) -> (i, j)>
    ],
    iterator_types = ["parallel", "parallel"]
  } ins(%x, %bias : tensor<2x3xi32>, tensor<3xi32>)
    outs(%out : tensor<2x3xi32>) {
  ^bb0(%value: i32, %offset: i32, %old: i32):
    %sum = arith.addi %value, %offset : i32
    linalg.yield %sum : i32
  } -> tensor<2x3xi32>
  return %result : tensor<2x3xi32>
}
```

## 3. 区分计算映射与存储布局

`(i,j) -> (j)` 让不同的行重复读取同一个列 bias。`strided_bias` 中 `SX` 和 `SY` 则用于形成底层地址，分别对应输入与输出的行步长。把这两层分开保存，后续才能在保留 padding 和 mask 的同时改 tile 或融合计算。转置更改逻辑坐标顺序，同样需要独立检查载入与写回的物理地址。 [Linalg 索引映射](https://mlir.llvm.org/docs/Dialects/Linalg/)

## 4. 验证 IR 与原始 Triton 源码

按 [第一次运行](../../plan.md#第一次运行) 设置环境。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/column-bias.mlir" -o /dev/null
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 \
  --case S4.stride-broadcast --case S4.transpose --output "$CORAL_TEST_OUT/s4-linalg"
```

第一条命令验证手写 Linalg 示例。第二条从真实 Triton 源码生成 TTIR，用它定位地址、广播和转置。等实际转换接入后，再用 lit 检查生成的 Linalg 和布局信息，并在设备端比较有效区和 padding。 [用例输入与参考结果](../../examples/stage_cases/s4_structured.py)
