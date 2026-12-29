# 5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作

## 1. 这节课做什么
- **功能目标**：把二维计算和转置表示为 Tensor/Linalg 操作。
- **支持语法**：`tl.trans, tl.reshape 转置与张量重排`
- **涉及方言**：linalg.generic / tensor 方言
- **所属章节**：第 5 章（CLI 门禁参数：`--stage S4`）
- **实现注意**：转置用例将 2×4 输入重排为 4×2。形状、步长和计算必须沿流水线传递。

## 2. 用索引映射表达列广播

先把下面的示例保存为 `"$CORAL_TEST_OUT/column-bias.mlir"`。取二维输入 `x[i,j]`，加上一维偏置 `bias[j]`。`ins` 和 `outs` 的三张映射分别定义输入、偏置与输出的逻辑下标。计算 Region 每次接收元素级值。

```mlir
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
```

## 3. 区分计算映射与存储布局

`(i,j) -> (j)` 让不同的行重复读取同一个列 bias。`strided_bias` 中 `SX` 和 `SY` 则用于形成底层地址，分别对应输入与输出的行步长。把这两层分开保存，后续才能在保留 padding 和 mask 的同时改 tile 或融合计算。转置更改逻辑坐标顺序，同样需要独立检查载入与写回的物理地址。 [Linalg 索引映射](https://mlir.llvm.org/docs/Dialects/Linalg/)

### 把转置和 reshape 留给标准操作

在同一个 `column-bias.mlir` 追加下面的函数。输入的 8 项按行排列，通过 `tensor.expand_shape` 解释成 2×4。转置后按新的 4×2 布局展平。正式 pass 可按同样的数据流匹配 `tt.reshape → tt.trans → tt.reshape`，并复用已经合法化的输出 tensor 作为 destination。

```mlir
func.func @transpose_tile(%src: tensor<8xi32>, %out: tensor<4x2xi32>)
    -> tensor<8xi32> {
  %matrix = tensor.expand_shape %src [[0, 1]] output_shape [2, 4]
      : tensor<8xi32> into tensor<2x4xi32>
  // permutation 表示输出轴 0 来自输入轴 1，输出轴 1 来自输入轴 0。
  %transposed = linalg.transpose ins(%matrix : tensor<2x4xi32>)
      outs(%out : tensor<4x2xi32>) permutation = [1, 0]
  %flat = tensor.collapse_shape %transposed [[0, 1]]
      : tensor<4x2xi32> into tensor<8xi32>
  return %flat : tensor<8xi32>
}
```

### 在现有转换组件中接入静态二维转置

在 `TritonCoralToLLVM.cpp` 的结构化转换批次增加下列 pattern。包含 `mlir/Dialect/Linalg/IR/Linalg.h`、`mlir/Dialect/Tensor/IR/Tensor.h` 和 `mlir/Transforms/DialectConversion.h`，并用已注册的 `tt = mlir::triton` 别名。shape 变换 pattern 先产生无 encoding 的 tensor，转置使用转换后的 operand。当前示例只覆盖静态、无 encoding 的二维 tensor。

```cpp
struct StaticTransposeLowering : mlir::OpConversionPattern<tt::TransOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      tt::TransOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter &rewriter) const override {
    auto input = mlir::dyn_cast<mlir::RankedTensorType>(adaptor.getSrc().getType());
    auto result = mlir::dyn_cast<mlir::RankedTensorType>(op.getResult().getType());
    if (!input || !result || input.getRank() != 2 || result.getRank() != 2 ||
        !input.hasStaticShape() || !result.hasStaticShape() ||
        input.getEncoding() || result.getEncoding())
      return rewriter.notifyMatchFailure(op, "expected a static 2D tensor");
    llvm::SmallVector<int64_t> order(op.getOrder().begin(), op.getOrder().end());
    for (auto [axis, source] : llvm::enumerate(order))
      if (result.getDimSize(axis) != input.getDimSize(source))
        return rewriter.notifyMatchFailure(op, "transpose dimensions do not agree");
    // Destination 先用 empty 表达。若上游有合法的 destination，可以直接传入。
    auto init = mlir::tensor::EmptyOp::create(
        rewriter, op.getLoc(), result.getShape(), result.getElementType());
    auto transpose = mlir::linalg::TransposeOp::create(
        rewriter, op.getLoc(), adaptor.getSrc(), init.getResult(), order);
    rewriter.replaceOp(op, transpose->getResults());
    return mlir::success();
  }
};
```

加入现有 `RewritePatternSet`，加载 Tensor、Linalg，声明 `tt.trans` 必须消除。上面的 builder 以已经通过 Triton verifier 的 permutation 为前提。若生成了 `tensor.empty`，5.5 要把产生的分配与生命周期计入资源预算。

完整实现见 [column-bias.mlir](../../examples/ch05/column-bias.mlir)、[transpose_lowering.py](../../examples/ch05/transpose_lowering.py) 和 [StaticTransposeLowering.cpp](../../examples/ch05/StaticTransposeLowering.cpp)。参考测试从真实 TTIR 的 SSA 链识别 `tt.reshape → tt.trans → tt.reshape`，根据形状生成 Linalg IR。正式 pass 的 C++ 转置 pattern 可单独做原生编译检查。

## 4. 验证 IR 与原始 Triton 源码

按 [第一次运行](../../README.md#第一次运行) 设置环境。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/column-bias.mlir" -o /dev/null
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 \
  --case S4.stride-broadcast --case S4.transpose --output "$CORAL_TEST_OUT/s4-linalg"
```

第一条命令验证手写 Linalg 示例。第二条从真实 Triton 源码生成 TTIR，用它定位地址、广播和转置。等实际转换接入后，再用 lit 检查生成的 Linalg 和布局信息，并在设备端比较有效区和 padding。 [用例输入与参考结果](../../examples/stage_cases/s4_structured.py)

转置用例的期望顺序为 `[-7,5,-4,8,-1,11,2,14]`。检查 reshape 的 reassociation 与转置 permutation，再用 `TRANSPOSE` 检查源程序没有因改写而混淆维度顺序。

## 完整的静态转置转换代码

将这个编译单元加入结构化转换目标。结构化 pass 验证 TTIR 的 reshape/trans/reshape 链后，再用这个组件生成标准 Tensor/Linalg。列广播的完整 Linalg 输入与可执行命令见 [5.5](05-bufferization-llvm.md)。

### `StaticTransposeLowering.cpp`

> **目标路径**：`third_party/coral/lib/Conversion/StructuredToMemref/StaticTransposeLowering.cpp`（同步自 [examples/ch05/StaticTransposeLowering.cpp](../../examples/ch05/StaticTransposeLowering.cpp)，在 `lib/Conversion/StructuredToMemref/CMakeLists.txt` 中编入 `TritonCoralStructuredToMemref`）。

```cpp
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"

namespace tt = mlir::triton;

struct StaticTransposeLowering : mlir::OpConversionPattern<tt::TransOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      tt::TransOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter &rewriter) const override {
    auto input = mlir::dyn_cast<mlir::RankedTensorType>(adaptor.getSrc().getType());
    auto result = mlir::dyn_cast<mlir::RankedTensorType>(op.getResult().getType());
    if (!input || !result || input.getRank() != 2 || result.getRank() != 2 ||
        !input.hasStaticShape() || !result.hasStaticShape() ||
        input.getEncoding() || result.getEncoding())
      return rewriter.notifyMatchFailure(op, "expected a static 2D tensor");
    llvm::SmallVector<int64_t> order(op.getOrder().begin(), op.getOrder().end());
    for (auto [axis, source] : llvm::enumerate(order))
      if (result.getDimSize(axis) != input.getDimSize(source))
        return rewriter.notifyMatchFailure(op, "transpose dimensions do not agree");
    // Destination 先用 empty 表达。若上游有合法的 destination，可以直接传入。
    auto init = mlir::tensor::EmptyOp::create(
        rewriter, op.getLoc(), result.getShape(), result.getElementType());
    auto transpose = mlir::linalg::TransposeOp::create(
        rewriter, op.getLoc(), adaptor.getSrc(), init.getResult(), order);
    rewriter.replaceOp(op, transpose->getResults());
    return mlir::success();
  }
};
```

<details>
<summary>归档：早期 Python 模板原型（<code>transpose_lowering.py</code> + <code>column-bias.mlir</code>，非正式主线）</summary>

在正式 C++ `StaticTransposeLowering.cpp` 落地前，教程曾用 [transpose_lowering.py](../../examples/ch05/transpose_lowering.py) 匹配单个转置用例并填充 [column-bias.mlir](../../examples/ch05/column-bias.mlir)。**它不参与 `triton-coral` 正式编译**，详见 [examples/ch05/README.md](../../examples/ch05/README.md)。

</details>

## 可选进阶优化：Linalg 逐元素融合与 Transpose 折叠（Pass 1）

在把本节生成的 `linalg.generic` 与 `linalg.transpose` 送入 [5.5 节](05-bufferization-llvm.md) Bufferization 之前，可挂载 [CoralElementwiseFusion.cpp](../../examples/ch08/passes/CoralElementwiseFusion.cpp)（限制单消费者且输入 `< 6`，防止 RV32 寄存器溢出）：
- **逐元素融合**：Softmax 核心链（`sub → exp → mul`，256×f32）`memref.alloc` 从 `3 → 1`（DTCM `3,072 B → 1,024 B`，**−66.7%**），RV32 指令 `87 → 66`（**−24.1%**）；
- **零拷贝 Transpose 折叠**：`linalg.transpose + add`（`32×32×f32`）直接将 `(d0, d1) -> (d1, d0)` 吸收进下游 `indexing_maps`，消除转置中间缓冲（DTCM `8,192 B → 4,096 B`，RV32 指令 `103 → 80`）。

完整前后 IR 对照与一键复现见 [8.5 节：单核编译器进阶优化总览](../ch08-single-core-coverage/05-single-core-optimizations.md)。

---

## 导航

- 上一节：[5.3 节：让循环状态与运行时分支保持源语义](03-loop-dynamic-branch.md)
- 下一节：[5.5 节：完成 Bufferization、资源检查及 LLVM 降低](05-bufferization-llvm.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
