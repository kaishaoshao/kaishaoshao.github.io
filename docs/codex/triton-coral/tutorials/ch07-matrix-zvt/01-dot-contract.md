# 7.1 节：提供 Coral 真实 dot 形状和类型契约

## 1. 这节课做什么

`S8-01` 在现有 `backend/compiler.py` 暴露 INT8 dot 的目标下界，让标准 Triton 生成真实 `tt.dot`。区分 `tl.dot` 的逻辑 tile 和芯片实际计算子块。

## 2. 接入前端与后端 verifier

先在 `third_party/coral/backend/compiler.py` 的 `CoralOptions`（保留第 2–5 章已有字段）中一次性补齐 Triton `tl.dot` 前端会读取的目标能力字段（[8.4 节](../ch08-single-core-coverage/04-fp16-dot-and-attention.md) 扩展 FP16 时直接沿用，无需再改 `CoralOptions`）：

```python
  # [7.1 新增] Triton tl.dot 前端契约字段（锁定 IEEE 精度，禁用隐式低精度/FP8）
  backend_name: str = "coral"
  default_dot_input_precision: str = "ieee"
  allowed_dot_input_precisions: tuple[str, ...] = ("ieee",)
  max_num_imprecise_acc_default: int = 0
  supported_fp8_dtypes: tuple[str, ...] = ()
  deprecated_fp8_dot_operand_dtypes: tuple[str, ...] = ()
```

再把下面与 [dot_contract.py](../../examples/ch07/dot_contract.py) 对应的回调放到 `backend/compiler.py` 的模块级作用域（统一命名为 `coral_min_dot_size`；8.4 节只需在此函数里追加 `tl.float16` 分支）：

```python
import triton.language as tl

MIN_DOT = (16, 16, 32)
HW_STEP = (16, 16, 4)


def coral_min_dot_size(lhs, rhs):
    if lhs.scalar == tl.int8 and rhs.scalar == tl.int8:
        return MIN_DOT
    raise ValueError("NC_UNSUPPORTED_DTYPE")


def verify_tile(m, n, k):
    if (m, n, k) != MIN_DOT:
        raise ValueError("NC_UNSUPPORTED_SHAPE")
```

在 `CoralBackend.get_codegen_implementation()` 中登记回调：

```python
  def get_codegen_implementation(self, options):
    return {"min_dot_size": coral_min_dot_size}
```

当前首批逻辑 tile 固定为 `16×16×32`。在 matrix conversion 再调用等价的 `verify_tile()`，检查实际形状、操作数 signed INT8、累加器 INT32。硬件 Zvt 每个叶函数处理 `16×16×4`，因此逻辑 K=32 会发生多个 K 子块的累加。运行时 M/N/K 的最后一块允许不整除。

### 在结构化转换中处理真实的 `tt.dot`

把 [DotToLinalg.cpp](../../examples/ch07/DotToLinalg.cpp) 放到现有 `third_party/coral/lib/TritonCoralToLLVM/`，加到同目录的库目标，并链接 `MLIRLinalgDialect`。在第 5 章的结构化 pass 增加下面的声明和注册，保留原有的指针、mask、循环及函数规则。Linalg 方言需加入 `getDependentDialects()`。

```cpp
// 文件作用域。声明对应 DotToLinalg.cpp 中的定义。
void addCoralDotPatterns(mlir::TypeConverter &, mlir::RewritePatternSet &);

// 在既有 conversion target 和 rules 创建后，applyPartialConversion 之前。
target.addLegalDialect<mlir::linalg::LinalgDialect>();
target.addIllegalOp<mlir::triton::DotOp>();
addCoralDotPatterns(converter, patterns);
```

`DotToLinalg` 读取 `tt.dot` 的 A、B、C 三个 SSA operand。第一批接受 `16×16×32` 的有符号 INT8 累加到 I32。返回的 tensor 以输入的 C 为 destination，循环第二次执行时继续加到旧值。编译器只在明确匹配的输入类型和形状上启用这条路径。8.4 复用这里的转换接 FP16。

## 3. 验证

先跑 [7.4](04-single-core-matrix.md#3-运行参考代码与设备验收) 的独立参考，观察真实 TTIR 和 `BK=16` 负例。移入正式后端以后，改用正式 options 生成 TTIR：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S8 \
  --case S8.dot.16x16x32.mask1 --backend-options --output "$CORAL_TEST_OUT/s8-dot-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=DOT \
  --input-file="$CORAL_TEST_OUT/s8-dot-ir/S8.dot.16x16x32.mask1.0.ttir"
```

完成本节 `CoralOptions` 字段后，预期：`dump_ttir.py` 打印 `FRONTEND ONLY ...`；`FileCheck --check-prefix=DOT` 退出码 0（成功时无输出）。若尚未补字段，会报 `'CoralOptions' object has no attribute 'allowed_dot_input_precisions'`，先按本节补齐。

参考脚本含 `--tutorial-dot-contract`，只用于已确定的 dot 下界预览。正式编译应由本节 callback 生效。

## 完整的 TTIR dot 转换

把该文件加入 `third_party/coral/lib/TritonCoralToLLVM/` 的结构化转换目标。使用上文的 pattern 注册接口，接收本课支持的 shape 和类型。生成的 Linalg matmul 会在 7.2 的选择与下降步骤保留矩阵语义。

### `DotToLinalg.cpp`

```cpp
// Add this pattern to the structured conversion before bufferization.
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace tt = mlir::triton;

namespace {
struct DotToLinalg : mlir::OpConversionPattern<tt::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      tt::DotOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter &rewriter) const override {
    auto getTile = [](mlir::Value value) -> mlir::RankedTensorType {
      auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
      if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
          type.getEncoding())
        return {};
      return type;
    };
    auto a = getTile(adaptor.getA());
    auto b = getTile(adaptor.getB());
    auto c = getTile(adaptor.getC());
    if (!a || !b || !c)
      return rewriter.notifyMatchFailure(op, "expected rank-2 tiles without encoding");
    auto m = a.getDimSize(0);
    auto k = a.getDimSize(1);
    auto n = b.getDimSize(1);
    if (m < 16 || n < 16 || k < 16 || b.getDimSize(0) != k ||
        c.getDimSize(0) != m || c.getDimSize(1) != n ||
        op.getInputPrecision() != tt::InputPrecision::IEEE ||
        op.getMaxNumImpreciseAcc() != 0)
      return rewriter.notifyMatchFailure(op, "incompatible dot shapes or precision");
    auto lhs = a.getElementType();
    auto rhs = b.getElementType();
    auto result = c.getElementType();
    bool integer = lhs.isSignlessInteger(8) && rhs.isSignlessInteger(8) &&
                   result.isSignlessInteger(32) && m == 16 && n == 16 && k == 32;
    bool half = lhs.isF16() && rhs.isF16() && result.isF32() &&
                m == 16 && n == 16 && k == 16;
    if (!integer && !half)
      return rewriter.notifyMatchFailure(op, "unsupported Coral dot element types or tile");

    // The destination is C from tt.dot, including a carried K-loop accumulator.
    // The default linalg.matmul region uses signed extension for integer inputs.
    rewriter.replaceOpWithNewOp<mlir::linalg::MatmulOp>(
        op, mlir::TypeRange{c}, mlir::ValueRange{adaptor.getA(), adaptor.getB()},
        mlir::ValueRange{adaptor.getC()});
    return mlir::success();
  }
};
} // namespace

void addCoralDotPatterns(mlir::TypeConverter &converter,
                         mlir::RewritePatternSet &patterns) {
  patterns.add<DotToLinalg>(converter, patterns.getContext());
}
```

---

## 导航

- 上一节：[6.6 节：接入 `libtriton.so`、`7/7` Live RTL 实测与验收](../ch06-vector-rvv/06-rvv-acceptance.md)
- 下一节：[7.2 节：实现 `coral` 目标计算方言与可验证的 `coral.tile_mma`](02-tile-representation.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
