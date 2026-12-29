# 7.1 节：`tl.dot` 契约与 `DotToLinalg` 转换 `[已验证]`

> **本节目标**：回答两个前端问题——① 怎么让标准 Triton 认识 CoralNPU 的 INT8 `tl.dot` 下界（`16×16×32`）并拒绝非法形状/dtype？② 怎么把 Triton 生成的 `tt.dot` 干净转换成结构化方言 `linalg.matmul`，方便 [7.2 节](02-coral-dialect.md) 接手？

---

## 一、区分“逻辑 Tile”与“硬件微内核步长”

初学者容易把两个数字搞混：
- **逻辑 Tile（`MIN_DOT = (16, 16, 32)`）**：Triton 前端和 `tt.dot` 看到的契约——每次 `tl.dot` 至少是 `16×16×32` 的有符号 INT8 输入累加到 INT32；
- **硬件微内核步长（`HW_STEP = (16, 16, 4)`）**：Zvt 微内核每轮消耗 `TK = 4`，所以一个 `K = 32` 的逻辑 Tile 会在 [7.3 节 `coral_zvt_host.c`](03-zvt-lowering.md) 里循环 `32 / 4 = 8` 次累加进同一个 `mt0`。

---

## 二、接入 `CoralOptions` 与 `coral_min_dot_size` 回调

在 `third_party/coral/backend/compiler.py` 的 `CoralOptions` 中补齐 Triton `tl.dot` 前端会读取的 6 个能力字段（锁定 IEEE 精度，禁用隐式低精度/FP8）：

```python
  # [7.1 新增] Triton tl.dot 前端契约字段
  backend_name: str = "coral"
  default_dot_input_precision: str = "ieee"
  allowed_dot_input_precisions: tuple[str, ...] = ("ieee",)
  max_num_imprecise_acc_default: int = 0
  supported_fp8_dtypes: tuple[str, ...] = ()
  deprecated_fp8_dot_operand_dtypes: tuple[str, ...] = ()
```

并在 `CoralBackend.get_codegen_implementation()` 中登记回调：

```python
  def get_codegen_implementation(self, options):
    return {"min_dot_size": coral_min_dot_size}
```

### 完整源码 1：`dot_contract.py`

```python
"""INT8 dot legality for the fixed Coral Zvt target, exposed to codegen."""
import triton.language as tl

MIN_DOT = (16, 16, 32)
HW_STEP = (16, 16, 4)


def min_dot_size(lhs, rhs):
    if lhs.scalar != tl.int8 or rhs.scalar != tl.int8:
        raise ValueError("NC_UNSUPPORTED_DTYPE")
    return MIN_DOT


def verify_tile(m, n, k):
    if (m, n, k) != MIN_DOT:
        raise ValueError("NC_UNSUPPORTED_SHAPE")
```

---

## 三、把 `tt.dot` 转换成 `linalg.matmul`

为什么不直接把 `tt.dot` 降成 `coral.tile_mma`？因为中间多一层标准 **`linalg.matmul`**：
- 既能复用 MLIR 上游现成的 bufferization、tiling 和 fusion 工具；
- 又能让 [7.2 节](02-coral-dialect.md) 的 `LinalgToCoralTilePass` 统一从 `linalg.matmul`（无论来自 `tt.dot` 还是手写测试 IR）提升出 `coral.tile_mma`。

在结构化转换 pass 中注册：

```cpp
void addCoralDotPatterns(mlir::TypeConverter &, mlir::RewritePatternSet &);

target.addLegalDialect<mlir::linalg::LinalgDialect>();
target.addIllegalOp<mlir::triton::DotOp>();
addCoralDotPatterns(converter, patterns);
```

### 完整源码 2：`DotToLinalg.cpp`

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
    if (b.getDimSize(0) != k || c.getDimSize(0) != m || c.getDimSize(1) != n ||
        op.getInputPrecision() != tt::InputPrecision::IEEE ||
        op.getMaxNumImpreciseAcc() != 0)
      return rewriter.notifyMatchFailure(op, "incompatible dot shapes or precision");
    auto lhs = a.getElementType();
    auto rhs = b.getElementType();
    auto result = c.getElementType();
    bool isI8 = lhs.isSignlessInteger(8) && rhs.isSignlessInteger(8) &&
                result.isSignlessInteger(32) && m == 16 && n == 16 && k == 32;
    bool isF32 = lhs.isF32() && rhs.isF32() && result.isF32() &&
                 m == 16 && n == 16 && k == 16;
    bool isF16 = lhs.isF16() && rhs.isF16() && result.isF32() &&
                 m == 16 && n == 16 && k == 16;
    bool isBF16 = lhs.isBF16() && rhs.isBF16() && result.isF32() &&
                  m == 16 && n == 16 && k == 16;
    if (!isI8 && !isF32 && !isF16 && !isBF16)
      return rewriter.notifyMatchFailure(op, "unsupported Coral dot element types or tile");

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

## 四、本节验证

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
python3 -B "$DOCS/examples/ch07/dot_contract.py"
```

确认 `(16, 16, 32)` 有符号 INT8 通过契约检查，而非法形状或非 INT8 类型抛出 `NC_UNSUPPORTED_SHAPE` / `NC_UNSUPPORTED_DTYPE`。

## 导航

- 上一节：[7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）](00-zvt-basics.md)
- 下一节：[7.2 节：`coral.tile_mma` 目标计算方言与别名安全检查](02-coral-dialect.md)
- 返回：[全书总目录](../../README.md)
