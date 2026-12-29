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
