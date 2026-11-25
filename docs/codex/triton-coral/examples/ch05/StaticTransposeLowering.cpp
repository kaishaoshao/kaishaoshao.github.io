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
