#include "Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "mlir/IR/PatternMatch.h"

static mlir::LogicalResult resolveStructuredState(
    mlir::tts::GetStructuredStateOp op, mlir::Value structured,
    mlir::ValueRange offsets, mlir::ValueRange strides,
    mlir::PatternRewriter &rewriter) {
  if (structured.getType() != op.getStructured().getType() ||
      !llvm::equal(offsets.getTypes(), op.getOffsets().getTypes()) ||
      !llvm::equal(strides.getTypes(), op.getStrides().getTypes()))
    return rewriter.notifyMatchFailure(op, "inconsistent structured pointer state");

  // 结果顺序与 TableGen 一致。替换后 scf.for 直接引用真实 offset/stride。
  llvm::SmallVector<mlir::Value> replacements{structured};
  llvm::append_range(replacements, offsets);
  llvm::append_range(replacements, strides);
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}
