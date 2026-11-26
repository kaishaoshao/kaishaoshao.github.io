// Apply after one-shot bufferization and before convert-linalg-to-loops.
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/ArrayRef.h"

namespace {
struct DeviceMatmul : mlir::OpRewritePattern<mlir::linalg::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::MatmulOp op, mlir::PatternRewriter &rewriter) const override {
    auto inputs = op.getInputs();
    auto outputs = op.getOutputs();
    if (!op.hasPureBufferSemantics() || inputs.size() != 2 || outputs.size() != 1 ||
        !mlir::linalg::MatmulOp::isDefaultIndexingMaps(op.getIndexingMaps()) ||
        op.getCast() != mlir::linalg::TypeFn::cast_signed)
      return mlir::failure();

    auto contiguous = [](mlir::Value value, llvm::ArrayRef<int64_t> shape,
                         mlir::Type element) {
      auto type = mlir::dyn_cast<mlir::MemRefType>(value.getType());
      return type && type.getShape() == shape && type.getLayout().isIdentity() &&
             !type.getMemorySpace() && type.getElementType() == element;
    };
    mlir::Value a = inputs[0], b = inputs[1], c = outputs[0];
    auto i8 = rewriter.getIntegerType(8);
    auto i32 = rewriter.getI32Type();
    auto f16 = rewriter.getF16Type();
    auto f32 = rewriter.getF32Type();
    bool useZvt = contiguous(a, {16, 32}, i8) && contiguous(b, {32, 16}, i8) &&
                  contiguous(c, {16, 16}, i32);
    bool useHalfLeaf = contiguous(a, {16, 16}, f16) && contiguous(b, {16, 16}, f16) &&
                       contiguous(c, {16, 16}, f32);
    if (!useZvt && !useHalfLeaf)
      return mlir::failure();

    // Keep the regular lowering for subviews, arguments and unknown aliases.
    // Three distinct direct allocations establish disjoint storage here.
    auto allocated = [](mlir::Value value) {
      return mlir::isa_and_nonnull<mlir::memref::AllocOp, mlir::memref::AllocaOp>(
          value.getDefiningOp());
    };
    if (a == b || a == c || b == c || !allocated(a) || !allocated(b) || !allocated(c))
      return rewriter.notifyMatchFailure(op, "device call requires disjoint explicit tiles");

    llvm::StringRef name = useZvt ? "coral_zvt_accumulate_i8" : "coral_accumulate_f16";
    auto module = op->getParentOfType<mlir::ModuleOp>();
    auto loc = op.getLoc();
    auto type = rewriter.getFunctionType({a.getType(), b.getType(), c.getType()}, {});
    auto existing = module.lookupSymbol(name);
    if (existing) {
      auto declaration = mlir::dyn_cast<mlir::func::FuncOp>(existing);
      if (!declaration || !declaration.isExternal() ||
          declaration.getFunctionType() != type ||
          !declaration->hasAttr("llvm.emit_c_interface"))
        return rewriter.notifyMatchFailure(op, "device symbol conflicts with existing declaration");
    } else {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      auto declaration = mlir::func::FuncOp::create(rewriter, loc, name, type);
      declaration.setPrivate();
      declaration->setAttr("llvm.emit_c_interface", rewriter.getUnitAttr());
    }
    mlir::func::CallOp::create(rewriter, loc, name, mlir::TypeRange{},
                               mlir::ValueRange{a, b, c});
    rewriter.eraseOp(op);
    return mlir::success();
  }
};
} // namespace

void addCoralDeviceMatmulPattern(mlir::RewritePatternSet &patterns) {
  patterns.add<DeviceMatmul>(patterns.getContext());
}
