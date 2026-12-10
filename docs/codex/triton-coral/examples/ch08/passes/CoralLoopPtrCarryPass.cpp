// CoralLoopPtrCarryPass.cpp — Inspired by FlagTree/SpacemiT production passes:
//   1. ConvertFillI1ToI8 (from ScfbufferStandardizedPass): rewrites `linalg.fill` on
//      i1 tensors to i8 where needed to avoid bit-packing traps during One-Shot Bufferization.
//   2. StripMmt4dOperandCasts (from TritonToLinalgExperimentalPass): removes redundant
//      `tensor.cast` ops feeding `linalg.mmt4d` so Zvt packed matmul matching stays clean.
//   3. CanonicalizeLoopOffsetStep (from LoopPtrCarryToOffsetPass): verifies `scf.for`
//      carries integer index/offset iter_args instead of raw pointers across loop backedges.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::coral {
namespace {

// Pattern 1: Clean up redundant tensor.cast feeding linalg.mmt4d (FlagTree/SpacemiT pattern).
struct StripMmt4dOperandCasts : OpRewritePattern<linalg::Mmt4DOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::Mmt4DOp op,
                                PatternRewriter &rewriter) const override {
    bool changed = false;
    rewriter.modifyOpInPlace(op, [&]() {
      for (OpOperand &operand : op->getOpOperands()) {
        auto castOp = operand.get().getDefiningOp<tensor::CastOp>();
        if (!castOp)
          continue;
        auto srcTy = dyn_cast<RankedTensorType>(castOp.getSource().getType());
        auto dstTy = dyn_cast<RankedTensorType>(castOp.getType());
        if (srcTy && dstTy && srcTy.hasStaticShape() &&
            srcTy.getElementType() == dstTy.getElementType()) {
          operand.set(castOp.getSource());
          changed = true;
        }
      }
    });
    return changed ? success() : failure();
  }
};

// Pattern 2: Standardize i1 linalg.fill -> i8 fill + trunci to avoid MLIR bit-packed buffer traps.
struct StandardizeBoolFillToI8 : OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 || op.getNumResults() != 1)
      return failure();
    auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!resTy || !resTy.getElementType().isInteger(1) || !resTy.hasStaticShape())
      return failure();

    Location loc = op.getLoc();
    Type i8 = rewriter.getI8Type();
    Value extVal = arith::ExtUIOp::create(rewriter, loc, i8, op.getInputs()[0]);
    Value emptyI8 = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), i8);
    Value filledI8 = linalg::FillOp::create(rewriter, loc, extVal, emptyI8).getResult(0);

    // Materialize back to i1 via elementwise generic so downstream boolean consumers keep type.
    SmallVector<AffineMap> maps(2, rewriter.getMultiDimIdentityMap(resTy.getRank()));
    SmallVector<utils::IteratorType> iters(resTy.getRank(), utils::IteratorType::parallel);
    Value emptyI1 = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), resTy.getElementType());
    auto truncOp = linalg::GenericOp::create(
        rewriter, loc, TypeRange{resTy}, ValueRange{filledI8}, ValueRange{emptyI1},
        maps, iters, [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
          Value bit = arith::TruncIOp::create(b, bodyLoc, b.getI1Type(), args[0]);
          linalg::YieldOp::create(b, bodyLoc, bit);
        });
    rewriter.replaceOp(op, truncOp.getResults());
    return success();
  }
};

struct CoralLoopPtrCarryPass
    : PassWrapper<CoralLoopPtrCarryPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLoopPtrCarryPass)

  StringRef getArgument() const final { return "coral-flagtree-canonicalize"; }
  StringRef getDescription() const final {
    return "FlagTree/SpacemiT-inspired pre-bufferization canonicalizations (i1 fill, mmt4d casts, loop ptr check)";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // Verify no raw memref/pointer iter_args leak across scf.for without explicit offset carrying.
    WalkResult check = func.walk([](scf::ForOp loop) {
      for (Value init : loop.getInitArgs()) {
        if (isa<UnrankedMemRefType>(init.getType())) {
          loop.emitOpError("loop-carried unranked pointer must be rewritten to integer offset before PtrAnalysis");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (check.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    RewritePatternSet patterns(&getContext());
    patterns.add<StripMmt4dOperandCasts, StandardizeBoolFillToI8>(&getContext());
    if (failed(applyPatternsGreedily(func, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLoopPtrCarryPass() {
  return std::make_unique<CoralLoopPtrCarryPass>();
}

} // namespace mlir::coral
