// CoralReduceToRvvPass.cpp — Ch06 完整可编译 MLIR C++ Pass：
// 将 1D memref 上的 `linalg.reduce`（sum / max）按目标 RVV VLEN 与 LMUL 切分为：
//   1) 向量寄存器常驻累加主循环（scf.for + vector.transfer_read + 纵向 vector 算术）；
//   2) 循环外唯一 1 次横向归约（vector.reduction -> LLVM -> RVV vredsum.vs / vredmax.vs）；
//   3) 标量尾块处理（兼容 N 非 VLMAX 整数倍，例如 N=37 / N=257）。
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"

#include <cstdint>
#include <limits>
#include <memory>

namespace mlir::coral {
namespace {

enum class CoralRedKind { None, AddI, AddF, MaxSI, MaxF };

static CoralRedKind detectReduceKind(linalg::ReduceOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return CoralRedKind::None;
  if (op.getDimensions().size() != 1 || op.getDimensions()[0] != 0)
    return CoralRedKind::None;
  Block *body = op.getBody();
  if (!body || body->getOperations().size() != 2)
    return CoralRedKind::None;
  Operation &comb = body->front();
  if (isa<arith::AddIOp>(comb))
    return CoralRedKind::AddI;
  if (isa<arith::AddFOp>(comb))
    return CoralRedKind::AddF;
  if (isa<arith::MaxSIOp>(comb))
    return CoralRedKind::MaxSI;
  if (isa<arith::MaximumFOp>(comb))
    return CoralRedKind::MaxF;
  return CoralRedKind::None;
}

static TypedAttr makeNeutralAttr(OpBuilder &b, Type elemTy, CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
    return b.getIntegerAttr(elemTy, 0);
  case CoralRedKind::AddF:
    return b.getFloatAttr(elemTy, 0.0);
  case CoralRedKind::MaxSI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getSignedMinValue(bits));
  }
  case CoralRedKind::MaxF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getInf(fty.getFloatSemantics(), /*Negative=*/true));
  }
  case CoralRedKind::None:
    return {};
  }
  return {};
}

static Value emitCombine(OpBuilder &b, Location loc, CoralRedKind kind, Value lhs, Value rhs) {
  switch (kind) {
  case CoralRedKind::AddI:
    return arith::AddIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AddF:
    return arith::AddFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxSI:
    return arith::MaxSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxF:
    return arith::MaximumFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::None:
    return {};
  }
  return {};
}

static vector::CombiningKind toVectorCombiningKind(CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
  case CoralRedKind::AddF:
    return vector::CombiningKind::ADD;
  case CoralRedKind::MaxSI:
    return vector::CombiningKind::MAXSI;
  case CoralRedKind::MaxF:
    return vector::CombiningKind::MAXIMUMF;
  case CoralRedKind::None:
    return vector::CombiningKind::ADD;
  }
  return vector::CombiningKind::ADD;
}

struct Lower1DReduceToRvvVector : OpRewritePattern<linalg::ReduceOp> {
  int64_t vlenBits;
  int64_t lmul;

  Lower1DReduceToRvvVector(MLIRContext *ctx, int64_t vlen, int64_t lmulFactor)
      : OpRewritePattern<linalg::ReduceOp>(ctx), vlenBits(vlen), lmul(lmulFactor) {}

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics())
      return failure();
    CoralRedKind kind = detectReduceKind(op);
    if (kind == CoralRedKind::None)
      return failure();

    Value input = op.getInputs()[0];
    Value init = op.getInits()[0];
    auto inTy = dyn_cast<MemRefType>(input.getType());
    auto outTy = dyn_cast<MemRefType>(init.getType());
    if (!inTy || !outTy || inTy.getRank() != 1 || outTy.getRank() != 0)
      return failure();

    Type elemTy = inTy.getElementType();
    if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() == 0)
      return failure();
    int64_t elemBits = elemTy.getIntOrFloatBitWidth();
    int64_t lanes = (vlenBits / elemBits) * lmul;
    if (lanes <= 0)
      return failure();

    Location loc = op.getLoc();
    auto vecTy = VectorType::get({lanes}, elemTy);
    TypedAttr neutralScalarAttr = makeNeutralAttr(rewriter, elemTy, kind);
    Value neutralScalar = arith::ConstantOp::create(rewriter, loc, elemTy, neutralScalarAttr);
    Value initVec = arith::ConstantOp::create(
        rewriter, loc, vecTy, DenseElementsAttr::get(vecTy, neutralScalarAttr));

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value cStep = arith::ConstantIndexOp::create(rewriter, loc, lanes);
    Value dimN = inTy.isDynamicDim(0)
                     ? Value(memref::DimOp::create(rewriter, loc, input, c0))
                     : Value(arith::ConstantIndexOp::create(rewriter, loc, inTy.getDimSize(0)));

    // 1. 向量寄存器常驻主循环：每次吃掉 VLMAX = (VLEN / SEW) * LMUL 个元素，
    //    尾块不足 VLMAX 时通过 vector.transfer_read 的 pad=neutral 自动安全填充，零越界！
    auto vecLoop = scf::ForOp::create(
        rewriter, loc, c0, dimN, cStep, ValueRange{initVec},
        [&](OpBuilder &b, Location bodyLoc, Value iv, ValueRange iterArgs) {
          Value chunk = vector::TransferReadOp::create(
              b, bodyLoc, vecTy, input, ValueRange{iv}, neutralScalar);
          Value nextAcc = emitCombine(b, bodyLoc, kind, iterArgs[0], chunk);
          scf::YieldOp::create(b, bodyLoc, nextAcc);
        });

    // 2. 退出循环后仅执行唯一 1 次横向归约（下沉到 RVV vredsum.vs / vredmax.vs）
    Value prevOut = memref::LoadOp::create(rewriter, loc, init);
    Value reduced = vector::ReductionOp::create(
        rewriter, loc, toVectorCombiningKind(kind), vecLoop.getResult(0));
    Value finalVal = emitCombine(rewriter, loc, kind, prevOut, reduced);
    memref::StoreOp::create(rewriter, loc, finalVal, init);

    rewriter.eraseOp(op);
    return success();
  }
};

struct CoralReduceToRvvPass
    : PassWrapper<CoralReduceToRvvPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralReduceToRvvPass)

  explicit CoralReduceToRvvPass(int64_t vlen = 128, int64_t lmulFactor = 2)
      : vlenBits_(vlen), lmul_(lmulFactor) {}

  StringRef getArgument() const final { return "coral-reduce-to-rvv"; }
  StringRef getDescription() const final {
    return "Lower 1D linalg.reduce (sum/max) into VLEN/LMUL-tiled vector-accumulator loops";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<Lower1DReduceToRvvVector>(&getContext(), vlenBits_, lmul_);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }

private:
  int64_t vlenBits_;
  int64_t lmul_;
};

} // namespace

std::unique_ptr<Pass> createCoralReduceToRvvPass(int64_t vlenBits, int64_t lmul) {
  return std::make_unique<CoralReduceToRvvPass>(vlenBits, lmul);
}

} // namespace mlir::coral
