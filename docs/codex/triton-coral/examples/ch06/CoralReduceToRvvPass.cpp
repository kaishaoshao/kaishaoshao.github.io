// CoralReduceToRvvPass.cpp — Ch06 完整可编译 MLIR C++ Pass：
// 将 1D memref 上的 `linalg.reduce`（sum/min/max/umin/umax/and/or/xor/fadd/fmin/fmax）
// 按目标 RVV VLEN 与 LMUL 切分为：
//   1) 向量寄存器常驻累加主循环（scf.for + vector.transfer_read + 纵向 vector 算术）；
//      尾块不足 VLMAX 时依赖 vector.transfer_read 默认 in_bounds=[false] 与 pad=neutral，
//      由后续 ConvertVectorToSCFPass 生成安全边界保护（零越界读取）；
//      （若需手写 RVV `tu` tail-undisturbed 原语以消除边界分支，见 9.2 节。）
//   2) 循环外唯一 1 次横向归约（vector.reduction -> LLVM -> RVV vred*/vfred*）。
//
// 本次修正：
//   - AddF 单位元改为 IEEE-754 正确的 -0.0（+0.0 与 -0.0 相加会改变符号位）；
//   - detectReduceKind() 严格校验 combine Op 的两个操作数为 block 参数 (in, init)，
//     且 linalg.yield 返回 combine Op 的结果，防止误匹配非归约体；
//   - 补齐 MinSI / MaxUI / MinUI / AndI / OrI / XorI / MinF，对齐 CoralNPU 实际 RVV 指令集；
//   - 修正注释与代码一致（无额外标量尾循环，尾块由 transfer_read padding + VectorToSCF 保护）。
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
#include <memory>

namespace mlir::coral {
namespace {

enum class CoralRedKind {
  None,
  AddI,
  AddF,
  MinSI,
  MaxSI,
  MinUI,
  MaxUI,
  AndI,
  OrI,
  XorI,
  MinF,
  MaxF,
};

static CoralRedKind detectReduceKind(linalg::ReduceOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return CoralRedKind::None;
  if (op.getDimensions().size() != 1 || op.getDimensions()[0] != 0)
    return CoralRedKind::None;
  Block *body = op.getBody();
  if (!body || body->getNumArguments() != 2 || body->getOperations().size() != 2)
    return CoralRedKind::None;

  Operation &comb = body->front();
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1 || comb.getNumOperands() != 2 ||
      comb.getNumResults() != 1 || yield.getOperand(0) != comb.getResult(0))
    return CoralRedKind::None;

  Value a0 = body->getArgument(0);
  Value a1 = body->getArgument(1);
  Value lhs = comb.getOperand(0);
  Value rhs = comb.getOperand(1);
  // 下面所有归约算子都满足交换律，允许 (in, init) 或 (init, in)。
  if (!((lhs == a0 && rhs == a1) || (lhs == a1 && rhs == a0)))
    return CoralRedKind::None;

  if (isa<arith::AddIOp>(comb))
    return CoralRedKind::AddI;
  if (isa<arith::AddFOp>(comb))
    return CoralRedKind::AddF;
  if (isa<arith::MinSIOp>(comb))
    return CoralRedKind::MinSI;
  if (isa<arith::MaxSIOp>(comb))
    return CoralRedKind::MaxSI;
  if (isa<arith::MinUIOp>(comb))
    return CoralRedKind::MinUI;
  if (isa<arith::MaxUIOp>(comb))
    return CoralRedKind::MaxUI;
  if (isa<arith::AndIOp>(comb))
    return CoralRedKind::AndI;
  if (isa<arith::OrIOp>(comb))
    return CoralRedKind::OrI;
  if (isa<arith::XOrIOp>(comb))
    return CoralRedKind::XorI;
  if (isa<arith::MinimumFOp>(comb))
    return CoralRedKind::MinF;
  if (isa<arith::MaximumFOp>(comb))
    return CoralRedKind::MaxF;
  return CoralRedKind::None;
}

static TypedAttr makeNeutralAttr(OpBuilder &b, Type elemTy, CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
  case CoralRedKind::OrI:
  case CoralRedKind::XorI:
  case CoralRedKind::MaxUI:
    return b.getIntegerAttr(elemTy, 0);
  case CoralRedKind::AddF: {
    // IEEE-754 浮点加法单位元是 -0.0（-0.0 + (-0.0) = -0.0，-0.0 + (+0.0) = +0.0）。
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getZero(fty.getFloatSemantics(),
                                                      /*Negative=*/true));
  }
  case CoralRedKind::MinSI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getSignedMaxValue(bits));
  }
  case CoralRedKind::MaxSI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getSignedMinValue(bits));
  }
  case CoralRedKind::MinUI:
  case CoralRedKind::AndI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getAllOnes(bits));
  }
  case CoralRedKind::MinF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getInf(fty.getFloatSemantics(),
                                                     /*Negative=*/false));
  }
  case CoralRedKind::MaxF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getInf(fty.getFloatSemantics(),
                                                     /*Negative=*/true));
  }
  case CoralRedKind::None:
    return {};
  }
  return {};
}

static Value emitCombine(OpBuilder &b, Location loc, CoralRedKind kind,
                         Value lhs, Value rhs) {
  switch (kind) {
  case CoralRedKind::AddI:
    return arith::AddIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AddF:
    return arith::AddFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinSI:
    return arith::MinSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxSI:
    return arith::MaxSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinUI:
    return arith::MinUIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxUI:
    return arith::MaxUIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AndI:
    return arith::AndIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::OrI:
    return arith::OrIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::XorI:
    return arith::XOrIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinF:
    return arith::MinimumFOp::create(b, loc, lhs, rhs);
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
  case CoralRedKind::MinSI:
    return vector::CombiningKind::MINSI;
  case CoralRedKind::MaxSI:
    return vector::CombiningKind::MAXSI;
  case CoralRedKind::MinUI:
    return vector::CombiningKind::MINUI;
  case CoralRedKind::MaxUI:
    return vector::CombiningKind::MAXUI;
  case CoralRedKind::AndI:
    return vector::CombiningKind::AND;
  case CoralRedKind::OrI:
    return vector::CombiningKind::OR;
  case CoralRedKind::XorI:
    return vector::CombiningKind::XOR;
  case CoralRedKind::MinF:
    return vector::CombiningKind::MINIMUMF;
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
    //    尾块不足 VLMAX 时保持默认 in_bounds=[false] 并以 neutral 填充，
    //    后续 ConvertVectorToSCFPass 会自动生成安全边界判断，不越界读取。
    auto vecLoop = scf::ForOp::create(
        rewriter, loc, c0, dimN, cStep, ValueRange{initVec},
        [&](OpBuilder &b, Location bodyLoc, Value iv, ValueRange iterArgs) {
          bool exactMultiple = !inTy.isDynamicDim(0) && (inTy.getDimSize(0) % lanes == 0);
          Value chunk;
          if (exactMultiple) {
            chunk = vector::LoadOp::create(b, bodyLoc, vecTy, input, ValueRange{iv});
          } else {
            Value rem = arith::SubIOp::create(b, bodyLoc, dimN, iv);
            auto maskTy = VectorType::get({lanes}, b.getI1Type());
            Value mask = vector::CreateMaskOp::create(b, bodyLoc, maskTy, ValueRange{rem});
            Value passThru = arith::ConstantOp::create(
                b, bodyLoc, vecTy, DenseElementsAttr::get(vecTy, neutralScalarAttr));
            chunk = vector::MaskedLoadOp::create(b, bodyLoc, vecTy, input, ValueRange{iv}, mask, passThru);
          }
          Value nextAcc = emitCombine(b, bodyLoc, kind, iterArgs[0], chunk);
          scf::YieldOp::create(b, bodyLoc, nextAcc);
        });

    // 2. 退出循环后仅执行唯一 1 次横向归约（下沉到 RVV vred*.vs / vfred*.vs）。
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
    return "Lower 1D linalg.reduce into VLEN/LMUL-tiled vector-accumulator loops";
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
