// Coral Ch08.6 进阶优化 Pass 8：INT8 QDQ（量化/反量化）融合进 Zvt INT8 Matmul
// 挂接位置：Tensor 级 Linalg（第 7.2 节 Zvt 匹配与 Bufferization 之前）。
// 解决痛点：
//   PyTorch / ONNX 导出的量化模型在 IR 中往往表现为：
//     dequant(A_i8 -> f32) + dequant(B_i8 -> f32) -> FP32 linalg.matmul -> requant(f32 -> i8)
//   若直接降级，FP32 matmul 无法命中 CoralNPU 的 Zvt INT8 矩阵引擎（vtmms.tvv），且 A/B 在
//   32 KiB DTCM 中膨胀 4 倍！
//   本 Pass 识别对称反量化输入（sitofp i8->f32 + mulf scale），将其重写为：
//     1) 硬件原生 INT8 x INT8 -> INT32 linalg.matmul（直接命中第 7 章 Zvt 16x16x32 微核）；
//     2) 将合并缩放因子 combined_scale = scale_a * scale_b 推迟到输出 Epilogue linalg.generic，
//        使中间 DTCM 流量直降 75%，并可直接与下游 bias/relu/requant 融合。

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <memory>
#include <optional>

namespace mlir::coral {
namespace {

struct DequantSource {
  Value i8Tensor;
  Value scaleF32;
};

// 匹配对称反量化 linalg.generic：
//   %x_f32 = linalg.generic ins(%x_i8 : tensor<...xi8>) {
//     ^bb0(%in: i8, %out: f32):
//       %f = arith.sitofp %in : i8 to f32
//       %s = arith.mulf %f, %scale : f32
//       linalg.yield %s : f32
//   }
static std::optional<DequantSource> matchSymmetricDequant(Value v) {
  auto generic = v.getDefiningOp<linalg::GenericOp>();
  if (!generic || !generic.hasPureTensorSemantics() || generic.getNumDpsInputs() != 1)
    return std::nullopt;
  if (generic.getNumReductionLoops() != 0)
    return std::nullopt;
  for (AffineMap map : generic.getIndexingMapsArray())
    if (!map.isIdentity())
      return std::nullopt;

  Value src = generic.getDpsInputs()[0];
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  if (!srcTy || !srcTy.getElementType().isSignlessInteger(8))
    return std::nullopt;

  Block &body = generic.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return std::nullopt;

  auto mul = yield.getOperand(0).getDefiningOp<arith::MulFOp>();
  if (!mul)
    return std::nullopt;

  auto checkSide = [&](Value lhs, Value rhs) -> std::optional<DequantSource> {
    auto sitofp = lhs.getDefiningOp<arith::SIToFPOp>();
    if (!sitofp || sitofp.getIn() != body.getArgument(0))
      return std::nullopt;
    // scale 必须来自循环外部（标量 f32 常量或函数参数）
    if (rhs.getParentBlock() == &body || !rhs.getType().isF32())
      return std::nullopt;
    return DequantSource{src, rhs};
  };

  if (auto matched = checkSide(mul.getLhs(), mul.getRhs()))
    return matched;
  return checkSide(mul.getRhs(), mul.getLhs());
}

// 将 FP32 matmul(dequant(A_i8), dequant(B_i8)) 改写为：
//   INT32 acc = linalg.matmul(A_i8, B_i8, fill(0))   -> 命中 Zvt INT8 矩阵引擎
//   FP32  out = C_init + sitofp(acc) * (scale_a * scale_b)
struct FoldSymmetricQdqMatmul : OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (!matmul.hasPureTensorSemantics())
      return failure();
    auto outTy = dyn_cast<RankedTensorType>(matmul.getResult(0).getType());
    if (!outTy || !outTy.getElementType().isF32() || !outTy.hasStaticShape())
      return failure();

    auto dqA = matchSymmetricDequant(matmul.getDpsInputs()[0]);
    auto dqB = matchSymmetricDequant(matmul.getDpsInputs()[1]);
    if (!dqA || !dqB)
      return failure();

    Location loc = matmul.getLoc();
    auto i32Ty = rewriter.getI32Type();
    auto accTy = RankedTensorType::get(outTy.getShape(), i32Ty);

    // 1. 构造零初始化的 INT32 累加张量并执行原生 INT8 -> INT32 linalg.matmul
    Value emptyAcc = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(), i32Ty);
    Value zeroI32 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
    Value zeroAcc = linalg::FillOp::create(
        rewriter, loc, ValueRange{zeroI32}, ValueRange{emptyAcc}).getResult(0);
    Value accI32 = linalg::MatmulOp::create(
        rewriter, loc, TypeRange{accTy},
        ValueRange{dqA->i8Tensor, dqB->i8Tensor}, ValueRange{zeroAcc}).getResult(0);

    // 2. 合并量化缩放因子 combinedScale = scale_a * scale_b，在 Epilogue 一次完成缩放与累加
    Value combinedScale = arith::MulFOp::create(rewriter, loc, dqA->scaleF32, dqB->scaleF32);
    Value initC = matmul.getDpsInits()[0];

    AffineMap id2d = rewriter.getMultiDimIdentityMap(2);
    SmallVector<AffineMap> maps = {id2d, id2d};
    SmallVector<utils::IteratorType> iterTypes(2, utils::IteratorType::parallel);

    auto epilogue = linalg::GenericOp::create(
        rewriter, loc, TypeRange{outTy}, ValueRange{accI32}, ValueRange{initC},
        maps, iterTypes,
        [&](OpBuilder &b, Location nestedLoc, ValueRange blockArgs) {
          Value accF32 = arith::SIToFPOp::create(b, nestedLoc, b.getF32Type(), blockArgs[0]);
          Value scaled = arith::MulFOp::create(b, nestedLoc, accF32, combinedScale);
          Value added = arith::AddFOp::create(b, nestedLoc, blockArgs[1], scaled);
          linalg::YieldOp::create(b, nestedLoc, added);
        });

    rewriter.replaceOp(matmul, epilogue.getResults());
    return success();
  }
};

struct CoralQdqFusionPass
    : public PassWrapper<CoralQdqFusionPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralQdqFusionPass)

  StringRef getArgument() const final { return "coral-qdq-fusion"; }
  StringRef getDescription() const final {
    return "Fuse INT8 symmetric dequantize into Zvt INT8->INT32 linalg.matmul + scaled epilogue";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSymmetricQdqMatmul>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCoralQdqFusionPass() {
  return std::make_unique<CoralQdqFusionPass>();
}

} // namespace mlir::coral
