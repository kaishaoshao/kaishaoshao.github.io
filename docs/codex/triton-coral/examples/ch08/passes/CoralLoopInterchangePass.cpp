// Coral Ch08.6 优化 Pass 6：面向 RVV 单位步长访存的循环交换（Loop Interchange）
// 挂接位置：Linalg 阶段（第 6.1 节 RVVVectorizePipeline 之前）。
// 核心原理：
//   当 2D linalg.generic 的最内层循环沿“列”遍历行主序张量（如 affine_map<(d0, d1) -> (d1, d0)>）时，
//   相邻迭代访问地址间隔 stride = row_bytes（跨步访存），RVV 后端只能生成低效的 vlse32.v
//   甚至退化为标量循环。本 Pass 对每个并行维度按“成为 stride-1 连续访存的权重”打分，
//   自动调用 linalg::interchangeGenericOp() 把连续维度交换到最内层，打通高效 vle32.v/vse32.v！

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include <memory>
#include <numeric>

namespace mlir::coral {
namespace {

// 计算将循环维度 dim 放到最内层时的“单位步长收益分”：
// - 输出张量最内维正好是 dim -> +2 分（连续写回避免写合并惩罚与 RMW 冲突）；
// - 输入张量最内维正好是 dim -> +1 分（触发连续向量加载 vle32.v）。
static int scoreUnitStrideDimension(linalg::GenericOp op, unsigned dim) {
  int score = 0;
  unsigned numInputs = op.getNumDpsInputs();
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  for (unsigned idx = 0; idx < maps.size(); ++idx) {
    AffineMap map = maps[idx];
    if (map.getNumResults() == 0)
      continue;
    auto innermostExpr = dyn_cast<AffineDimExpr>(map.getResults().back());
    if (innermostExpr && innermostExpr.getPosition() == dim) {
      bool isOutput = (idx >= numInputs);
      score += isOutput ? 2 : 1;
    }
  }
  return score;
}

struct CoralLoopInterchangePass
    : public PassWrapper<CoralLoopInterchangePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLoopInterchangePass)

  StringRef getArgument() const final { return "coral-loop-interchange"; }
  StringRef getDescription() const final {
    return "Interchange Linalg parallel loops to make innermost accesses unit-stride for RVV";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<linalg::GenericOp> candidates;
    func.walk([&](linalg::GenericOp op) {
      if (op.getNumLoops() >= 2 && op.getNumReductionLoops() == 0)
        candidates.push_back(op);
    });

    for (linalg::GenericOp generic : candidates) {
      unsigned numLoops = generic.getNumLoops();
      unsigned bestDim = numLoops - 1;
      int bestScore = scoreUnitStrideDimension(generic, bestDim);

      for (unsigned d = 0; d + 1 < numLoops; ++d) {
        int s = scoreUnitStrideDimension(generic, d);
        if (s > bestScore) {
          bestScore = s;
          bestDim = d;
        }
      }
      // 最内层已经是最佳连续维度，无需交换。
      if (bestDim == numLoops - 1)
        continue;

      // 构造置换向量：将 bestDim 移到最后（最内层），其余维度保持相对顺序不变。
      SmallVector<unsigned> perm;
      perm.reserve(numLoops);
      for (unsigned d = 0; d < numLoops; ++d) {
        if (d != bestDim)
          perm.push_back(d);
      }
      perm.push_back(bestDim);

      rewriter.setInsertionPoint(generic);
      (void)linalg::interchangeGenericOp(rewriter, generic, perm);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLoopInterchangePass() {
  return std::make_unique<CoralLoopInterchangePass>();
}

} // namespace mlir::coral
