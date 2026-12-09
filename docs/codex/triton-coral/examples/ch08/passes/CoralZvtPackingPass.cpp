// Coral Ch08.6 优化 Pass 4：面向 Zvt 硬件的显式 Layout Packing 与外提（linalg.pack + LICM）
// 挂接位置：第 7.2 节 Bufferization 之前（Tensor 级 Linalg）。
// 核心原理：
//   Coral Zvt INT8 微内核（16x16x4）要求输入 A/B 按 K-major 分块连续排列。
//   若把打包藏在 C 微内核里，每遍历一行 M-tile 都会重复打包权重 B。
//   本 Pass 在 Linalg 层显式发射 linalg.pack / linalg.unpack，将行主序 tensor<MxKxi8>
//   与 tensor<KxNxi8> 重排为 Zvt 友好分块布局（如 16x4 内块），随后配合标准
//   LoopInvariantCodeMotion (LICM) 自动将循环不变的权重 B 打包外提到外层循环之外！

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

struct CoralZvtPackingPass
    : public PassWrapper<CoralZvtPackingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralZvtPackingPass)

  // Zvt 硬件微内核内块维度：M=16, N=16, K=4（单条 vtmms.tvv 步进 K=4）
  int64_t innerM = 16;
  int64_t innerN = 16;
  int64_t innerK = 4;

  CoralZvtPackingPass() = default;
  CoralZvtPackingPass(int64_t m, int64_t n, int64_t k)
      : innerM(m), innerN(n), innerK(k) {}

  StringRef getArgument() const final { return "coral-zvt-packing"; }
  StringRef getDescription() const final {
    return "Pack INT8 linalg.matmul operands into Zvt 16x16x4 hardware tile layout";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<linalg::MatmulOp> candidates;
    func.walk([&](linalg::MatmulOp op) {
      if (!op.hasPureTensorSemantics())
        return;
      auto aTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
      auto bTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[1].getType());
      auto cTy = dyn_cast<RankedTensorType>(op.getDpsInits()[0].getType());
      if (!aTy || !bTy || !cTy)
        return;
      // 匹配 Coral Zvt 有符号 INT8 x INT8 -> INT32 矩阵乘
      bool isZvtI8 = aTy.getElementType().isSignlessInteger(8) &&
                     bTy.getElementType().isSignlessInteger(8) &&
                     cTy.getElementType().isSignlessInteger(32);
      if (isZvtI8)
        candidates.push_back(op);
    });

    for (linalg::MatmulOp matmul : candidates) {
      // linalg::pack 按循环维度顺序 [M, N, K] 接收内块尺寸：
      // - 输入 A (M, K) -> tensor<(M/16) x (K/4) x 16 x 4 x i8>
      // - 输入 B (K, N) -> tensor<(K/4) x (N/16) x 4 x 16 x i8>
      // - 输出 C (M, N) -> tensor<(M/16) x (N/16) x 16 x 16 x i32>（末端再接 linalg.unpack）
      SmallVector<OpFoldResult> packedSizes = {
          rewriter.getIndexAttr(innerM),
          rewriter.getIndexAttr(innerN),
          rewriter.getIndexAttr(innerK),
      };
      rewriter.setInsertionPoint(matmul);
      FailureOr<linalg::PackResult> packed =
          linalg::pack(rewriter, cast<linalg::LinalgOp>(matmul.getOperation()), packedSizes);
      if (failed(packed))
        continue;
      // packed->packedLinalgOp 已在原位替换 matmul，且自动生成首尾的 linalg.pack / linalg.unpack。
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralZvtPackingPass(int64_t innerM = 16,
                                                int64_t innerN = 16,
                                                int64_t innerK = 4) {
  return std::make_unique<CoralZvtPackingPass>(innerM, innerN, innerK);
}

// 完整 Zvt Packing + 权重打包外提流水线：
// 先生成显式 linalg.pack，再运行 LICM 把不依赖 M 循环变量的权重 B 打包提到外层！
void addCoralZvtPackingPipeline(PassManager &pm,
                                int64_t innerM = 16,
                                int64_t innerN = 16,
                                int64_t innerK = 4) {
  pm.addNestedPass<func::FuncOp>(createCoralZvtPackingPass(innerM, innerN, innerK));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createLoopInvariantCodeMotionPass());
}

} // namespace mlir::coral
