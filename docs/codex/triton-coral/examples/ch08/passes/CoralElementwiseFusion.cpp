// Coral Ch08.6 优化 Pass 1：算子融合（Elementwise Fusion + Tile-and-Fuse Epilogue）
// 挂接位置：第 5 章 TTIR->Linalg 之后、OneShotBufferize 之前。
// 目标：
//   1) 将连续 Producer-Consumer linalg.generic（如 Softmax 的 sub -> exp -> mul）融合成单个循环，
//      消除中间张量在 32 KiB DTCM 中的临时分配与来回读写；
//   2) 将 linalg.matmul 与下游逐元素 Epilogue（如 bias + relu）按输出 Tile (16x16) 融合到同一 scf.for。

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

// 仅在“单消费者且操作数个数受控”时允许融合，防止融合后单循环体过大导致寄存器溢出或超 8 KiB ITCM。
static bool shouldFuseElementwiseOnCoral(OpOperand *fusedOperand) {
  Operation *producer = fusedOperand->get().getDefiningOp();
  Operation *consumer = fusedOperand->getOwner();
  if (!producer || !consumer)
    return false;
  // 多消费者强行融合会导致重复计算（rematerialization），在低算力边缘 NPU 上通常得不偿失。
  if (!producer->hasOneUse())
    return false;
  // 控制融合后单个 linalg.generic 的总输入数，避免 RV32 标量/向量寄存器压力爆炸。
  auto consumerLinalg = dyn_cast<linalg::GenericOp>(consumer);
  if (consumerLinalg && consumerLinalg.getNumDpsInputs() >= 6)
    return false;
  return true;
}

struct CoralElementwiseFusionPass
    : public PassWrapper<CoralElementwiseFusionPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralElementwiseFusionPass)

  int64_t epilogueTileM = 16;
  int64_t epilogueTileN = 16;

  CoralElementwiseFusionPass() = default;
  CoralElementwiseFusionPass(int64_t tileM, int64_t tileN)
      : epilogueTileM(tileM), epilogueTileN(tileN) {}

  StringRef getArgument() const final { return "coral-elementwise-fusion"; }
  StringRef getDescription() const final {
    return "Fuse Linalg elementwise chains and tile-and-fuse matmul epilogues for Coral DTCM";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *ctx = &getContext();

    // 阶段 A：将命名逐元素算子（含 linalg.transpose 等）通用化，然后做受控逐元素融合。
    // 效果：transpose + add/mul 会被直接折叠进下游 generic 的 indexing_maps，消除显式转置缓冲。
    RewritePatternSet patterns(ctx);
    linalg::populateElementwiseOpsFusionPatterns(patterns, shouldFuseElementwiseOnCoral);
    linalg::populateFoldReshapeOpsByExpansionPatterns(
        patterns, [](OpOperand *) { return true; });
    if (failed(applyPatternsGreedily(func, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // 阶段 B：识别 “linalg.matmul -> 逐元素 generic Epilogue” 模式，按输出 16x16 Tile-and-Fuse。
    IRRewriter rewriter(ctx);
    SmallVector<linalg::GenericOp> epilogues;
    func.walk([&](linalg::GenericOp op) {
      if (!op.hasPureTensorSemantics() || op.getNumLoops() != 2)
        return;
      for (Value in : op.getDpsInputs()) {
        if (isa_and_nonnull<linalg::MatmulOp>(in.getDefiningOp())) {
          epilogues.push_back(op);
          break;
        }
      }
    });

    for (linalg::GenericOp consumer : epilogues) {
      auto tilingIface = dyn_cast<TilingInterface>(consumer.getOperation());
      if (!tilingIface)
        continue;
      scf::SCFTileAndFuseOptions opts;
      SmallVector<OpFoldResult> sizes = {
          rewriter.getIndexAttr(epilogueTileM),
          rewriter.getIndexAttr(epilogueTileN),
      };
      opts.setTilingOptions(scf::SCFTilingOptions().setTileSizes(sizes));

      rewriter.setInsertionPoint(consumer);
      FailureOr<scf::SCFTileAndFuseResult> fused =
          scf::tileConsumerAndFuseProducersUsingSCF(rewriter, tilingIface, opts);
      if (succeeded(fused)) {
        for (auto &[oldVal, newVal] : fused->replacements)
          rewriter.replaceAllUsesWith(oldVal, newVal);
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralElementwiseFusionPass(int64_t tileM = 16,
                                                       int64_t tileN = 16) {
  return std::make_unique<CoralElementwiseFusionPass>(tileM, tileN);
}

// 注册到第 5 章 Bufferization 之前：先泛化命名算子、融合、再清理死代码。
void addCoralFusionPreBufferize(PassManager &pm,
                                int64_t tileM = 16,
                                int64_t tileN = 16) {
  pm.addNestedPass<func::FuncOp>(createLinalgGeneralizeNamedOpsPass());
  pm.addNestedPass<func::FuncOp>(createCoralElementwiseFusionPass(tileM, tileN));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
}

} // namespace mlir::coral
