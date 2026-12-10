// Coral Ch08.6 优化 Pass 2：面向 32 KiB DTCM 片上缓存约束的自动 Tiling 与循环变换
// 挂接位置：Tensor 级 Linalg（第 5.5 节 Bufferization 之前 / 第 7.2 节矩阵降级之前）。
// 硬件预算公式：
//   单核可用 DTCM = 32 KiB - 256 B (ABI 帧) - 4 KiB (栈区) = 28,416 B (~27.7 KiB)
//   双缓冲（Ch12.3）下每 lane 可用预算折半至 ~13.8 KiB。
//   对 Matmul(M,N,K)：T_M*T_K*sizeof(A) + T_K*T_N*sizeof(B) + T_M*T_N*sizeof(C) <= dtcmBudgetBytes。

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

static int64_t elementByteWidth(Type elemType) {
  if (elemType.isIntOrFloat())
    return std::max<int64_t>(1, (elemType.getIntOrFloatBitWidth() + 7) / 8);
  return 4;
}

// 在不突破 DTCM 预算的前提下，求解对齐硬件粒度的 Matmul (T_M, T_N, T_K)：
// - INT8 Zvt 硬件最小对齐粒度：M=16, N=16, K=32（对应第 7.1 节 min_dot_size）；
// - FP16/FP32 通用路径对齐粒度：M=16, N=16, K=16。
static SmallVector<int64_t, 3> chooseMatmulTileSizes(linalg::MatmulOp op,
                                                     int64_t dtcmBudgetBytes) {
  auto aTy = cast<ShapedType>(op.getDpsInputs()[0].getType());
  auto bTy = cast<ShapedType>(op.getDpsInputs()[1].getType());
  auto cTy = cast<ShapedType>(op.getDpsInits()[0].getType());

  int64_t sA = elementByteWidth(aTy.getElementType());
  int64_t sB = elementByteWidth(bTy.getElementType());
  int64_t sC = elementByteWidth(cTy.getElementType());

  bool isZvtI8 = aTy.getElementType().isSignlessInteger(8) &&
                 bTy.getElementType().isSignlessInteger(8) &&
                 cTy.getElementType().isSignlessInteger(32);

  // 硬件对齐下界（也是 Zvt / FP16 微内核原子块大小）
  int64_t minM = 16, minN = 16, minK = isZvtI8 ? 32 : 16;
  int64_t M = aTy.isDynamicDim(0) ? 64 : aTy.getDimSize(0);
  int64_t K = aTy.isDynamicDim(1) ? 64 : aTy.getDimSize(1);
  int64_t N = bTy.isDynamicDim(1) ? 64 : bTy.getDimSize(1);

  int64_t tM = std::min(M, int64_t{64});
  int64_t tN = std::min(N, int64_t{64});
  int64_t tK = std::min(K, int64_t{64});

  auto workingSet = [&](int64_t m, int64_t n, int64_t k) {
    return m * k * sA + k * n * sB + m * n * sC;
  };

  // 贪心缩减：优先按 2 的幂把超过预算的 tile 逐维折半，直到满足 DTCM 上限。
  while (workingSet(tM, tN, tK) > dtcmBudgetBytes) {
    if (tK >= minK * 2) {
      tK /= 2;
    } else if (tN >= minN * 2) {
      tN /= 2;
    } else if (tM >= minM * 2) {
      tM /= 2;
    } else {
      break;
    }
  }
  return {std::max(minM, tM), std::max(minN, tN), std::max(minK, tK)};
}

// 对逐元素/归约 linalg.generic，沿最外层分块，使单块工作集适配 DTCM 且最内层对齐 RVV VLMAX。
static SmallVector<int64_t> chooseGenericTileSizes(linalg::GenericOp op,
                                                   int64_t dtcmBudgetBytes,
                                                   int64_t rvvVlenBits) {
  unsigned numLoops = op.getNumLoops();
  SmallVector<int64_t> tiles(numLoops, 0);
  if (numLoops == 0)
    return tiles;

  int64_t totalBytesPerElem = 0;
  for (Value v : op.getDpsInputs())
    if (auto st = dyn_cast<ShapedType>(v.getType()))
      totalBytesPerElem += elementByteWidth(st.getElementType());
  for (Value v : op.getDpsInits())
    if (auto st = dyn_cast<ShapedType>(v.getType()))
      totalBytesPerElem += elementByteWidth(st.getElementType());
  totalBytesPerElem = std::max<int64_t>(4, totalBytesPerElem);

  // 单次 tile 允许的最大元素数（向下对齐到 RVV e32 VLMAX = VLEN/32）。
  int64_t vlmax = std::max<int64_t>(4, rvvVlenBits / 32);
  int64_t maxElems = std::max(vlmax, (dtcmBudgetBytes / totalBytesPerElem / vlmax) * vlmax);

  if (numLoops == 1) {
    tiles[0] = maxElems;
  } else {
    // 2D+ 逐元素算子：外层按行切块，内层保留整行连续访存以触发单位步长 RVV vle32.v。
    tiles[0] = 1;
  }
  return tiles;
}

struct CoralDTCMTilingPass
    : public PassWrapper<CoralDTCMTilingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralDTCMTilingPass)

  // 默认 24 KiB 安全工作集预算（在 27.7 KiB 可用 DTCM 中预留 ~3.7 KiB 给标量临时量与对齐间隙）。
  int64_t dtcmBudgetBytes = 24 * 1024;
  int64_t rvvVlenBits = 128;
  bool doubleBuffered = false;

  CoralDTCMTilingPass() = default;
  CoralDTCMTilingPass(int64_t budgetBytes, int64_t vlenBits, bool doubleBuf)
      : dtcmBudgetBytes(budgetBytes), rvvVlenBits(vlenBits), doubleBuffered(doubleBuf) {}

  StringRef getArgument() const final { return "coral-dtcm-tiling"; }
  StringRef getDescription() const final {
    return "Tile Linalg matmul and generic ops to fit Coral 32 KiB DTCM budget";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());
    int64_t effectiveBudget = doubleBuffered ? (dtcmBudgetBytes / 2) : dtcmBudgetBytes;

    // 1. 收集所有尚未切块的顶层 linalg.matmul（避免重复切分已位于 scf.for 内的微核）。
    SmallVector<linalg::MatmulOp> matmuls;
    func.walk([&](linalg::MatmulOp op) {
      if (op.hasPureTensorSemantics() && !op->getParentOfType<scf::ForOp>())
        matmuls.push_back(op);
    });

    for (linalg::MatmulOp matmul : matmuls) {
      auto tilingIface = dyn_cast<TilingInterface>(matmul.getOperation());
      if (!tilingIface)
        continue;
      SmallVector<int64_t, 3> tileInts = chooseMatmulTileSizes(matmul, effectiveBudget);
      SmallVector<OpFoldResult> tileSizes;
      for (int64_t sz : tileInts)
        tileSizes.push_back(rewriter.getIndexAttr(sz));

      // 采用 [M, N, K] 循环顺序（外层固定输出 C tile，内层沿 K 累加），最大限度复用累加器 C！
      scf::SCFTilingOptions options;
      options.setTileSizes(tileSizes);
      options.setInterchange({0, 1, 2});

      rewriter.setInsertionPoint(matmul);
      FailureOr<scf::SCFTilingResult> tiled =
          scf::tileUsingSCF(rewriter, tilingIface, options);
      if (succeeded(tiled)) {
        rewriter.replaceOp(matmul, tiled->replacements);
      }
    }

    // 2. 对超出 DTCM 容量的顶层 1D/2D linalg.generic 执行预算驱动 Tiling。
    SmallVector<linalg::GenericOp> generics;
    func.walk([&](linalg::GenericOp op) {
      if (op.hasPureTensorSemantics() && !op->getParentOfType<scf::ForOp>())
        generics.push_back(op);
    });

    for (linalg::GenericOp generic : generics) {
      auto initTy = dyn_cast<RankedTensorType>(generic.getDpsInits()[0].getType());
      if (!initTy || !initTy.hasStaticShape())
        continue;
      int64_t elemBytes = elementByteWidth(initTy.getElementType());
      if (initTy.getNumElements() * elemBytes * 2 <= effectiveBudget)
        continue; // 已在预算内，无需引入额外分块循环开销。

      auto tilingIface = dyn_cast<TilingInterface>(generic.getOperation());
      if (!tilingIface)
        continue;
      SmallVector<int64_t> tileInts =
          chooseGenericTileSizes(generic, effectiveBudget, rvvVlenBits);
      SmallVector<OpFoldResult> tileSizes;
      for (int64_t sz : tileInts)
        tileSizes.push_back(rewriter.getIndexAttr(sz));

      rewriter.setInsertionPoint(generic);
      FailureOr<scf::SCFTilingResult> tiled =
          scf::tileUsingSCF(rewriter, tilingIface, scf::SCFTilingOptions().setTileSizes(tileSizes));
      if (succeeded(tiled)) {
        rewriter.replaceOp(generic, tiled->replacements);
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralDTCMTilingPass(int64_t dtcmBudgetBytes = 24 * 1024,
                                                int64_t rvvVlenBits = 128,
                                                bool doubleBuffered = false) {
  return std::make_unique<CoralDTCMTilingPass>(dtcmBudgetBytes, rvvVlenBits, doubleBuffered);
}

} // namespace mlir::coral
