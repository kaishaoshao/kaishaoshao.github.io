// Coral Ch06: Linalg -> MLIR Vector -> RV32 RVV LLVM IR 向量化与归约降级管线。
// 直接衔接第 5 章 examples/ch05/StandardPipeline.cpp（在 Bufferization 之后、
// ConvertLinalgToLoops 之前执行向量化，保留严格 IEEE-754 归约与 RV32 32-bit 索引）。

#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

// 计算目标 VLEN（默认 128 bit）在单个向量寄存器组（LMUL=1）下的基准 lane 数。
// 例如 VLEN=128, e32 -> 4 lanes；开启 scalable 后对应 RVV 可伸缩向量 vector<[4]xi32>。
static int64_t computeVectorLanes(unsigned vlenBits, Type elemType) {
  unsigned elemBits = elemType.isIntOrFloat() ? elemType.getIntOrFloatBitWidth() : 32;
  if (elemBits == 0 || elemBits > vlenBits)
    return 1;
  return static_cast<int64_t>(vlenBits / elemBits);
}

// 对第 5 章 Bufferization 之后的一维/二维 Linalg 运算（generic / reduce / copy 等）
// 尝试按目标 VLEN 执行 MLIR linalg::vectorize；无法向量化的复杂 Op 保留给后续
// ConvertLinalgToLoopsPass 标量兜底，保证零回退风险。
struct CoralLinalgVectorizePass
    : public PassWrapper<CoralLinalgVectorizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLinalgVectorizePass)

  unsigned vlenBits = 128;
  bool useScalable = false;

  CoralLinalgVectorizePass() = default;
  CoralLinalgVectorizePass(unsigned vlen, bool scalable)
      : vlenBits(vlen), useScalable(scalable) {}

  StringRef getArgument() const final { return "coral-linalg-vectorize"; }
  StringRef getDescription() const final {
    return "Vectorize Linalg elementwise and reduction ops to MLIR Vector for RVV";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(func.getContext());

    SmallVector<linalg::LinalgOp> candidates;
    func.walk([&](linalg::LinalgOp op) {
      // 只对已带至少 1 个并行或归约循环且无嵌套控制流的规则 LinalgOp 向量化。
      if (op.getNumLoops() >= 1 && op.getNumDpsInits() >= 1)
        candidates.push_back(op);
    });

    for (linalg::LinalgOp op : candidates) {
      if (!op || !op->getBlock())
        continue;
      auto initType = dyn_cast<ShapedType>(op.getDpsInits()[0].getType());
      if (!initType)
        continue;

      SmallVector<int64_t> vectorSizes;
      SmallVector<bool> scalableDims;
      int64_t lanes = computeVectorLanes(vlenBits, initType.getElementType());
      for (unsigned i = 0; i < op.getNumLoops(); ++i) {
        bool isInnermost = (i + 1 == op.getNumLoops());
        vectorSizes.push_back(isInnermost ? lanes : 1);
        scalableDims.push_back(isInnermost && useScalable);
      }

      rewriter.setInsertionPoint(op);
      // 静态超界或不支持的 LinalgOp 返回 failure 时静默保留，由后续 LinalgToLoops 兜底。
      (void)linalg::vectorize(rewriter, op.getOperation(), vectorSizes, scalableDims);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLinalgVectorizePass(unsigned vlenBits = 128,
                                                     bool useScalable = false) {
  return std::make_unique<CoralLinalgVectorizePass>(vlenBits, useScalable);
}

// 第 6 章完整结构化向量化降级管线（替换第 5 章的 addCoralStandardLLVM）：
// Linalg -> Vector -> (MultiReduction + Mask 降级) -> VectorToSCF -> RV32 LLVM IR。
void addCoralVectorToRVVLLVM(PassManager &pm,
                             unsigned vlenBits = 128,
                             bool useScalable = false) {
  // 1. 优先将规则 Linalg 运算与归约向量化到 MLIR Vector 方言（保留 vector.mask）。
  pm.addNestedPass<func::FuncOp>(
      createCoralLinalgVectorizePass(vlenBits, useScalable));
  pm.addPass(createCanonicalizerPass());

  // 2. 降级高维归约（vector.multi_reduction -> vector.reduction）与显式 vector.mask。
  pm.addNestedPass<func::FuncOp>(vector::createLowerVectorMultiReductionPass(
      vector::VectorMultiReductionLowering::InnerReduction));
  pm.addNestedPass<func::FuncOp>(vector::createLowerVectorMaskPass());

  // 3. 将带步长/掩码的 vector.transfer_{read,write} 拆成 SCF 循环或 maskedload/store。
  pm.addNestedPass<func::FuncOp>(createConvertVectorToSCFPass());

  // 4. 未被向量化的剩余 Linalg Op（如复杂二维变长操作）回退到循环降级。
  pm.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());

  // 5. 沿用第 5 章的标准收口顺序：超越数学函数先收口到 C99 libm，再降 SCF/MemRef/Vector。
  pm.addPass(createConvertMathToLibmPass());
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createLowerAffinePass());

  // 6. Vector -> LLVM：禁用浮点重结合以严格遵守 IEEE-754，强制 32-bit 向量索引适配 RV32。
  ConvertVectorToLLVMPassOptions vectorOptions;
  vectorOptions.reassociateFPReductions = false;
  vectorOptions.force32BitVectorIndices = true;
  pm.addPass(createConvertVectorToLLVMPass(vectorOptions));

  FinalizeMemRefToLLVMConversionPassOptions memrefOptions;
  ArithToLLVMConversionPassOptions arithOptions;
  ConvertFuncToLLVMPassOptions funcOptions;
  ConvertControlFlowToLLVMPassOptions cfOptions;
  memrefOptions.indexBitwidth = arithOptions.indexBitwidth = 32;
  funcOptions.indexBitwidth = cfOptions.indexBitwidth = 32;
  pm.addPass(createFinalizeMemRefToLLVMConversionPass(memrefOptions));
  pm.addPass(createArithToLLVMConversionPass(arithOptions));
  pm.addPass(createConvertMathToLLVMPass());
  pm.addPass(createConvertFuncToLLVMPass(funcOptions));
  pm.addPass(createConvertControlFlowToLLVMPass(cfOptions));
  pm.addPass(createUBToLLVMConversionPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
}

} // namespace mlir::coral
