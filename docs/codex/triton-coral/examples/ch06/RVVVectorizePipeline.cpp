// RVVVectorizePipeline.cpp — Ch06 路线 A（Linalg -> MLIR Vector -> RV32V LLVM IR）：
//   - CoralLinalgVectorizePass: 按 (VLEN, LMUL, scalable) 向量化规则 Linalg 算子，
//     并内置 CoralNPU Zve32f 硬件护栏（拦截 >32-bit `e64` 元素）；
//   - CoralRV32VectorToLLVMPass: 在共享 32-bit index LLVMTypeConverter 下统一降级
//     Vector/MemRef/Arith/Math/Func/CF/UB，消除 LLVM 24 i32 <-> i64 描述符冲突；
//     支持 `fastMathReduce` 切换严格 IEEE-754 (`vfredosum.vs`) 与快数学 (`vfredusum.vs`)。

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

static int64_t sanitizeVectorLmul(int64_t lmul) {
  if (lmul >= 4)
    return 4;
  if (lmul >= 2)
    return 2;
  return 1;
}

// 计算目标 VLEN 与 LMUL 下的向量 lane 数；Zve32f 仅允许 <=32-bit 元素。
static int64_t computeVectorLanes(unsigned vlenBits, int64_t lmul, Type elemType) {
  if (!elemType.isIntOrFloat())
    return 0;
  unsigned elemBits = elemType.getIntOrFloatBitWidth();
  if (elemBits == 0 || elemBits > 32 || elemBits > vlenBits)
    return 0;
  return static_cast<int64_t>(vlenBits / elemBits) * sanitizeVectorLmul(lmul);
}

struct CoralLinalgVectorizePass
    : public PassWrapper<CoralLinalgVectorizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLinalgVectorizePass)

  unsigned vlenBits = 128;
  bool useScalable = false;
  int64_t lmul = 1;

  CoralLinalgVectorizePass() = default;
  CoralLinalgVectorizePass(unsigned vlen, bool scalable, int64_t lmulFactor)
      : vlenBits(vlen), useScalable(scalable),
        lmul(sanitizeVectorLmul(lmulFactor)) {}

  StringRef getArgument() const final { return "coral-linalg-vectorize"; }
  StringRef getDescription() const final {
    return "Vectorize Zve32f-legal Linalg ops to MLIR Vector for RVV";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(func.getContext());

    SmallVector<linalg::LinalgOp> candidates;
    func.walk([&](linalg::LinalgOp op) {
      if (op.getNumLoops() >= 1 && op.getNumDpsInits() >= 1)
        candidates.push_back(op);
    });

    for (linalg::LinalgOp op : candidates) {
      if (!op || !op->getBlock())
        continue;
      auto initType = dyn_cast<ShapedType>(op.getDpsInits()[0].getType());
      if (!initType)
        continue;

      int64_t lanes = computeVectorLanes(vlenBits, lmul, initType.getElementType());
      if (lanes <= 0)
        continue; // Zve32f 护栏：e64 等留给标量循环兜底。

      SmallVector<int64_t> vectorSizes;
      SmallVector<bool> scalableDims;
      for (unsigned i = 0; i < op.getNumLoops(); ++i) {
        bool isInnermost = (i + 1 == op.getNumLoops());
        vectorSizes.push_back(isInnermost ? lanes : 1);
        scalableDims.push_back(isInnermost && useScalable);
      }

      rewriter.setInsertionPoint(op);
      (void)linalg::vectorize(rewriter, op.getOperation(), vectorSizes, scalableDims);
    }
  }
};

// LLVM 24 补丁：canonicalizer 会把静态 tail `vector.create_mask(k)` 折叠成
// `vector.constant_mask [k]`，但 `populateVectorToLLVMConversionPatterns` 不再直接
// 降级 1D `vector.constant_mask`；在此把它展开为 `arith.constant dense<...>`。
struct Lower1DConstantMaskToArith : OpRewritePattern<vector::ConstantMaskOp> {
  using OpRewritePattern<vector::ConstantMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ConstantMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto vecTy = dyn_cast<VectorType>(op.getType());
    if (!vecTy || vecTy.getRank() != 1 || vecTy.isScalable())
      return failure();
    int64_t n = vecTy.getDimSize(0);
    int64_t k = op.getMaskDimSizes()[0];
    SmallVector<bool> bits(n, false);
    for (int64_t i = 0; i < k && i < n; ++i)
      bits[i] = true;
    auto attr = DenseElementsAttr::get(vecTy, ArrayRef<bool>(bits));
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, vecTy, attr);
    return success();
  }
};

struct CoralRV32VectorToLLVMPass
    : public PassWrapper<CoralRV32VectorToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralRV32VectorToLLVMPass)

  bool fastMathReduce = false;

  CoralRV32VectorToLLVMPass() = default;
  explicit CoralRV32VectorToLLVMPass(bool fastMath) : fastMathReduce(fastMath) {}

  StringRef getArgument() const final { return "coral-rv32-vector-to-llvm"; }
  StringRef getDescription() const final {
    return "Convert Vector/MemRef/Arith/Math/Func/CF/UB to RV32 LLVM dialect (index=32)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    // 先降级 1D vector.transfer_{read,write} 与折叠后的 1D vector.constant_mask。
    {
      RewritePatternSet prePatterns(ctx);
      vector::populateVectorTransferLoweringPatterns(prePatterns,
                                                     /*maxTransferRank=*/1);
      prePatterns.add<Lower1DConstantMaskToArith>(ctx);
      (void)applyPatternsGreedily(module, std::move(prePatterns));
    }

    LowerToLLVMOptions options(ctx);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(ctx, options);

    RewritePatternSet patterns(ctx);
    // fastMathReduce=false -> 严格 IEEE-754 (vfredosum.vs)
    // fastMathReduce=true  -> 允许无序浮点归约重结合 (vfredusum.vs)
    populateVectorToLLVMConversionPatterns(
        converter, patterns,
        /*reassociateFPReductions=*/fastMathReduce,
        /*force32BitVectorIndices=*/true);
    populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateFuncToLLVMConversionPatterns(converter, patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    ub::populateUBToLLVMConversionPatterns(converter, patterns);

    LLVMConversionTarget target(*ctx);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<vector::VectorDialect, memref::MemRefDialect,
                             arith::ArithDialect, math::MathDialect,
                             func::FuncDialect, cf::ControlFlowDialect,
                             ub::UBDialect>();

    if (failed(applyFullConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLinalgVectorizePass(unsigned vlenBits = 128,
                                                     bool useScalable = false,
                                                     int64_t lmul = 1) {
  return std::make_unique<CoralLinalgVectorizePass>(vlenBits, useScalable, lmul);
}

std::unique_ptr<Pass> createCoralRV32VectorToLLVMPass(bool fastMathReduce = false) {
  return std::make_unique<CoralRV32VectorToLLVMPass>(fastMathReduce);
}

void addCoralVectorToRVVLLVM(PassManager &pm,
                             unsigned vlenBits = 128,
                             bool useScalable = false,
                             int64_t lmul = 1,
                             bool fastMathReduce = false) {
  pm.addNestedPass<func::FuncOp>(
      createCoralLinalgVectorizePass(vlenBits, useScalable, lmul));
  pm.addPass(createCanonicalizerPass());

  pm.addNestedPass<func::FuncOp>(vector::createLowerVectorMultiReductionPass(
      vector::VectorMultiReductionLowering::InnerReduction));
  pm.addNestedPass<func::FuncOp>(vector::createLowerVectorMaskPass());
  pm.addNestedPass<func::FuncOp>(createConvertVectorToSCFPass());
  pm.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());

  pm.addPass(createConvertMathToLibmPass());
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createLowerAffinePass());

  pm.addPass(createCoralRV32VectorToLLVMPass(fastMathReduce));
  pm.addPass(createReconcileUnrealizedCastsPass());
}

} // namespace mlir::coral
