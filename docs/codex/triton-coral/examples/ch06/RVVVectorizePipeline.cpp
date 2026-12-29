// Coral Ch06: Linalg -> MLIR Vector -> RV32 RVV LLVM IR 向量化与归约降级管线。
// 直接衔接第 5 章 examples/ch05/StandardPipeline.cpp（在 Bufferization 之后、
// ConvertLinalgToLoops 之前执行向量化，保留严格 IEEE-754 归约与统一 32-bit index）。
//
// 关键修复（LLVM 24）：
//   独立 Pass `--convert-vector-to-llvm` 没有 `--index-bitwidth` 参数，默认会用
//   i64 MemRef 描述符，与 `--finalize-memref-to-llvm=index-bitwidth=32` 混用时
//   会残留无法消除的 builtin.unrealized_conversion_cast（i32 <-> i64）导致
//   mlir-translate 失败！
//   因此本文件改用 CoralRV32VectorToLLVMPass，在一个共享 LLVMTypeConverter
//   （overrideIndexBitwidth(32)）下统一调用所有方言的 populate*ToLLVMConversionPatterns。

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
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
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

// 统一使用单一 32-bit index LLVMTypeConverter 一次性降级 Vector / MemRef /
// Arith / Math / Func / CF / UB 到 LLVM Dialect，彻底消除 i32 <-> i64 描述符冲突。
struct CoralRV32VectorToLLVMPass
    : public PassWrapper<CoralRV32VectorToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralRV32VectorToLLVMPass)

  StringRef getArgument() const final { return "coral-rv32-vector-to-llvm"; }
  StringRef getDescription() const final {
    return "Convert Vector/MemRef/Arith/Math/Func/CF/UB to RV32 LLVM dialect with shared 32-bit index";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    // Lower 1D vector.transfer_{read,write} to vector.load/maskedload/store first
    // (populateVectorToLLVMConversionPatterns does not lower transfer ops directly).
    {
      RewritePatternSet transferPatterns(ctx);
      vector::populateVectorTransferLoweringPatterns(transferPatterns, /*maxTransferRank=*/1);
      (void)applyPatternsGreedily(module, std::move(transferPatterns));
    }

    LowerToLLVMOptions options(ctx);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(ctx, options);

    RewritePatternSet patterns(ctx);
    // 禁用浮点归约重结合以严格遵守 IEEE-754；强制 32-bit 向量索引适配 RV32。
    populateVectorToLLVMConversionPatterns(
        converter, patterns,
        /*reassociateFPReductions=*/false,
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
                                                     bool useScalable = false) {
  return std::make_unique<CoralLinalgVectorizePass>(vlenBits, useScalable);
}

std::unique_ptr<Pass> createCoralRV32VectorToLLVMPass() {
  return std::make_unique<CoralRV32VectorToLLVMPass>();
}

// 第 6 章完整结构化向量化降级管线（替换第 5 章的 addCoralStandardLLVM）：
// Linalg -> Vector -> (MultiReduction + Mask 降级) -> VectorToSCF -> 统一 32-bit LLVM IR。
// 若工程中同时链接 CoralReduceToRvvPass.cpp，可在第 1 步之前插入：
//   pm.addNestedPass<func::FuncOp>(createCoralReduceToRvvPass(vlenBits, /*lmul=*/2));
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

  // 3. 将带步长/掩码的 vector.transfer_{read,write} 拆成带边界保护的 SCF 循环或标量读写。
  pm.addNestedPass<func::FuncOp>(createConvertVectorToSCFPass());

  // 4. 未被向量化的剩余 Linalg Op（如复杂二维变长操作）回退到循环降级。
  pm.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());

  // 5. 超越数学函数先收口到 C99 libm（与第 8 章 libcoral_math.a 对齐），再降 SCF/Affine。
  pm.addPass(createConvertMathToLibmPass());
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createLowerAffinePass());

  // 6. 使用共享 32-bit index 的单一 LLVMTypeConverter 一次收口所有方言。
  pm.addPass(createCoralRV32VectorToLLVMPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
}

} // namespace mlir::coral
