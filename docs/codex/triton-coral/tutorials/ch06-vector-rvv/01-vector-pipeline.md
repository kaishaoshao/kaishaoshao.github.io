# 6.1 节：路线 A① — 统一 RV32V 向量化管线与 LLVM 24 两大坑修复 `[已验证]`

> **本节主题**：讲清 CoralNPU 单核 `VLEN=128` / `LMUL` 模型、`Zve32f` 支持 vs trap 红线，并给出修复 LLVM 24 两大坑（`index=32` 描述符冲突、`vector.constant_mask` 折叠报错）后的完整 [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)。

---

## 一、`VLEN / LMUL` 基础与 `Zve32f` 支持矩阵

CoralNPU 是单核 `warp_size = 1`、`VLEN = 128 bit` 的 `Zve32f` 处理器。在 `e32`（`f32`/`i32`）下：

| `LMUL` | 向量寄存器占用 | 单次 `VLMAX` | 典型场景 |
| :---: | :---: | :---: | :--- |
| **`m1`** | 1 个 | `4` lanes | 寄存器极紧张的小算子 |
| **`m2`** | 2 个 | `8` lanes | 常规默认档（`N=256` 较 `m1` **−19.0%**） |
| **`m4`** | 4 个 | `16` lanes | 大块连续逐元素 / 规约（`N=256` 较 `m1` **−26.8%**） |

**CoralNPU 硬件支持 vs 译码期 trap 红线（`flags.bzl` / `RvvDecode.scala`）：**
- **合法常用**：`vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`/`vse16.v`、32-bit 算术与归约、`vfredosum.vs`/`vfredusum.vs`、6.3 节 13 种 Route B 原语、6.4 节 `vlseg2/vsseg2` 与 BF16（`vfncvtbf16`/`vfwcvtbf16`/`vfwmaccbf16`）；
- **硬件 trap（Pass 已拦截）**：浮点头扩宽 **`vfwadd/vfwsub/vfwmul/vfwmacc/vfwnmacc/vfwmsac/vfwnmsac`** 与 **`e64`**（`f64`/`i64` 向量）。

---

## 二、LLVM 24 必踩的两个坑与 `fastMathReduce` 开关

1. **统一 `overrideIndexBitwidth(32)`**：独立 `--convert-vector-to-llvm` 没有 `--index-bitwidth`，混用 `--finalize-memref-to-llvm=index-bitwidth=32` 会残留 `unrealized_conversion_cast (i32 <-> i64)`；必须使用单一共享 `LLVMTypeConverter`。
2. **`Lower1DConstantMaskToArith`**：`canonicalizer` 会把静态尾块 `vector.create_mask(k)` 折叠成 `vector.constant_mask [k]`，而 LLVM 24 的 `populateVectorToLLVMConversionPatterns` 不再直接合法化 1D `vector.constant_mask`（`N=251` 实测抓出）。在此把它展开为 `arith.constant dense<...>`。
3. **`fastMathReduce`**：`false`（默认）强制严格 IEEE-754 **`vfredosum.vs`**；`true` 传入 `reassociateFPReductions=true`，允许发射无序归约 **`vfredusum.vs`**。

---

## 三、完整源码：`RVVVectorizePipeline.cpp`

```cpp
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
```

## 导航

- 上一节：[第 6 章总览（三方案对比与覆盖盘点）](README.md)
- 下一节：[6.2 节：路线 A② — 1D/2D 归约与双累加器循环](02-reduce-loop.md)
- 返回：[全书总目录](../../README.md)
