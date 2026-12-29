# 6.1 节：路线 A① — 统一 RV32V 向量化管线与 LLVM 24 两大坑修复 `[已验证]`

> **本节主题**：讲清为什么 Triton 的 GPU `BLOCK` 概念到了 CoralNPU 单核上要变成 **`VLEN` / `LMUL` / `vl`**，逐阶段拆解 `addCoralVectorToRVVLLVM()` 的降级顺序，以及我们在 LLVM 24 上实际踩中并修掉的两个致命报错。完整代码见文末 [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)。

---

## 一、心智模型：GPU 的 Warp vs CoralNPU 的 `VLEN / LMUL`

在 GPU 上，你写 `BLOCK = 64`，Triton 会把 64 个元素分给一个或多个 warp（几十条线程同时执行同一条标量指令）。但在 **CoralNPU 单核（`warp_size = 1`、`VLEN = 128 bit`、`Zve32f`）** 上**没有多线程 warp**，硬件并行度来自一条向量指令一次处理 `VLMAX` 个元素：

$$
\mathrm{VLMAX} = \frac{\mathrm{VLEN}}{\mathrm{SEW}} \times \mathrm{LMUL}
$$

以最常用的单精度 `f32` 或 `i32`（`SEW = 32`）为例，`VLEN = 128` 意味着**单个向量寄存器（`LMUL=1`）只能装 4 个元素**。RVV 允许把相邻 2 个或 4 个向量寄存器绑成一组（`LMUL=2` 或 `m4`），让一条指令吞下 8 个或 16 个元素：

| `LMUL` | 向量寄存器占用 | 单次 `VLMAX`（`e32`） | 何时选用 |
| :---: | :---: | :---: | :--- |
| **`m1`** | 1 个（如 `v8`） | `4` lanes | 循环体里 live 变量极多、寄存器紧张时 |
| **`m2`** | 2 个（如 `v8–v9`） | `8` lanes | **默认推荐档**：寄存器富余，且 `N=256` 较 `m1` **−19.0%** |
| **`m4`** | 4 个（如 `v8–v11`） | `16` lanes | 简单连续逐元素/规约算子（`N=256` 较 `m1` **−26.8%**） |

> **为什么不能无限加大 `LMUL`（比如 `m8`）？**
> 硬件一共只有 32 个向量寄存器（`v0–v31`）。一旦寄存器组太大、再加上 `numAcc=2` 多累加器和 `mask`，LLVM 会把中间向量寄存器 **spill 到栈上**；而 CoralNPU 只有 **32 KiB DTCM**，栈访存反而会让周期暴涨。所以实际调优一般停在 `m2` 或 `m4`。

---

## 二、CoralNPU `Zve32f` 支持 vs 译码期 trap 红线

`RVVVectorizePipeline.cpp` 在向量化之前必须检查元素位宽（`computeVectorLanes()`）：

- **硬件合法且常用**：`vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`/`vse16.v`、所有 ≤32-bit 的整型/单精度算术与归约（含 `vfredosum.vs` / `vfredusum.vs`）、6.3 节的 13 种 Route B 原语、6.4 节的 `vlseg2/vsseg2` 与 BF16 扩展指令（`vfncvtbf16` / `vfwcvtbf16` / `vfwmaccbf16`）。
- **硬件不支持（`RvvDecode.scala` 会直接触发非法指令 trap）**：
  - 浮点头扩宽指令：**`vfwadd` / `vfwsub` / `vfwmul` / `vfwmacc` / `vfwnmacc` / `vfwmsac` / `vfwnmsac`**（注意：`BF16 → FP32` 的 `vfwcvtbf16`/`vfwmaccbf16` 属于合法的 `Zvfbf*` 扩展，不在这个 trap 名单里）；
  - 64-bit 向量元素：**`e64`**（如 `f64` / `i64`）。
- 当 `elemBits > 32` 时，`computeVectorLanes()` 直接返回 `0`，Pass 跳过该 `linalg` 算子，留给后面的 `ConvertLinalgToLoopsPass` 生成标量代码兜底——**宁可慢，绝不让硬件 trap**。

---

## 三、降级流水线的 6 个阶段（为什么必须按这个顺序？）

`addCoralVectorToRVVLLVM()` 接在第 5 章 `Bufferization` 之后，步骤顺序非常讲究：

1. **`CoralLinalgVectorizePass` + `Canonicalizer`**：趁着 `linalg.generic` 还保留着完整的并行/归约维度语义，先按 `(VLEN, LMUL, scalable)` 向量化到 MLIR `vector` 方言。失败的复杂算子静默保留，后面还有标量兜底。
2. **`LowerVectorMultiReduction` + `LowerVectorMask`**：高维归约必须先拍平成 1D `vector.reduction`，显式 `vector.mask` 也必须先展开，否则后面的 `VectorToSCF` 不认。
3. **`ConvertVectorToSCFPass`**：把高维或带复杂步长的 `vector.transfer_{read,write}` 拆解成 1D 向量操作或带边界保护的 SCF 循环。
4. **`ConvertLinalgToLoopsPass`**：把第 1 步没能向量化的剩余 `linalg` Op（例如 `e64`、动态变长复杂二维 Op）降成普通 `scf.for` 标量循环。
5. **`ConvertMathToLibm` → `SCFToControlFlow` → `ExpandStridedMetadata` → `LowerAffine`**：超越函数先收口到 C99 `libm`（对齐第 8 章 `libcoral_math.a`），再把所有控制流和 `affine` 铺平，准备一次性进入 LLVM Dialect。
6. **`CoralRV32VectorToLLVMPass` + `ReconcileUnrealizedCasts`**：在**同一个 32-bit `LLVMTypeConverter`** 下一次性把剩余 7 个方言全部收口到 `LLVM`。

---

## 四、LLVM 24 实测踩中的两个坑 & `fastMathReduce` 开关

### 坑 1：`i32 <-> i64` MemRef 描述符冲突
LLVM 24 中，独立的 `--convert-vector-to-llvm` Pass **没有 `--index-bitwidth` 参数**，它默认按 64-bit `index` 构造 MemRef 描述符。一旦你和 `--finalize-memref-to-llvm=index-bitwidth=32` 混用，IR 里就会残留消除不掉的 `builtin.unrealized_conversion_cast (i32 <-> i64)`，导致 `mlir-translate` 直接报错。

**解法**：放弃串联独立 Pass，改为在 `CoralRV32VectorToLLVMPass` 中手工创建一个共享的 `LLVMTypeConverter` 并调用 `options.overrideIndexBitwidth(32)`，然后把 `Vector / MemRef / Arith / Math / Func / CF / UB` 七组 pattern 一次性喂给 `applyFullConversion`。

### 坑 2：折叠后的 1D `vector.constant_mask` 合法化失败（`N=251` 实测抓出）
当归约长度不是 `lanes` 的整数倍（例如 `N=251`、`lanes=8`，尾块剩 `3` 个元素）时，`CoralReduceToRvvPass` 发出 `vector.create_mask(3)`。随后的 `canonicalizer` 会非常积极地把它折叠成常量形式：

```mlir
// canonicalizer 折叠后：
%44 = "vector.constant_mask"() <{mask_dim_sizes = array<i64: 3>}> : () -> vector<8xi1>
```

但 LLVM 24 的 `populateVectorToLLVMConversionPatterns` **不再直接处理 1D `vector.constant_mask`**，会直接报 `failed to legalize operation 'vector.constant_mask'`。

**解法**：加一个 15 行的 `Lower1DConstantMaskToArith` 重写模式，在转 LLVM 之前把它展开为普通的 `arith.constant dense<[1, 1, 1, 0, 0, 0, 0, 0]> : vector<8xi1>`，彻底根除。

### 性能开关：`fastMathReduce`（`vfredosum.vs` vs `vfredusum.vs`）
浮点加法不满足结合律。所以 `populateVectorToLLVMConversionPatterns` 的 `reassociateFPReductions` 参数决定了生成哪条 RVV 指令：
- **`fastMathReduce = false`（默认，严格 IEEE-754）** → 生成 **`vfredosum.vs`**（按顺序串行累加，结果完全可复现，适合精度门禁）；
- **`fastMathReduce = true`（快数学）** → 生成 **`vfredusum.vs`**（允许硬件做树状无序并行归约，适合推理中的 `softmax` / `layernorm`）。

---

## 五、完整源码：`RVVVectorizePipeline.cpp`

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
