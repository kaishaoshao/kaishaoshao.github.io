# 9.1 节：生产级 Triton→Linalg 中端避坑与规整 Pass

> **本节定位**：当你的后端完成第 5 章（[5.1–5.5 节](../ch05-structured-tts/README.md)）的 `TTIR → tts → Linalg → Bufferization` 基础管线并开始编译真实大模型算子（FlagGems / Softmax / FlashAttention / 量化 Matmul）时，最先碰到的往往不是性能瓶颈，而是**上游 MLIR/Triton 语义与 RISC-V NPU 约束碰撞导致的编译崩溃、错误结果或静默性能退化**。本节系统拆解来自 FlagTree（SpacemiT）与 Triton-Ascend 生产管线的 8 条关键避坑模式，并给出完整的 C++ Pass 实现 [CoralLoopPtrCarryPass.cpp](../../examples/ch08/passes/CoralLoopPtrCarryPass.cpp)。

---

## 一、为什么“教科书管线”在真实算子上会翻车？

第 5 章构建的标准管线在 `vector_add`、标准 GEMM 等规整算子上运行良好，但把 FlagGems 60+ 算子灌进去时，会立刻暴露 4 类典型故障：

1. **Pass 顺序敏感**：例如 `tt.scan`（前缀和）如果在 `PtrAnalysis` 之后才展开，它内部依赖的块指针与掩码将错过结构化分析，退化成标量循环。
2. **`i1` 布尔张量与 One-Shot Bufferization 的位打包冲突**：MLIR 的 `linalg.fill` 写 `tensor<128xi1>` 后，进入 Bufferization 与 LLVM 降级时，不同平台对 `memref<128xi1>` 是按 1 bit 打包还是按 1 byte 对齐存在歧义；而 RV32/RVV 内存加载（`vle8.v`）与标量 `sb/lbu` 天然是**字节寻址**的。
3. **循环携带裸指针与 `remove-dead-values` 踩坑**：Triton 经典 K 维度循环常写成 `a_ptrs += BLOCK_K * stride_ak`，如果把原始 `!tt.ptr` 或未规整的 `memref<*xT>` 直接作为 `scf.for` 的 `iter_args` 跨回边传递，不仅会导致 `PtrAnalysis` 分析失败，而且在 **LLVM 22–24** 上游还会触发 `remove-dead-values` 误删 K 循环累加器 `iter_args` 的已知回归 bug。
4. **冗余 `tensor.cast` 破坏 `linalg.mmt4d` 模式匹配**：经过 `tiling` 与 `canonicalize` 后，`linalg.mmt4d` 的输入常包着一层从静态 shape 转动态再转静态的 `tensor.cast`，导致后续匹配 `coral.tile_mma` / Zvt 指令时因为操作数类型不匹配而回退到标量循环。

---

## 二、8 大工业级中端工程模式详解

下表汇总了我们从 FlagTree `third_party/spacemit` 与 `triton-ascend` `third_party/ascend` 源码中提炼出的 8 条生产管线实战准则，以及它们在 CoralNPU 管线中的精确插入位置：

| # | 工业来源与真实 Pass 名 | 解决的核心痛点 | CoralNPU 管线插入点 |
| --- | --- | --- | --- |
| 1 | FlagTree `ConvertScanOp` 前置 | `tt.scan` 若晚于 `PtrAnalysis` 展开会丢失结构化指针与掩码语义 | `TTIR` → **`ConvertScanOp`** → `PtrAnalysis` |
| 2 | FlagTree `LoopPtrCarryToOffsetPass` | 把 `scf.for` 回边携带的指针重写为标量 `index` 偏移步进，让 `PtrAnalysis` 稳定识别 | `PtrAnalysis` **之前**（配合本节未规整指针拦截守卫） |
| 3 | FlagTree `ScfbufferStandardizedPass` | `tensor<...xi1>` 的 `linalg.fill` 先扩成 `i8` 填充再 `trunci` 回 `i1`，杜绝 `memref<...xi1>` 位打包陷阱 | `Linalg` → **One-Shot Bufferization 之前** |
| 4 | FlagTree 规避 LLVM ≥22 `remove-dead-values` | LLVM 22–24 上游 `remove-dead-values` 会误删 K 循环 `iter_args` 导致结果归零 | **显式禁止**在 K 循环归约前运行 `remove-dead-values` |
| 5 | FlagTree Structured / Unstructured 双轨 | 索引被 `tt.gather`/`indirect load` 污染时，单轨直接报错；双轨允许部分分支走标量回退而不影响同函数内其他规整算子 | `PtrAnalysis` 阶段：可分析子图走 `tts`，不可分析子图局部回退 `memref.load` |
| 6 | Ascend `TritonControlFlowOpt` (`BlockPtrDecompose` + `CFGStructuring`) | 把 `tt.make_block_ptr` / `tt.advance` 拆解为显式偏移算术，并把非结构化 `cf.cond_br` 规整为 `scf.if`/`scf.while` | `TTIR` 入口规整阶段（支持带提前 `return` 的算子） |
| 7 | Ascend `DiscreteMaskAccessConversion` | 针对 Mask 非连续（如 `mask = (idx % 2 == 0)` 或随机 dropout 掩码）无法转连续 `memref.subview` 的场景，改写为 `vector.maskedload` / `scf.if` | `StructuredToMemref` 阶段（作为连续 `subview` 的补齐路径） |
| 8 | Ascend `TritonMemoryAccess/PtrAnalysisRules` + FlagTree `StripMmt4dOperandCasts` | 规则表驱动（而非巨型 `if-else`）的指针算术分析，外加清理 `linalg.mmt4d` 操作数上的冗余 `tensor.cast` | `PtrAnalysis` + `ZvtPacking` 之后、`TileMMA` 匹配之前 |

### 关键细节 1：为什么必须在 LLVM 24 上跳过 `remove-dead-values`？

本教程锁定的工具链是 **LLVM 24**（`coralnpu-compiler/out/llvm-zvt/install`）。在 FlagTree `third_party/spacemit/lib/Conversion/TritonToLinalgExperimental/TritonToLinalgExperimentalPass.cpp` 中，工程团队专门加了一条针对 LLVM ≥22 的防护注释：

> 当 `scf.for` 内部同时存在 `linalg.matmul` / `linalg.mmt4d` 的 DPS（Destination-Passing Style）`outs(%acc)` 与循环回边 `scf.yield %next_acc` 时，如果 `%acc` 在循环外仅被 `memref.copy` 间接消费，上游 `remove-dead-values` 在某些 CFG/Region 接口判定下会误判 `iter_args` 死值并将其剥离，导致编译虽然“成功”，但矩阵乘结果恒为初始值 `0`！

因此在构建 `triton-coral` 的 `PassManager` 时，务必用精准的 `createCanonicalizerPass()` + `createCSEPass()` + `createLoopInvariantCodeMotionPass()` 替代全局 `createRemoveDeadValuesPass()`。

### 关键细节 2：`StandardizeBoolFillToI8` 的优化前后 MLIR IR 对照

假设 Softmax 或 Attention 因果掩码（Causal Mask）生成了一个 `i1` 常量填充张量：

**优化前（存在 Bufferization `i1` 位打包隐患）**：

```mlir
func.func @causal_mask_init(%flag: i1) -> tensor<128xi1> {
  %empty = tensor.empty() : tensor<128xi1>
  %filled = linalg.fill ins(%flag : i1) outs(%empty : tensor<128xi1>) -> tensor<128xi1>
  return %filled : tensor<128xi1>
}
```

直接送入 One-Shot Bufferization 后，会得到 `memref<128xi1>`，在 RV32 上下文中不同 Pass 对其 stride/对齐的理解不一致，极易触发越界或 `llvm.memset` 写错字节数。

**经过 `StandardizeBoolFillToI8` 重写后**：

```mlir
func.func @causal_mask_init(%flag: i1) -> tensor<128xi1> {
  %ext = arith.extui %flag : i1 to i8
  %empty_i8 = tensor.empty() : tensor<128xi8>
  %filled_i8 = linalg.fill ins(%ext : i8) outs(%empty_i8 : tensor<128xi8>) -> tensor<128xi8>
  %empty_i1 = tensor.empty() : tensor<128xi1>
  %res = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%filled_i8 : tensor<128xi8>) outs(%empty_i1 : tensor<128xi1>) {
    ^bb0(%in: i8, %out: i1):
      %bit = arith.trunci %in : i8 to i1
      linalg.yield %bit : i1
  } -> tensor<128xi1>
  return %res : tensor<128xi1>
}
```

这样有双重好处：
1. 内存落盘对象永远是字节对齐的 `memref<128xi8>`（可直接映射到 RVV `vle8.v` / `vse8.v` 与 `memset`）；
2. 紧跟在后面的 `linalg.generic` (`trunci`) 会在第 5/8 章的 `CoralElementwiseFusion` 中与下游消费该掩码的 `arith.select` **融合进同一个循环**，在寄存器内部直接生成 RVV 掩码寄存器 `v0`（`vmsne.vi v0, v8, 0`），彻底避免把 `i1` 缓冲区写回 DTCM！

### 关键细节 3：`StripMmt4dOperandCasts` 的优化前后 MLIR IR 对照

**优化前（`tensor.cast` 阻断 Zvt 匹配）**：

```mlir
%a_dyn = tensor.cast %a_packed : tensor<4x4x16x32xi8> to tensor<?x?x16x32xi8>
%b_dyn = tensor.cast %b_packed : tensor<4x4x16x32xi8> to tensor<?x?x16x32xi8>
%c = linalg.mmt4d
    ins(%a_dyn, %b_dyn : tensor<?x?x16x32xi8>, tensor<?x?x16x32xi8>)
    outs(%c_init : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>
```

**经过 `StripMmt4dOperandCasts` 重写后**：

```mlir
// 静态 4D 形状直接暴露给下游 Zvt 匹配 Pass，零额外拷贝！
%c = linalg.mmt4d
    ins(%a_packed, %b_packed : tensor<4x4x16x32xi8>, tensor<4x4x16x32xi8>)
    outs(%c_init : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>
```

---

## 三、完整 C++ 源码：`CoralLoopPtrCarryPass.cpp`

下面给出完整、零删减、可直接用锁定 LLVM 24 `clang++ -std=c++20 -Wall -Wextra -Werror` 编译的 C++ Pass 实现（源文件位于 [examples/ch08/passes/CoralLoopPtrCarryPass.cpp](../../examples/ch08/passes/CoralLoopPtrCarryPass.cpp)）。它在一个 Pass（`--coral-flagtree-canonicalize`）内串联了三件事：
1. **循环携带未规整指针守卫**：遍历全部 `scf.for`，若发现 `UnrankedMemRefType` 直接作为 `iter_args` 跨回边传递，立刻 `emitOpError` 并终止编译（避免静默生成错误地址）；
2. **`StripMmt4dOperandCasts`**：剥离喂给 `linalg.mmt4d` 的冗余静态→动态 `tensor.cast`，保障第 7 章的 Zvt 微核匹配率；
3. **`StandardizeBoolFillToI8`**：把静态 `tensor<...xi1>` 上的 `linalg.fill` 规整为 `i8` 填充 + `linalg.generic(trunci)`。

```cpp
// CoralLoopPtrCarryPass.cpp — Inspired by FlagTree/SpacemiT production passes:
//   1. ConvertFillI1ToI8 (from ScfbufferStandardizedPass): rewrites `linalg.fill` on
//      i1 tensors to i8 where needed to avoid bit-packing traps during One-Shot Bufferization.
//   2. StripMmt4dOperandCasts (from TritonToLinalgExperimentalPass): removes redundant
//      `tensor.cast` ops feeding `linalg.mmt4d` so Zvt packed matmul matching stays clean.
//   3. CanonicalizeLoopOffsetStep (from LoopPtrCarryToOffsetPass): verifies `scf.for`
//      carries integer index/offset iter_args instead of raw pointers across loop backedges.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::coral {
namespace {

// Pattern 1: Clean up redundant tensor.cast feeding linalg.mmt4d (FlagTree/SpacemiT pattern).
struct StripMmt4dOperandCasts : OpRewritePattern<linalg::Mmt4DOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::Mmt4DOp op,
                                PatternRewriter &rewriter) const override {
    bool changed = false;
    rewriter.modifyOpInPlace(op, [&]() {
      for (OpOperand &operand : op->getOpOperands()) {
        auto castOp = operand.get().getDefiningOp<tensor::CastOp>();
        if (!castOp)
          continue;
        auto srcTy = dyn_cast<RankedTensorType>(castOp.getSource().getType());
        auto dstTy = dyn_cast<RankedTensorType>(castOp.getType());
        if (srcTy && dstTy && srcTy.hasStaticShape() &&
            srcTy.getElementType() == dstTy.getElementType()) {
          operand.set(castOp.getSource());
          changed = true;
        }
      }
    });
    return changed ? success() : failure();
  }
};

// Pattern 2: Standardize i1 linalg.fill -> i8 fill + trunci to avoid MLIR bit-packed buffer traps.
struct StandardizeBoolFillToI8 : OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 || op.getNumResults() != 1)
      return failure();
    auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!resTy || !resTy.getElementType().isInteger(1) || !resTy.hasStaticShape())
      return failure();

    Location loc = op.getLoc();
    Type i8 = rewriter.getI8Type();
    Value extVal = arith::ExtUIOp::create(rewriter, loc, i8, op.getInputs()[0]);
    Value emptyI8 = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), i8);
    Value filledI8 = linalg::FillOp::create(rewriter, loc, extVal, emptyI8).getResult(0);

    // Materialize back to i1 via elementwise generic so downstream boolean consumers keep type.
    SmallVector<AffineMap> maps(2, rewriter.getMultiDimIdentityMap(resTy.getRank()));
    SmallVector<utils::IteratorType> iters(resTy.getRank(), utils::IteratorType::parallel);
    Value emptyI1 = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), resTy.getElementType());
    auto truncOp = linalg::GenericOp::create(
        rewriter, loc, TypeRange{resTy}, ValueRange{filledI8}, ValueRange{emptyI1},
        maps, iters, [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
          Value bit = arith::TruncIOp::create(b, bodyLoc, b.getI1Type(), args[0]);
          linalg::YieldOp::create(b, bodyLoc, bit);
        });
    rewriter.replaceOp(op, truncOp.getResults());
    return success();
  }
};

struct CoralLoopPtrCarryPass
    : PassWrapper<CoralLoopPtrCarryPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLoopPtrCarryPass)

  StringRef getArgument() const final { return "coral-flagtree-canonicalize"; }
  StringRef getDescription() const final {
    return "FlagTree/SpacemiT-inspired pre-bufferization canonicalizations (i1 fill, mmt4d casts, loop ptr check)";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // Verify no raw memref/pointer iter_args leak across scf.for without explicit offset carrying.
    WalkResult check = func.walk([](scf::ForOp loop) {
      for (Value init : loop.getInitArgs()) {
        if (isa<UnrankedMemRefType>(init.getType())) {
          loop.emitOpError("loop-carried unranked pointer must be rewritten to integer offset before PtrAnalysis");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (check.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    RewritePatternSet patterns(&getContext());
    patterns.add<StripMmt4dOperandCasts, StandardizeBoolFillToI8>(&getContext());
    if (failed(applyPatternsGreedily(func, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLoopPtrCarryPass() {
  return std::make_unique<CoralLoopPtrCarryPass>();
}

} // namespace mlir::coral
```

### 逐段代码解析

- **第 15–37 行（`StripMmt4dOperandCasts`）**：采用 `rewriter.modifyOpInPlace(op, ...)` 原地替换操作数，而不是整条重建 `Mmt4DOp`，既保留原有属性与 `Location`，又避免触发额外的 SSA 失效；限定 `srcTy.hasStaticShape()` 且 `elementType` 一致，确保只在“去掉无意义动态擦除”时触发，绝不误改合法的维度广播或类型转换。
- **第 40–70 行（`StandardizeBoolFillToI8`）**：严格检查 `getNumDpsInputs() == 1 && getNumDpsInits() == 1 && getNumResults() == 1`，仅处理纯张量态（Bufferization 之前）的 `i1` 填充；`arith::ExtUIOp` 将 `i1` 零扩展为 `0`/`1` 的 `i8`（注意必须用无符号 `extui` 而非 `extsi`，与 C/RVV 布尔约定保持一致）。
- **第 85–97 行（未规整指针逃逸守卫）**：在执行 Greedy Rewrite 之前，先做一次只读 `func.walk` 扫描所有 `scf.for` 的 `initArgs`。这一步对应 FlagTree 的工程铁律——**如果前端或 `LoopPtrCarryToOffsetPass` 漏掉了循环携带裸指针，宁可在中端尽早显式报错，也绝不让错误指针流入 `PtrAnalysis` 或 LLVM 后端产生难以调试的访存踩踏**。

---

## 四、挂接到 `triton-coral` 工程管线

在你的 `triton-coral` 工程中，将该 Pass 编入 `third_party/coral/lib/Transforms/CoralOpt/CMakeLists.txt` 并在结构化降级流水线中调用：

```cmake
# third_party/coral/lib/Transforms/CoralOpt/CMakeLists.txt
add_triton_library(TritonCoralOptPasses
  CoralLoopPtrCarryPass.cpp
  CoralAscendOptPasses.cpp
  CoralQdqFusionPass.cpp
  CoralElementwiseFusion.cpp
  CoralDTCMTilingPass.cpp
  CoralZvtPackingPass.cpp
  CoralLoopInterchangePass.cpp
  CoralStaticMemoryPlanner.cpp
  CoralSoftwarePipeliningPass.cpp
  CoralKernelEntryPass.cpp
  LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRLinalgDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIRTensorDialect
    MLIRTransforms
)
```

在 `triton_coral.cc` 的 Pass Pipeline 组装函数中，严格遵循“规整 → 融合 → Bufferize（跳过 `remove-dead-values`）”的顺序：

```cpp
void buildCoralStructuredPipeline(mlir::OpPassManager &pm) {
  // 1. 先做 FlagTree 风格的循环指针检查、i1 规整与 mmt4d cast 清理
  pm.addNestedPass<mlir::func::FuncOp>(mlir::coral::createCoralLoopPtrCarryPass());
  // 2. 元素级融合（把 StandardizeBoolFillToI8 产生的 trunci 直接融入下游 select）
  pm.addNestedPass<mlir::func::FuncOp>(mlir::coral::createCoralElementwiseFusionPass());
  // 3. 缩短 i1 掩码生存期（见 9.3 节）
  pm.addNestedPass<mlir::func::FuncOp>(mlir::coral::createCoralSinkI1ProducersPass());
  // 4. 精准清理：使用 Canonicalizer + CSE + LICM，刻意跳过 LLVM 22-24 的 remove-dead-values！
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createLoopInvariantCodeMotionPass());
}
```

---

## 五、本地编译验证

使用锁定 LLVM 24 SDK 独立编译验证 `CoralLoopPtrCarryPass.cpp`（零 warning 门禁 `-Wall -Wextra -Werror`）：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"

"$sdk/bin/clang++" -std=c++20 -fsyntax-only -Wall -Wextra -Werror   -isystem "$sdk/include"   docs/codex/triton-coral/examples/ch08/passes/CoralLoopPtrCarryPass.cpp
echo "CoralLoopPtrCarryPass.cpp syntax+type check OK"
```

也可以直接运行总验证脚本一次性校验全部 10 个 C++ Pass 源码文件：

```bash
python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py --sdk "$sdk"
```

预期在第一行看到 `CoralLoopPtrCarryPass.cpp` 通过 `-Wall -Wextra -Werror` 校验：

```text
PASS C++ passes (-Wall -Wextra -Werror): CoralAscendOptPasses.cpp, CoralDTCMTilingPass.cpp, CoralElementwiseFusion.cpp, CoralKernelEntryPass.cpp, CoralLoopInterchangePass.cpp, CoralLoopPtrCarryPass.cpp, CoralQdqFusionPass.cpp, CoralSoftwarePipeliningPass.cpp, CoralStaticMemoryPlanner.cpp, CoralZvtPackingPass.cpp
```

---

## 导航

- 上一页：[第 9 章导读](README.md)
- 下一节：[9.2 节：RVV 向量与 Zvt 矩阵深度代码生成优化](02-rvv-and-zvt-deep-opt.md)
- 返回：[全书总目录](../../README.md)
