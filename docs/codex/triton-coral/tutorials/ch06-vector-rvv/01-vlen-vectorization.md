# 6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级 `[已验证]`

> **本节解决什么问题**：把第 5 章 `Bufferization` 产出的 `linalg.generic` 与 `1D / 2D` 最内层轴 `linalg.reduce`，通过 **MLIR `vector` 方言 → LLVM 后端（路线 A）** 高效降级为标准的 **CoralNPU `RV32IMF_Zve32f`（`VLEN=128`）** 机器码，并彻底修掉 LLVM 24 的两个致命坑（`i32 <-> i64` MemRef 描述符冲突与折叠后的 `vector.constant_mask` 合法化失败）。

---

## 一、核心原理：从 GPU Warp 到单核 RVV `VLEN / LMUL / numAcc`

CoralNPU 是单核 `warp_size = 1`、`VLEN = 128 bit` 的 `Zve32f` 处理器，没有 SIMT warp。在 `f32`/`i32`（`SEW = 32`）下：

| `LMUL` | 寄存器组占用 | 单次 `VLMAX`（`e32`） | 适合场景 |
| :---: | :---: | :---: | :--- |
| **`m1`** | 1 个向量寄存器 | `4` lanes | 寄存器极紧张的小算子 |
| **`m2`** | 2 个向量寄存器 | `8` lanes | 常规逐元素与归约默认档（`N=256` 较 `m1` **−19.0%**） |
| **`m4`** | 4 个向量寄存器 | `16` lanes | 大块连续逐元素 / 规约（`N=256` 较 `m1` **−26.8%**） |

**为什么不要在循环内频繁做水平归约（`vfred*.vs`）？**
- 正确姿势是 **`LMUL=2/4` 循环内纵向向量累加（`vfadd.vv`/`vadd.vv`）+ 可选双累加器 `numAcc=2` 隐藏 RAW 依赖延迟 + 循环外唯一 1 次横向归约（`vfred*.vs`/`vred*.vs`）**。
- 当 `dimN` 静态整除 `lanes` 时直接发射无掩码 `vector.load`；非整除尾块（如 `N=251`）用 `vector.create_mask + vector.maskedload` 填充单位元（`AddF` 必须用 IEEE-754 **`-0.0`**）。

---

## 二、CoralNPU `Zve32f` 支持 vs 非法 RVV 指令矩阵

`CoralLinalgVectorizePass` 与 `CoralReduceToRvvPass` 均内置 **`elemBits > 32` 拦截护栏**（对应 `flags.bzl` / `RvvDecode.scala`）：

| 类别 | 指令 | 状态 | 备注 |
| :--- | :--- | :--- | :--- |
| 基础访存与配置 | `vsetvli` / `vsetivli`、`vle32.v` / `vse32.v`、`vse16.v` | `[已验证]` | 路线 A/B 均已 Live RTL 执行 |
| 单精度/整型算术 | `vfadd.vv`、`vadd.vv`/`vadd.vx`、`vfmacc.vf` 等 | `[已验证]` | 32-bit `Zve32f` 全速执行 |
| 归约 | `vfredosum.vs`、`vfredusum.vs`、`vfredmax.vs`、`vfredmin.vs`、`vredsum.vs`、`vredmax.vs`、`vredmin.vs` | `[已验证]` | `fastMathReduce` 控制 `osum`/`usum` |
| 特色向量指令 | `vslideup.vi`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx` | `[已验证]` | 由 6.2 节 **路线 B** 直接生成 |
| 浮点扩宽 | `vfwadd` / `vfwsub` / `vfwmul` / `vfwmacc` / `vfwnmacc` / `vfwmsac` / `vfwnmsac` | **硬件 trap** | `RvvDecode.scala` 译码期判非法 |
| 64-bit 元素 | `e64`（`f64` / `i64` 向量） | **硬件 trap** | 本章 pass 已自动跳过并回退标量 |

---

## 三、完整源码 1：`CoralReduceToRvvPass.cpp`（1D/2D + `LMUL` + `numAcc=2`）

落盘位置：[examples/ch06/CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp)（已编入 `compiler-1` 的 `libtriton.so`，且通过本地 LLVM 24 `-Wall -Wextra -Werror`）。以下为 **100% 完整代码**：

```cpp
// CoralReduceToRvvPass.cpp — Ch06 路线 A（MLIR Vector -> LLVM）：
// 将 1D / 2D 最内层轴上的 `linalg.reduce`
// （sum/min/max/umin/umax/and/or/xor/fadd/fmin/fmax）按目标 RVV VLEN、LMUL 与
// 多累加器展开因子 `numAcc` 切分为：
//   1) 向量寄存器常驻纵向累加主循环（`scf.for` + `vector.load`/`maskedload` +
//      `numAcc` 路独立向量累加器，隐藏 `vfadd.vv`/`vadd.vv` RAW 流水线延迟）；
//   2) 循环外合并累加器后，仅执行 1 次横向归约（`vector.reduction` -> `vred*`/`vfred*`）。
//
// 关键工程守卫（CoralNPU RV32IMF_Zve32f / VLEN=128）：
//   - 拦截 `elemBits > 32`（`e64` 在 `RvvDecode.scala` 会触发非法指令 trap）；
//   - `AddF` 单位元使用 IEEE-754 正确的 `-0.0`（而非 `+0.0`）；
//   - `detectReduceKind()` 严格校验 combine Op 操作数为 `(arg0, arg1)` 并喂给 `linalg.yield`。
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

enum class CoralRedKind {
  None,
  AddI,
  AddF,
  MinSI,
  MaxSI,
  MinUI,
  MaxUI,
  AndI,
  OrI,
  XorI,
  MinF,
  MaxF,
};

static int64_t sanitizeLmul(int64_t lmul) {
  if (lmul >= 4)
    return 4;
  if (lmul >= 2)
    return 2;
  return 1;
}

static int64_t sanitizeNumAcc(int64_t numAcc) {
  return numAcc >= 2 ? 2 : 1;
}

static CoralRedKind detectReduceKind(linalg::ReduceOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return CoralRedKind::None;
  auto inTy = dyn_cast<MemRefType>(op.getInputs()[0].getType());
  auto outTy = dyn_cast<MemRefType>(op.getInits()[0].getType());
  if (!inTy || !outTy)
    return CoralRedKind::None;
  // 支持 1D (dim=0 -> 0D) 与 2D 最内层轴 (dim=1 -> 1D)。
  if (op.getDimensions().size() != 1)
    return CoralRedKind::None;
  int64_t redDim = op.getDimensions()[0];
  if (!((inTy.getRank() == 1 && outTy.getRank() == 0 && redDim == 0) ||
        (inTy.getRank() == 2 && outTy.getRank() == 1 && redDim == 1)))
    return CoralRedKind::None;

  Block *body = op.getBody();
  if (!body || body->getNumArguments() != 2 || body->getOperations().size() != 2)
    return CoralRedKind::None;

  Operation &comb = body->front();
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1 || comb.getNumOperands() != 2 ||
      comb.getNumResults() != 1 || yield.getOperand(0) != comb.getResult(0))
    return CoralRedKind::None;

  Value a0 = body->getArgument(0);
  Value a1 = body->getArgument(1);
  Value lhs = comb.getOperand(0);
  Value rhs = comb.getOperand(1);
  if (!((lhs == a0 && rhs == a1) || (lhs == a1 && rhs == a0)))
    return CoralRedKind::None;

  if (isa<arith::AddIOp>(comb))
    return CoralRedKind::AddI;
  if (isa<arith::AddFOp>(comb))
    return CoralRedKind::AddF;
  if (isa<arith::MinSIOp>(comb))
    return CoralRedKind::MinSI;
  if (isa<arith::MaxSIOp>(comb))
    return CoralRedKind::MaxSI;
  if (isa<arith::MinUIOp>(comb))
    return CoralRedKind::MinUI;
  if (isa<arith::MaxUIOp>(comb))
    return CoralRedKind::MaxUI;
  if (isa<arith::AndIOp>(comb))
    return CoralRedKind::AndI;
  if (isa<arith::OrIOp>(comb))
    return CoralRedKind::OrI;
  if (isa<arith::XOrIOp>(comb))
    return CoralRedKind::XorI;
  if (isa<arith::MinimumFOp>(comb))
    return CoralRedKind::MinF;
  if (isa<arith::MaximumFOp>(comb))
    return CoralRedKind::MaxF;
  return CoralRedKind::None;
}

static TypedAttr makeNeutralAttr(OpBuilder &b, Type elemTy, CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
  case CoralRedKind::OrI:
  case CoralRedKind::XorI:
  case CoralRedKind::MaxUI:
    return b.getIntegerAttr(elemTy, 0);
  case CoralRedKind::AddF: {
    // IEEE-754 浮点加法单位元是 -0.0。
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(
        fty, llvm::APFloat::getZero(fty.getFloatSemantics(), /*Negative=*/true));
  }
  case CoralRedKind::AndI:
  case CoralRedKind::MinUI:
    return b.getIntegerAttr(
        elemTy, llvm::APInt::getAllOnes(elemTy.getIntOrFloatBitWidth()));
  case CoralRedKind::MinSI:
    return b.getIntegerAttr(
        elemTy, llvm::APInt::getSignedMaxValue(elemTy.getIntOrFloatBitWidth()));
  case CoralRedKind::MaxSI:
    return b.getIntegerAttr(
        elemTy, llvm::APInt::getSignedMinValue(elemTy.getIntOrFloatBitWidth()));
  case CoralRedKind::MinF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(
        fty, llvm::APFloat::getInf(fty.getFloatSemantics(), /*Negative=*/false));
  }
  case CoralRedKind::MaxF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(
        fty, llvm::APFloat::getInf(fty.getFloatSemantics(), /*Negative=*/true));
  }
  case CoralRedKind::None:
    return b.getIntegerAttr(elemTy, 0);
  }
  return b.getIntegerAttr(elemTy, 0);
}

static Value emitVerticalCombine(OpBuilder &b, Location loc, CoralRedKind kind,
                                 Value lhs, Value rhs) {
  switch (kind) {
  case CoralRedKind::AddI:
    return arith::AddIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AddF:
    return arith::AddFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinSI:
    return arith::MinSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxSI:
    return arith::MaxSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinUI:
    return arith::MinUIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxUI:
    return arith::MaxUIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AndI:
    return arith::AndIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::OrI:
    return arith::OrIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::XorI:
    return arith::XOrIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinF:
    return arith::MinimumFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxF:
    return arith::MaximumFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::None:
    return lhs;
  }
  return lhs;
}

static vector::CombiningKind toVectorCombiningKind(CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
  case CoralRedKind::AddF:
    return vector::CombiningKind::ADD;
  case CoralRedKind::MinSI:
    return vector::CombiningKind::MINSI;
  case CoralRedKind::MaxSI:
    return vector::CombiningKind::MAXSI;
  case CoralRedKind::MinUI:
    return vector::CombiningKind::MINUI;
  case CoralRedKind::MaxUI:
    return vector::CombiningKind::MAXUI;
  case CoralRedKind::AndI:
    return vector::CombiningKind::AND;
  case CoralRedKind::OrI:
    return vector::CombiningKind::OR;
  case CoralRedKind::XorI:
    return vector::CombiningKind::XOR;
  case CoralRedKind::MinF:
    return vector::CombiningKind::MINIMUMF;
  case CoralRedKind::MaxF:
    return vector::CombiningKind::MAXIMUMF;
  case CoralRedKind::None:
    return vector::CombiningKind::ADD;
  }
  return vector::CombiningKind::ADD;
}

static Value emitRowReduction(OpBuilder &b, Location loc, CoralRedKind kind,
                              Value input, MemRefType inTy, Value rowIdx,
                              int64_t lanes, int64_t numAcc) {
  bool is2D = (inTy.getRank() == 2);
  int64_t innerDim = is2D ? 1 : 0;
  Type elemTy = inTy.getElementType();
  auto vecTy = VectorType::get({lanes}, elemTy);
  TypedAttr neutralScalarAttr = makeNeutralAttr(b, elemTy, kind);
  Value neutralScalar = arith::ConstantOp::create(b, loc, elemTy, neutralScalarAttr);
  Value initVec = arith::ConstantOp::create(
      b, loc, vecTy, DenseElementsAttr::get(vecTy, neutralScalarAttr));

  Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
  Value cLanes = arith::ConstantIndexOp::create(b, loc, lanes);
  Value dimIdx = arith::ConstantIndexOp::create(b, loc, innerDim);
  Value dimN = inTy.isDynamicDim(innerDim)
                   ? Value(memref::DimOp::create(b, loc, input, dimIdx))
                   : Value(arith::ConstantIndexOp::create(b, loc, inTy.getDimSize(innerDim)));

  auto makeIndices = [&](Value col) -> SmallVector<Value> {
    if (is2D)
      return {rowIdx, col};
    return {col};
  };

  auto loadMaskedChunk = [&](OpBuilder &ib, Location iloc, Value col) -> Value {
    Value rem = arith::SubIOp::create(ib, iloc, dimN, col);
    auto maskTy = VectorType::get({lanes}, ib.getI1Type());
    Value mask = vector::CreateMaskOp::create(ib, iloc, maskTy, ValueRange{rem});
    return vector::MaskedLoadOp::create(ib, iloc, vecTy, input,
                                        makeIndices(col), mask, initVec);
  };

  bool knownStatic = !inTy.isDynamicDim(innerDim);
  int64_t staticN = knownStatic ? inTy.getDimSize(innerDim) : -1;

  Value accVec;
  if (numAcc == 2) {
    // 双累加器主循环：每步处理 2 * lanes，隐藏连续 vfadd/vadd 的 RAW 延迟。
    Value cStep2 = arith::ConstantIndexOp::create(b, loc, lanes * 2);
    Value mainBound = knownStatic
                          ? Value(arith::ConstantIndexOp::create(
                                b, loc, (staticN / (lanes * 2)) * (lanes * 2)))
                          : Value(arith::MulIOp::create(
                                b, loc, arith::DivUIOp::create(b, loc, dimN, cStep2),
                                cStep2));
    auto mainLoop = scf::ForOp::create(
        b, loc, c0, mainBound, cStep2, ValueRange{initVec, initVec},
        [&](OpBuilder &lb, Location lloc, Value iv, ValueRange iterArgs) {
          Value c0Vec = vector::LoadOp::create(lb, lloc, vecTy, input,
                                               makeIndices(iv));
          Value iv1 = arith::AddIOp::create(lb, lloc, iv, cLanes);
          Value c1Vec = vector::LoadOp::create(lb, lloc, vecTy, input,
                                               makeIndices(iv1));
          Value n0 = emitVerticalCombine(lb, lloc, kind, iterArgs[0], c0Vec);
          Value n1 = emitVerticalCombine(lb, lloc, kind, iterArgs[1], c1Vec);
          scf::YieldOp::create(lb, lloc, ValueRange{n0, n1});
        });
    accVec = emitVerticalCombine(b, loc, kind, mainLoop.getResult(0),
                                 mainLoop.getResult(1));

    // 处理剩余可能存在的 1 个完整 lanes 块与不足 lanes 的尾块。
    if (!knownStatic) {
      accVec = scf::ForOp::create(
                   b, loc, mainBound, dimN, cLanes, ValueRange{accVec},
                   [&](OpBuilder &rb, Location rloc, Value riv, ValueRange rargs) {
                     Value chunk = loadMaskedChunk(rb, rloc, riv);
                     Value upd = emitVerticalCombine(rb, rloc, kind, rargs[0], chunk);
                     scf::YieldOp::create(rb, rloc, upd);
                   })
                   .getResult(0);
    } else {
      int64_t remOffset = (staticN / (lanes * 2)) * (lanes * 2);
      if (remOffset < staticN) {
        Value col = arith::ConstantIndexOp::create(b, loc, remOffset);
        Value chunk = (staticN - remOffset >= lanes)
                          ? Value(vector::LoadOp::create(b, loc, vecTy, input,
                                                         makeIndices(col)))
                          : loadMaskedChunk(b, loc, col);
        accVec = emitVerticalCombine(b, loc, kind, accVec, chunk);
      }
      if (staticN - remOffset > lanes) {
        Value col2 = arith::ConstantIndexOp::create(b, loc, remOffset + lanes);
        Value chunk2 = loadMaskedChunk(b, loc, col2);
        accVec = emitVerticalCombine(b, loc, kind, accVec, chunk2);
      }
    }
  } else {
    bool exactMultiple = knownStatic && (staticN % lanes == 0);
    auto vecLoop = scf::ForOp::create(
        b, loc, c0, dimN, cLanes, ValueRange{initVec},
        [&](OpBuilder &lb, Location lloc, Value iv, ValueRange iterArgs) {
          Value chunk = exactMultiple
                            ? Value(vector::LoadOp::create(lb, lloc, vecTy, input,
                                                           makeIndices(iv)))
                            : loadMaskedChunk(lb, lloc, iv);
          Value updated = emitVerticalCombine(lb, lloc, kind, iterArgs[0], chunk);
          scf::YieldOp::create(lb, lloc, updated);
        });
    accVec = vecLoop.getResult(0);
  }

  // 循环外唯一 1 次横向归约（vector.reduction -> vred*.vs / vfred*.vs）。
  return vector::ReductionOp::create(b, loc, toVectorCombiningKind(kind), accVec,
                                     neutralScalar);
}

struct LowerReduceToRvvVector : OpRewritePattern<linalg::ReduceOp> {
  int64_t vlenBits;
  int64_t lmul;
  int64_t numAcc;

  LowerReduceToRvvVector(MLIRContext *ctx, int64_t vlen, int64_t lmulFactor,
                         int64_t accCount)
      : OpRewritePattern<linalg::ReduceOp>(ctx), vlenBits(vlen),
        lmul(sanitizeLmul(lmulFactor)), numAcc(sanitizeNumAcc(accCount)) {}

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics())
      return failure();
    CoralRedKind kind = detectReduceKind(op);
    if (kind == CoralRedKind::None)
      return failure();

    Value input = op.getInputs()[0];
    Value init = op.getInits()[0];
    auto inTy = cast<MemRefType>(input.getType());
    Type elemTy = inTy.getElementType();
    if (!elemTy.isIntOrFloat())
      return failure();
    int64_t elemBits = elemTy.getIntOrFloatBitWidth();
    // CoralNPU Zve32f 硬件护栏：拒绝 e64 等 >32-bit 向量归约。
    if (elemBits == 0 || elemBits > 32)
      return failure();
    int64_t lanes = (vlenBits / elemBits) * lmul;
    if (lanes <= 0)
      return failure();

    Location loc = op.getLoc();
    if (inTy.getRank() == 1) {
      Value reduced = emitRowReduction(rewriter, loc, kind, input, inTy, Value(),
                                       lanes, numAcc);
      memref::StoreOp::create(rewriter, loc, reduced, init, ValueRange{});
    } else {
      // 2D 最内层轴归约：外层逐行循环，内层向量寄存器常驻累加。
      Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
      Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
      Value rows = inTy.isDynamicDim(0)
                       ? Value(memref::DimOp::create(rewriter, loc, input, c0))
                       : Value(arith::ConstantIndexOp::create(
                             rewriter, loc, inTy.getDimSize(0)));
      scf::ForOp::create(rewriter, loc, c0, rows, c1, ValueRange{},
                         [&](OpBuilder &rb, Location rloc, Value row, ValueRange) {
                           Value reduced = emitRowReduction(
                               rb, rloc, kind, input, inTy, row, lanes, numAcc);
                           memref::StoreOp::create(rb, rloc, reduced, init,
                                                   ValueRange{row});
                           scf::YieldOp::create(rb, rloc);
                         });
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct CoralReduceToRvvPass
    : public PassWrapper<CoralReduceToRvvPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralReduceToRvvPass)

  int64_t vlenBits = 128;
  int64_t lmul = 2;
  int64_t numAcc = 1;

  CoralReduceToRvvPass() = default;
  CoralReduceToRvvPass(int64_t vlen, int64_t lmulFactor, int64_t accCount)
      : vlenBits(vlen), lmul(sanitizeLmul(lmulFactor)),
        numAcc(sanitizeNumAcc(accCount)) {}

  StringRef getArgument() const final { return "coral-reduce-to-rvv"; }
  StringRef getDescription() const final {
    return "Lower 1D/2D innermost linalg.reduce to RVV vector-accumulator loops";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<LowerReduceToRvvVector>(&getContext(), vlenBits, lmul, numAcc);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCoralReduceToRvvPass(int64_t vlenBits = 128,
                                                 int64_t lmul = 2,
                                                 int64_t numAcc = 1) {
  return std::make_unique<CoralReduceToRvvPass>(vlenBits, lmul, numAcc);
}

} // namespace mlir::coral
```

---

## 四、完整源码 2：`RVVVectorizePipeline.cpp`（统一 32-bit 降级 + 折叠尾块修复 + 快数学开关）

落盘位置：[examples/ch06/RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)。它一次解决三个关键工程问题：
1. **共享 32-bit `LLVMTypeConverter`**：LLVM 24 的独立 `--convert-vector-to-llvm` 没有 `--index-bitwidth`，混用 `--finalize-memref-to-llvm=index-bitwidth=32` 会残留 `unrealized_conversion_cast (i32 <-> i64)`；
2. **`Lower1DConstantMaskToArith`**：修复 `canonicalizer` 把静态尾块 `vector.create_mask(k)` 折叠成 `vector.constant_mask [k]` 后无法合法化的问题（`N=251` 实测抓出）；
3. **`fastMathReduce`**：控制 `vfredosum.vs`（严格 IEEE-754）与 `vfredusum.vs`（快数学无序归约）。

以下为 **100% 完整代码**：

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

---

## 五、本节门禁验证

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch06/check_rvv_codegen.py" --sdk "$SDK"
```

在 `compiler-1` 上还会随 6.3 节 [test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py) 一起实测 1D/2D 归约、非整除尾块 `N=251` 与 `e64` 护栏（全部通过）。

## 导航

- 上一节：[第 6 章总览（覆盖率盘点、三路线与加速方法）](README.md)
- 下一节：[6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核](02-reduce-scan.md)
- 返回：[全书总目录](../../README.md)
