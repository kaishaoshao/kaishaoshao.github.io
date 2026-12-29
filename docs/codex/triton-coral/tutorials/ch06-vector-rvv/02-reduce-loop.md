# 6.2 节：路线 A② — 1D/2D 归约与双累加器循环 `[已验证]`

> **本节主题**：很多初学者写 RVV 归约时，会在循环里每 load 4 个元素就调一次 `vfredosum.vs`（水平归约），结果把性能跑慢了。本节讲清 **“循环内纵向累加 + 双累加器展开 + 循环外唯一 1 次横向归约”** 的核心技巧，并逐段拆解 [CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp) 与真实 RTL 周期数据。

---

## 一、核心直觉：为什么“纵向累加”远快于“循环内水平归约”？

假设我们要把 16 个 `f32`（`a0..a15`）求和，硬件 `LMUL=2`（`VLMAX=8`）：

- **慢做法（每批做水平归约）**：
  - load `[a0..a7]` → `vfredosum.vs`（把 8 个数**串行压成 1 个标量**，流水线延迟高）→ 标量加到 `sum`
  - load `[a8..a15]` → 又做一次 `vfredosum.vs` → 标量加到 `sum`
  - **代价**：元素越多，昂贵的跨 lane 水平归约次数就越多。
- **快做法（`CoralReduceToRvvPass` 采用）**：
  - `acc = [0, 0, 0, 0, 0, 0, 0, 0]`（常驻向量寄存器）
  - 第 1 步：`acc = vfadd.vv acc, [a0..a7]`（8 条 lane 各加各的，零跨 lane 通信！）
  - 第 2 步：`acc = vfadd.vv acc, [a8..a15]`
  - **出循环后只做唯一 1 次**：`sum = vfredosum.vs acc`

这就是为什么在 `N=256 f32 sum` 上，Route A 只要 **`809–905c`**，而每批调水平归约的 Route C 包装路径需要 **`2870c`**。

---

## 二、进阶加速：双累加器 `numAcc = 2` 如何隐藏流水线延迟？

就算改成了纵向累加，如果循环体长这样：

```text
// numAcc = 1：每次迭代都依赖上一轮的 acc，存在 RAW（写后读）流水线停顿
acc = vfadd.vv acc, load(i)
acc = vfadd.vv acc, load(i + 8)   // 必须等上一条 vfadd.vv 写回！
```

把循环步长翻倍为 `2 * lanes`，拆成两条**互不依赖**的累加链 `acc0`、`acc1`：

```text
// numAcc = 2：两条独立依赖链，硬件流水线可以重叠执行
acc0 = vfadd.vv acc0, load(i)
acc1 = vfadd.vv acc1, load(i + 8) // 不依赖 acc0，立即发射！
// 出循环后合并一次：acc = vfadd.vv acc0, acc1
// 最后唯一一次水平归约：sum = vfredosum.vs acc
```

这就是 `m2, acc=1`（`905c`）→ `m2, acc=2`（**`819c`**，几乎追平 `m4, acc=1` 的 `818c`）背后的真实原因。

---

## 三、读懂 `CoralReduceToRvvPass.cpp` 的 4 个关键设计

1. **`detectReduceKind()`（为什么放开 2D `dim=1`？）**：
   - 早先只匹配 1D（`dim=0`），导致像 `softmax` / `layernorm` 这种“对每一行求 max / sum”的 2D 归约（`memref<MxN> -> memref<M>`）完全进不了高速路径。
   - 升级后同时支持 `1D (dim=0 -> 0D)` 和 `2D (dim=1 -> 1D)`：外层按行 `scf.for`，内层复用同一套 `emitRowReduction()`，而且严格校验 combine Op 的两个操作数必须是 `(arg0, arg1)` 并直接喂给 `linalg.yield`，防止误改复杂归约体。
2. **`makeNeutralAttr()`（为什么 `AddF` 的单位元必须是 `-0.0`？）**：
   - 在 IEEE-754 浮点规则里，`(+0.0) + (-0.0) = +0.0`，只有 **`(-0.0) + (-0.0) = -0.0`**。如果归约输入全为 `-0.0` 而你用 `+0.0` 初始化累加器，结果符号位会错！所以 `AddF` 必须用 `APFloat::getZero(sem, /*Negative=*/true)`。
3. **`emitRowReduction()` 的双快路径尾块处理**：
   - 静态维度且 `staticN % lanes == 0` → 直接发射无掩码 `vector.load`（零掩码构造开销）；
   - 动态维度或非整除尾块（如 `N=251`）→ `vector.create_mask(dimN - col)` + `vector.maskedload` 并用单位元 `initVec` 填充越界 lane，既不越界读内存也不污染归约结果。
4. **`Zve32f` 位宽护栏**：
   - 遇到 `elemBits == 0 || elemBits > 32` 直接 `return failure()`，保证 `f64`/`i64` 安全回退到标量循环（门禁 7/7 实测验证）。

---

## 四、怎么解读 `N=256 f32 sum` RTL 基准数据？

| 配置 | 横向归约指令 | RTL `core_cycles` | 相对 `m1` 基线 |
| :--- | :--- | :---: | :---: |
| `m1, num_acc=1, fast_math=False` | `vfredosum.vs` | `1117` | `1.00×` |
| `m2, num_acc=1, fast_math=False` | `vfredosum.vs` | `905` | `1.23×`（−19.0%） |
| `m2, num_acc=2, fast_math=False` | `vfredosum.vs` | `819` | `1.36×`（−26.7%） |
| `m4, num_acc=1, fast_math=False` | `vfredosum.vs` | `818` | `1.37×`（−26.8%） |
| `m2, num_acc=1, fast_math=True` | `vfredusum.vs` | `905` | `1.23×` |
| **`m4, num_acc=2, fast_math=True`** | **`vfredusum.vs`** | **`809`** | **`1.38×`（−27.6%）** |

**两个值得记住的实测观察**：
1. **`m2, acc=2` ≈ `m4, acc=1`**：两者的并行吞吐几乎一样（`819c` vs `818c`），但 `m2` 每次只绑 2 个向量寄存器，对复杂算子的寄存器压力更友好。
2. **为什么 `fast_math=True` 只省了 `~9c`（`m4, acc=2`）甚至持平（`m2, acc=1`）？** 因为 1D 求和的循环外只有 **1 次** `vfred*` 指令！`vfredusum.vs` 真正的优势出现在**多行小行宽 2D 归约**（每行都要水平归约）或 **`m4/m8` 大寄存器组**场景。

其余实测：2D `linalg.reduce (8×32→8, m2, acc=2)` **`1130c`**（`max_err=0.0`）；非整除尾块 `N=251` **`383c`**（`exact=251.0`）。

---

## 五、完整源码：`CoralReduceToRvvPass.cpp`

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

## 导航

- 上一节：[6.1 节：路线 A① — 统一 RV32V 向量化管线与 LLVM 24 两大坑修复](01-vector-pipeline.md)
- 下一节：[6.3 节：路线 B — 13 个 `llvm.intr.riscv.*` 可伸缩原语](03-rvv-intrinsics.md)
- 返回：[全书总目录](../../README.md)
