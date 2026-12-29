# 7.3 节：全 dtype Zvt 降级、Route B 18 指令与汇编微内核 `[已验证]`

> **本节目标**：一次性打通 **① 全 5 dtype 降级（`i8 / u8 / f32 / f16 / bf16`）**、**② Route B `CoralZvtIntrinsicsPass.cpp`（18 / 18 条 `Zve32f`-合法 Zvt 指令）** 以及 **③ 含 `vtmv.t.v` 累加器预加载的 `coral_zvt.S` + `coral_zvt_host.c`**。*(早期历史原型 [matmul.c](../../examples/ch07/matmul.c) 仅作归档外链。)*

---

## 一、从 `llvm-zvt` 实测踩出的 3 个关键坑

1. **`vtmms`/`vtmmu`/`vtfmm`/`vtfmm.alt` 的精确向量类型**：锁定 `llvm-zvt` 的 SelectionDAG 要求 **`vtmms`/`vtmmu`** 用 **`<vscale x 8 x i8>`**（`e8, m1`），而 **`vtfmm`/`vtfmm.alt`** 用 **`<vscale x 8 x float>`**（`e32, m4`）；传 `nxv4f32` 会直接触发 `RISCVISelDAGToDAG.cpp:2983` 断言崩溃！
2. **`vtle*`/`vtse*`/`vtmv.t.v` 传 GPR 行号，不是 `mt0`**：这组指令在 `IntrinsicsRISCVZvt.td` 里第一个参数是整数寄存器（tile/row index），传 `mt0` 会被汇编器报错 `register must be a GPR`。
3. **`vtmv.v.t` / `vtmv.t.v` 需要 InlineAsm 绕过 SelectionDAG 缺失**：`llvm-zvt` 虽在 `.td` 定义了 `vtmv` intrinsic，但 SelectionDAG 会报 `Cannot select`。因此在 `CoralZvtIntrinsicsPass.cpp` 里用精确 `LLVM::InlineAsmOp` 发射，零 hand-written `.S` 也能达成 **18 / 18** 覆盖。

---

## 二、6 步 Zvt 状态机与 `vtmv.t.v` 累加器预加载

1. `msetmtype t0, t1` + `msettn zero, t1`（动态分块可加 `msettm`/`msettk`）；
2. `vtzero mt0` 清零，**或**用 `vle32.v v4, (c)` + **`vtmv.t.v t2, v4`** 把已有累加器/残差矩阵 `C` 预加载进 `mt0`；
3. `vle8/16/32.v` 加载 K-major 打包后的 `ap`/`bp` 条带；
4. **`vtmms.tvv`** (`i8`) / **`vtmmu.tvv`** (`u8`) / **`vtfmm.tvv`** (`f32`) / **`vtfmm.alt.tvv`** (`f16/bf16`) 执行二维外积累加；
5. `vtmv.v.t v4, t2` + `vse32.v` 按 `+64 B` 行步长写回 DTCM；
6. **`vtdiscard`** 释放活跃 Tile 状态。

---

## 三、完整源码

### 1. `MatrixDescriptor.h`

```c
#ifndef CORAL_TUTORIAL_MATRIX_DESCRIPTOR_H
#define CORAL_TUTORIAL_MATRIX_DESCRIPTOR_H
#include <stdint.h>

// Unpacked rank-2 descriptor for the standard index32 Func-to-LLVM C wrapper.
typedef struct {
  void *allocated;
  void *aligned;
  int32_t offset;
  int32_t sizes[2];
  int32_t strides[2];
} MatrixDescriptor;

#if defined(__riscv) && __riscv_xlen == 32
_Static_assert(sizeof(MatrixDescriptor) == 28, "RV32 ranked memref ABI");
#endif
#endif
```

### 2. `LowerCoralTile.h`

```cpp
#ifndef LOWER_CORAL_TILE_H
#define LOWER_CORAL_TILE_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::coral {

// 阶段 1（One-Shot Bufferize 之后）：将合法的 linalg.matmul 提升为 coral.tile_mma。
void populateLinalgToCoralTilePatterns(mlir::RewritePatternSet &patterns);

// 阶段 2（LLVM 降级前）：将已验证的 coral.tile_mma 降级为目标设备微内核调用。
void populateCoralTileToDeviceCallPatterns(mlir::RewritePatternSet &patterns);

std::unique_ptr<mlir::Pass> createLinalgToCoralTilePass();
std::unique_ptr<mlir::Pass> createCoralTileToDeviceCallPass();

} // namespace mlir::coral

#endif // LOWER_CORAL_TILE_H
```

### 3. `LowerCoralTile.cpp`（全 5 dtype：`i8 / u8 / f32 / f16 / bf16`）

```cpp
#include "LowerCoralTile.h"
#include "Coral.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace mlir::coral;

namespace {

// 穿透常见只读/视图包装（subview / cast / reinterpret_cast / shape reshape），
// 还原出底层根缓冲（alloc / alloca 或函数 BlockArgument），用于安全的别名判定。
Value unwrapMemRefOrigin(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (auto op = dyn_cast<memref::SubViewOp>(def)) {
      value = op.getSource();
    } else if (auto op = dyn_cast<memref::CastOp>(def)) {
      value = op.getSource();
    } else if (auto op = dyn_cast<memref::ReinterpretCastOp>(def)) {
      value = op.getSource();
    } else if (auto op = dyn_cast<memref::ExpandShapeOp>(def)) {
      value = op.getSrc();
    } else if (auto op = dyn_cast<memref::CollapseShapeOp>(def)) {
      value = op.getSrc();
    } else {
      break;
    }
  }
  return value;
}

bool isKnownOrigin(Value root) {
  if (isa<BlockArgument>(root))
    return true;
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(root.getDefiningOp());
}

// 确认输出累加缓冲 C 的根来源不与 A 或 B 别名（允许 A==B 做自乘 A*A，禁止 C 覆写输入）。
bool hasSafeNonAliasingAcc(Value a, Value b, Value c) {
  Value rootA = unwrapMemRefOrigin(a);
  Value rootB = unwrapMemRefOrigin(b);
  Value rootC = unwrapMemRefOrigin(c);
  if (!isKnownOrigin(rootA) || !isKnownOrigin(rootB) || !isKnownOrigin(rootC))
    return false;
  return rootC != rootA && rootC != rootB;
}

bool matchesContiguousTile(Value v, ArrayRef<int64_t> shape, Type elem) {
  auto ty = dyn_cast<MemRefType>(v.getType());
  if (!ty || ty.getShape() != shape || ty.getMemorySpace() || ty.getElementType() != elem)
    return false;
  if (ty.getLayout().isIdentity())
    return true;
  int64_t offset = 0;
  SmallVector<int64_t, 2> strides;
  if (failed(ty.getStridesAndOffset(strides, offset)) || strides.size() != 2)
    return false;
  return strides[1] == 1 && strides[0] == shape[1];
}

// 阶段 1 Pattern：bufferized linalg.matmul -> coral.tile_mma。
// 支持全部 5 种 Coral Zvt dtype 组合：
//   - i8 signed   (16x32x16 -> i32)  -> vtmms.tvv
//   - u8 unsigned (16x32x16 -> i32)  -> vtmmu.tvv
//   - f32         (16x16x16 -> f32)  -> vtfmm.tvv
//   - f16         (16x16x16 -> f32)  -> vtfmm.alt.tvv
//   - bf16        (16x16x16 -> f32)  -> vtfmm.alt.tvv
struct LinalgMatmulToCoralTile : OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    auto inputs = op.getInputs();
    auto outputs = op.getOutputs();
    if (!op.hasPureBufferSemantics() || inputs.size() != 2 || outputs.size() != 1 ||
        !linalg::MatmulOp::isDefaultIndexingMaps(op.getIndexingMaps()))
      return failure();

    Value a = inputs[0], b = inputs[1], c = outputs[0];
    auto i8 = rewriter.getIntegerType(8);
    auto i32 = rewriter.getI32Type();
    auto f16 = rewriter.getF16Type();
    auto bf16 = rewriter.getBF16Type();
    auto f32 = rewriter.getF32Type();

    bool isI8Tile = matchesContiguousTile(a, {16, 32}, i8) &&
                    matchesContiguousTile(b, {32, 16}, i8) &&
                    matchesContiguousTile(c, {16, 16}, i32);
    bool isSignedCast = op.getCast() == linalg::TypeFn::cast_signed;
    bool isUnsignedCast = op.getCast() == linalg::TypeFn::cast_unsigned;

    bool isZvtI8Signed = isI8Tile && isSignedCast;
    bool isZvtU8Unsigned = isI8Tile && isUnsignedCast;
    bool isZvtF32 = matchesContiguousTile(a, {16, 16}, f32) &&
                    matchesContiguousTile(b, {16, 16}, f32) &&
                    matchesContiguousTile(c, {16, 16}, f32);
    bool isZvtF16 = matchesContiguousTile(a, {16, 16}, f16) &&
                    matchesContiguousTile(b, {16, 16}, f16) &&
                    matchesContiguousTile(c, {16, 16}, f32);
    bool isZvtBF16 = matchesContiguousTile(a, {16, 16}, bf16) &&
                     matchesContiguousTile(b, {16, 16}, bf16) &&
                     matchesContiguousTile(c, {16, 16}, f32);

    if (!isZvtI8Signed && !isZvtU8Unsigned && !isZvtF32 && !isZvtF16 && !isZvtBF16)
      return failure();

    if (!hasSafeNonAliasingAcc(a, b, c))
      return rewriter.notifyMatchFailure(
          op, "coral.tile_mma requires known non-aliasing accumulator origin");

    bool lhsSigned = isZvtU8Unsigned ? false : true;
    bool rhsSigned = isZvtU8Unsigned ? false : true;
    rewriter.replaceOpWithNewOp<TileMmaOp>(
        op, a, b, c, rewriter.getBoolAttr(lhsSigned),
        rewriter.getBoolAttr(rhsSigned));
    return success();
  }
};

static StringRef selectZvtCallee(TileMmaOp op) {
  Type elemTy = cast<MemRefType>(op.getLhs().getType()).getElementType();
  if (elemTy.isSignlessInteger(8))
    return (op.getLhsSigned() && op.getRhsSigned()) ? "coral_zvt_accumulate_i8"
                                                    : "coral_zvt_accumulate_u8";
  if (elemTy.isF32())
    return "coral_zvt_accumulate_f32";
  if (elemTy.isF16())
    return "coral_zvt_accumulate_f16";
  if (elemTy.isBF16())
    return "coral_zvt_accumulate_bf16";
  return "";
}

// 阶段 2 Pattern：coral.tile_mma -> 对应 dtype 的 Zvt 微内核调用：
//   i8(signed)   -> @coral_zvt_accumulate_i8   (vtmms.tvv)
//   u8(unsigned) -> @coral_zvt_accumulate_u8   (vtmmu.tvv)
//   f32          -> @coral_zvt_accumulate_f32  (vtfmm.tvv)
//   f16          -> @coral_zvt_accumulate_f16  (vtfmm.alt.tvv)
//   bf16         -> @coral_zvt_accumulate_bf16 (vtfmm.alt.tvv)
struct CoralTileToDeviceCall : OpRewritePattern<TileMmaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TileMmaOp op,
                                PatternRewriter &rewriter) const override {
    StringRef callee = selectZvtCallee(op);
    if (callee.empty())
      return rewriter.notifyMatchFailure(op, "unsupported coral.tile_mma dtype");

    Value a = op.getLhs(), b = op.getRhs(), c = op.getAcc();
    auto module = op->getParentOfType<ModuleOp>();
    Location loc = op.getLoc();
    auto fnType = rewriter.getFunctionType({a.getType(), b.getType(), c.getType()}, {});

    if (Operation *existing = module.lookupSymbol(callee)) {
      auto decl = dyn_cast<func::FuncOp>(existing);
      if (!decl || !decl.isExternal() || decl.getFunctionType() != fnType ||
          !decl->hasAttr("llvm.emit_c_interface"))
        return rewriter.notifyMatchFailure(op, "conflicting device matmul declaration");
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      auto decl = func::FuncOp::create(rewriter, loc, callee, fnType);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", rewriter.getUnitAttr());
    }

    rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, TypeRange{}, ValueRange{a, b, c});
    return success();
  }
};

} // namespace

void mlir::coral::populateLinalgToCoralTilePatterns(RewritePatternSet &patterns) {
  patterns.add<LinalgMatmulToCoralTile>(patterns.getContext());
}

void mlir::coral::populateCoralTileToDeviceCallPatterns(RewritePatternSet &patterns) {
  patterns.add<CoralTileToDeviceCall>(patterns.getContext());
}

namespace {
struct LinalgToCoralTilePass
    : PassWrapper<LinalgToCoralTilePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToCoralTilePass)
  StringRef getArgument() const final { return "coral-linalg-to-tile"; }
  StringRef getDescription() const final {
    return "Lift validated bufferized linalg.matmul (i8/u8/f32/f16/bf16) to coral.tile_mma";
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateLinalgToCoralTilePatterns(patterns);
    (void)applyPatternsGreedily(getOperation(), std::move(patterns));
  }
};

struct CoralTileToDeviceCallPass
    : PassWrapper<CoralTileToDeviceCallPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralTileToDeviceCallPass)
  StringRef getArgument() const final { return "coral-tile-to-device-call"; }
  StringRef getDescription() const final {
    return "Lower coral.tile_mma (i8/u8/f32/f16/bf16) to Zvt device microkernel calls";
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateCoralTileToDeviceCallPatterns(patterns);
    (void)applyPatternsGreedily(getOperation(), std::move(patterns));
  }
};
} // namespace

std::unique_ptr<Pass> mlir::coral::createLinalgToCoralTilePass() {
  return std::make_unique<LinalgToCoralTilePass>();
}

std::unique_ptr<Pass> mlir::coral::createCoralTileToDeviceCallPass() {
  return std::make_unique<CoralTileToDeviceCallPass>();
}
```

### 4. `CoralZvtIntrinsicsPass.cpp`（Route B：18 / 18 条合法 Zvt 指令）

```cpp
// CoralZvtIntrinsicsPass.cpp — Ch07 路线 B（MLIR -> llvm.riscv.zvt.* 全指令覆盖）：
// 按第 6 章 Route B 相同思路，在 MLIR 中直接发射锁定 `llvm-zvt` 支持的全部
// **18 / 18 条 `Zve32f`-合法 Zvt 指令**：
//   - 配置与生命周期（6 条，llvm.riscv.zvt.*）：
//       msetmtype, msettm, msettn, msettk, vtzero, vtdiscard
//   - Tile 直连访存（6 条，llvm.riscv.zvt.*）：
//       vtle8, vtle16, vtle32, vtse8, vtse16, vtse32
//   - 矩阵乘加全变体（4 条，llvm.riscv.zvt.*）：
//       vtmms.tvv (i8->i32, nxv8i8), vtmmu.tvv (u8->i32, nxv8i8),
//       vtfmm.tvv (f32, nxv8f32), vtfmm.alt.tvv (f16/bf16 altfmt, nxv8f32)
//   - Tile <-> 向量搬运（2 条，LLVM::InlineAsmOp — 规避 llvm-zvt SelectionDAG 未实现
//       vtmv.{v.t,t.v} intrinsic pattern 的限制，精确发射硬件编码）：
//       vtmv.v.t, vtmv.t.v
//
// 诚实边界：`vtle64` / `vtse64` 在 RV32+Zve32f 的 `llvm-zvt` 汇编器中不被识别，不在此发射。
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

static Value cI32(OpBuilder &b, Location loc, int32_t v) {
  return LLVM::ConstantOp::create(b, loc, b.getI32Type(), b.getI32IntegerAttr(v));
}

static Value emitIntr(OpBuilder &b, Location loc, Type resTy, StringRef name,
                      ValueRange args) {
  if (resTy)
    return LLVM::CallIntrinsicOp::create(b, loc, resTy, b.getStringAttr(name),
                                         args)
        .getResults();
  LLVM::CallIntrinsicOp::create(b, loc, TypeRange{}, b.getStringAttr(name), args,
                                LLVM::FastmathFlagsAttr{});
  return Value();
}

static void emitSideEffectAsm(OpBuilder &b, Location loc, StringRef asmStr,
                              StringRef constraints, ValueRange args) {
  auto voidTy = LLVM::LLVMVoidType::get(b.getContext());
  LLVM::InlineAsmOp::create(
      b, loc, voidTy, args, asmStr, constraints,
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::tailcallkind::TailCallKind::None, /*convergent=*/false,
      LLVM::AsmDialectAttr{}, ArrayAttr{});
}

static LLVM::LLVMFuncOp resetFuncBody(ModuleOp mod, StringRef name,
                                      LLVM::LLVMFunctionType fnTy) {
  if (auto existing = mod.lookupSymbol<LLVM::LLVMFuncOp>(name)) {
    if (existing.getFunctionType() == fnTy) {
      while (!existing.getBody().empty())
        existing.getBody().front().erase();
      existing.setPublic();
      existing.setLinkage(LLVM::Linkage::External);
      return existing;
    }
  }
  return nullptr;
}

// 1) coral_zvt_intr_config(i32 reqM, i32 reqN, i32 reqK) -> i32
//    发射：msetmtype, msettm, msettn, msettk, vtzero, vtdiscard
static void buildZvtConfig(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Type i32 = b.getI32Type();
  Value m = emitIntr(b, loc, i32, "llvm.riscv.zvt.msettm", {entry->getArgument(0)});
  Value n = emitIntr(b, loc, i32, "llvm.riscv.zvt.msettn", {entry->getArgument(1)});
  Value k = emitIntr(b, loc, i32, "llvm.riscv.zvt.msettk", {entry->getArgument(2)});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.msetmtype",
                 {cI32(b, loc, 16417), cI32(b, loc, 18)});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtzero", {cI32(b, loc, 0)});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtdiscard", {});
  Value sum = LLVM::AddOp::create(b, loc, LLVM::AddOp::create(b, loc, m, n), k);
  LLVM::ReturnOp::create(b, loc, sum);
}

// 2) coral_zvt_intr_tile_io(ptr src, ptr dst, i32 row)
//    发射：vtle8, vtle16, vtle32, vtse8, vtse16, vtse32
static void buildZvtTileIO(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Value src = entry->getArgument(0);
  Value dst = entry->getArgument(1);
  Value row = entry->getArgument(2);
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtle8", {row, src});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtle16", {row, src});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtle32", {row, src});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtse8", {row, dst});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtse16", {row, dst});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtse32", {row, dst});
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 3) coral_zvt_intr_vtmv_roundtrip(ptr src, ptr dst, i32 row)
//    发射：vtmv.t.v（预加载已有累加器 C 到 mt0）+ vtmv.v.t（读回 mt0 行）
static void buildZvtVtmvRoundtrip(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Value src = entry->getArgument(0);
  Value dst = entry->getArgument(1);
  Value row = entry->getArgument(2);
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.msetmtype",
                 {cI32(b, loc, 16417), cI32(b, loc, 18)});
  (void)emitIntr(b, loc, b.getI32Type(), "llvm.riscv.zvt.msettn", {cI32(b, loc, 16)});
  // llvm-zvt SelectionDAG 尚不支持 vtmv.{t.v,v.t} intrinsic，用精确 InlineAsm 发射。
  emitSideEffectAsm(
      b, loc,
      "vle32.v v4, ($0)\n\tvtmv.t.v $2, v4\n\tvtmv.v.t v4, $2\n\tvse32.v v4, ($1)",
      "r,r,r,~{v4},~{v5},~{v6},~{v7},~{memory}",
      {src, dst, row});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtdiscard", {});
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 4) coral_zvt_intr_mm_all(ptr a, ptr b)
//    发射全部 4 条矩阵乘加变体：vtmms.tvv, vtmmu.tvv, vtfmm.tvv, vtfmm.alt.tvv
static void buildZvtMatmulAll(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Value a = entry->getArgument(0);
  Value bp = entry->getArgument(1);
  Value c16 = cI32(b, loc, 16);
  Value c0 = cI32(b, loc, 0);

  Type vi8 = LLVM::getVectorType(b.getI8Type(), 8, /*isScalable=*/true);
  Type vf32 = LLVM::getVectorType(b.getF32Type(), 8, /*isScalable=*/true);

  Value p8 = LLVM::PoisonOp::create(b, loc, vi8);
  Value pf = LLVM::PoisonOp::create(b, loc, vf32);
  Value a8 = emitIntr(b, loc, vi8, "llvm.riscv.vle", {p8, a, c16});
  Value b8 = emitIntr(b, loc, vi8, "llvm.riscv.vle", {p8, bp, c16});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtzero", {c0});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtmms.tvv", {c0, a8, b8});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtmmu.tvv", {c0, a8, b8});

  Value af = emitIntr(b, loc, vf32, "llvm.riscv.vle", {pf, a, c16});
  Value bf = emitIntr(b, loc, vf32, "llvm.riscv.vle", {pf, bp, c16});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtfmm.tvv", {c0, af, bf});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtfmm.alt.tvv", {c0, af, bf});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtdiscard", {});
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

struct CoralZvtIntrinsicsPass
    : public PassWrapper<CoralZvtIntrinsicsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralZvtIntrinsicsPass)

  StringRef getArgument() const final { return "coral-zvt-intrinsics"; }
  StringRef getDescription() const final {
    return "Lower Zvt stubs to all 18 Zve32f-legal llvm.riscv.zvt.* intrinsics (+ vtmv inline asm)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();
    Type i32 = IntegerType::get(ctx, 32);
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    Type voidTy = LLVM::LLVMVoidType::get(ctx);

    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_config",
                                LLVM::LLVMFunctionType::get(i32, {i32, i32, i32})))
      buildZvtConfig(fn);
    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_tile_io",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildZvtTileIO(fn);
    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_vtmv_roundtrip",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildZvtVtmvRoundtrip(fn);
    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_mm_all",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr})))
      buildZvtMatmulAll(fn);
  }
};

} // namespace

std::unique_ptr<Pass> createCoralZvtIntrinsicsPass() {
  return std::make_unique<CoralZvtIntrinsicsPass>();
}

} // namespace mlir::coral
```

### 5. `coral_zvt_host.c`（全 5 dtype K-major 打包与宿主自测）

```c
#include <stdint.h>

/* External real Zvt microkernels implemented in backend/runtime/coral_zvt.S.
 * Link-safe: never exports kernel_entry() so it links cleanly alongside entry.c.in.
 */
extern void coral_zvt_tile_i8_16x16x4(const int8_t *a_kmajor,
                                      const int8_t *b_kmajor,
                                      int32_t *c_16x16);

extern void coral_zvt_tile_u8_16x16x4(const uint8_t *a_kmajor,
                                      const uint8_t *b_kmajor,
                                      int32_t *c_16x16);

extern void coral_zvt_tile_f32_16x16x4(const float *a_kmajor,
                                       const float *b_kmajor,
                                       float *c_16x16);

extern void coral_zvt_tile_f16_16x16x4(const uint16_t *a_kmajor,
                                       const uint16_t *b_kmajor,
                                       float *c_16x16);

extern void coral_zvt_tile_bf16_16x16x4(const uint16_t *a_kmajor,
                                        const uint16_t *b_kmajor,
                                        float *c_16x16);

enum { CORAL_ZVT_TM = 16, CORAL_ZVT_TN = 16, CORAL_ZVT_TK = 4 };

static float coral_bf16_to_f32(uint16_t x) {
  union { uint32_t u; float f; } v;
  v.u = ((uint32_t)x) << 16;
  return v.f;
}

static uint16_t coral_f32_to_bf16(float f) {
  union { uint32_t u; float f; } v;
  v.f = f;
  return (uint16_t)(v.u >> 16);
}

static float coral_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t frac = h & 0x03ffu;
  uint32_t bits;
  if (exp == 0) {
    bits = sign;
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  union { uint32_t u; float f; } v;
  v.u = bits;
  return v.f;
}

static uint16_t coral_f32_to_f16(float f) {
  union { uint32_t u; float f; } v;
  v.f = f;
  uint32_t sign = (v.u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
  uint32_t frac = (v.u >> 13) & 0x03ffu;
  if (exp <= 0)
    return (uint16_t)sign;
  if (exp >= 31)
    return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
}

/* 1) Signed INT8: A[16,32] x B[32,16] -> C[16,16] (i32, vtmms.tvv) */
void coral_zvt_accumulate_i8(const int8_t *a, const int8_t *b, int32_t *c) {
  int8_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  int8_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  int32_t partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 32; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 32 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        int32_t sum = 0;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += (int32_t)ap[k * CORAL_ZVT_TM + m] * (int32_t)bp[k * CORAL_ZVT_TN + n];
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_i8_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* 2) Unsigned UINT8: A[16,32] x B[32,16] -> C[16,16] (i32, vtmmu.tvv) */
void coral_zvt_accumulate_u8(const uint8_t *a, const uint8_t *b, int32_t *c) {
  uint8_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  uint8_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  int32_t partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 32; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 32 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        int32_t sum = 0;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += (int32_t)ap[k * CORAL_ZVT_TM + m] * (int32_t)bp[k * CORAL_ZVT_TN + n];
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_u8_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* 3) FP32: A[16,16] x B[16,16] -> C[16,16] (f32, vtfmm.tvv) */
void coral_zvt_accumulate_f32(const float *a, const float *b, float *c) {
  float ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  float bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  float partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 16; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 16 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        float sum = 0.0f;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += ap[k * CORAL_ZVT_TM + m] * bp[k * CORAL_ZVT_TN + n];
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_f32_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* 4) FP16: A[16,16] x B[16,16] -> C[16,16] (f32, vtfmm.alt.tvv) */
void coral_zvt_accumulate_f16(const uint16_t *a, const uint16_t *b, float *c) {
  uint16_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  uint16_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  float partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 16; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 16 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        float sum = 0.0f;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += coral_f16_to_f32(ap[k * CORAL_ZVT_TM + m]) *
                 coral_f16_to_f32(bp[k * CORAL_ZVT_TN + n]);
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_f16_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* 5) BF16: A[16,16] x B[16,16] -> C[16,16] (f32, vtfmm.alt.tvv) */
void coral_zvt_accumulate_bf16(const uint16_t *a, const uint16_t *b, float *c) {
  uint16_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  uint16_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  float partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 16; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 16 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        float sum = 0.0f;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += coral_bf16_to_f32(ap[k * CORAL_ZVT_TM + m]) *
                 coral_bf16_to_f32(bp[k * CORAL_ZVT_TN + n]);
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_bf16_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

#ifdef CORAL_ZVT_HOST_REF
#include <stdio.h>
int main(void) {
  int8_t a[16 * 32], b[32 * 16];
  int32_t c[16 * 16] = {0};
  for (int i = 0; i < 16 * 32; ++i) a[i] = (int8_t)((i * 7 + 3) % 13 - 6);
  for (int i = 0; i < 32 * 16; ++i) b[i] = (int8_t)((i * 5 + 1) % 11 - 5);
  coral_zvt_accumulate_i8(a, b, c);
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 16; ++n) {
      int32_t ref = 0;
      for (int k = 0; k < 32; ++k) ref += (int32_t)a[m * 32 + k] * (int32_t)b[k * 16 + n];
      if (c[m * 16 + n] != ref) { fprintf(stderr, "MISMATCH i8\n"); return 1; }
    }

  uint8_t ua[16 * 32], ub[32 * 16];
  int32_t uc[16 * 16] = {0};
  for (int i = 0; i < 16 * 32; ++i) ua[i] = (uint8_t)((i * 11 + 5) % 200);
  for (int i = 0; i < 32 * 16; ++i) ub[i] = (uint8_t)((i * 9 + 7) % 200);
  coral_zvt_accumulate_u8(ua, ub, uc);
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 16; ++n) {
      int32_t ref = 0;
      for (int k = 0; k < 32; ++k) ref += (int32_t)ua[m * 32 + k] * (int32_t)ub[k * 16 + n];
      if (uc[m * 16 + n] != ref) { fprintf(stderr, "MISMATCH u8\n"); return 1; }
    }

  float fa[16 * 16], fb[16 * 16], fc[16 * 16] = {0};
  uint16_t ha[16 * 16], hb[16 * 16], ba[16 * 16], bb[16 * 16];
  float hc[16 * 16] = {0}, bc[16 * 16] = {0};
  for (int i = 0; i < 16 * 16; ++i) {
    fa[i] = (float)((i * 3 + 1) % 9 - 4) * 0.25f;
    fb[i] = (float)((i * 5 + 2) % 7 - 3) * 0.5f;
    ha[i] = coral_f32_to_f16(fa[i]);
    hb[i] = coral_f32_to_f16(fb[i]);
    ba[i] = coral_f32_to_bf16(fa[i]);
    bb[i] = coral_f32_to_bf16(fb[i]);
  }
  coral_zvt_accumulate_f32(fa, fb, fc);
  coral_zvt_accumulate_f16(ha, hb, hc);
  coral_zvt_accumulate_bf16(ba, bb, bc);
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 16; ++n) {
      float ref = 0.0f;
      for (int k = 0; k < 16; ++k) ref += fa[m * 16 + k] * fb[k * 16 + n];
      if (fc[m * 16 + n] != ref || hc[m * 16 + n] != ref || bc[m * 16 + n] != ref) {
        fprintf(stderr, "MISMATCH float/f16/bf16 (%d,%d)\n", m, n);
        return 1;
      }
    }
  printf("PASS HOST REF: Zvt K-major pack i8/u8(16x32x16) & f32/f16/bf16(16x16x16) exact diff=0\n");
  return 0;
}
#endif
```

### 6. `coral_zvt.S`（含 `i8 / u8 / f32 / f16 / bf16` 与 `vtmv.t.v` 预加载）

```asm
/* Coral Zvt bare-metal matrix tile microkernels (locked LLVM 24 Zvtbase ISA).
 *
 * Covers ALL Zve32f-legal Zvt compute variants + preload accumulator (vtmv.t.v):
 *   - coral_zvt_tile_i8_16x16x4          : signed INT8->INT32   (vtmms.tvv)
 *   - coral_zvt_tile_u8_16x16x4          : unsigned UINT8->INT32 (vtmmu.tvv)
 *   - coral_zvt_tile_f32_16x16x4         : FP32->FP32           (vtfmm.tvv)
 *   - coral_zvt_tile_f16_16x16x4         : FP16->FP32 altfmt    (vtfmm.alt.tvv)
 *   - coral_zvt_tile_bf16_16x16x4        : BF16->FP32 altfmt    (vtfmm.alt.tvv)
 *   - coral_zvt_tile_preload_f32_16x16x4 : preload C (vtmv.t.v) + vtfmm.tvv + vtmv.v.t
 *
 * Verified against llvm-zvt:
 *   -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
 *
 * Link-safety: does NOT export kernel_entry (safe for _RUNTIME_EXTRA_SRCS).
 */

.section .text.coral_zvt_tile_i8_16x16x4, "ax", @progbits
.global coral_zvt_tile_i8_16x16x4
.type coral_zvt_tile_i8_16x16x4, @function
coral_zvt_tile_i8_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  li        t0, 16419
  li        t1, 256
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle8.v    v8, (t3)
  vle8.v    v16, (t4)
  vtmms.tvv mt0, v8, v16
  addi      t3, t3, 16
  addi      t4, t4, 16
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_i8_16x16x4, .-coral_zvt_tile_i8_16x16x4

.section .text.coral_zvt_tile_u8_16x16x4, "ax", @progbits
.global coral_zvt_tile_u8_16x16x4
.type coral_zvt_tile_u8_16x16x4, @function
coral_zvt_tile_u8_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  li        t0, 16419
  li        t1, 256
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle8.v    v8, (t3)
  vle8.v    v16, (t4)
  vtmmu.tvv mt0, v8, v16
  addi      t3, t3, 16
  addi      t4, t4, 16
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_u8_16x16x4, .-coral_zvt_tile_u8_16x16x4

.section .text.coral_zvt_tile_f32_16x16x4, "ax", @progbits
.global coral_zvt_tile_f32_16x16x4
.type coral_zvt_tile_f32_16x16x4, @function
coral_zvt_tile_f32_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle32.v   v8, (t3)
  vle32.v   v16, (t4)
  vtfmm.tvv mt0, v8, v16
  addi      t3, t3, 64
  addi      t4, t4, 64
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_f32_16x16x4, .-coral_zvt_tile_f32_16x16x4

.section .text.coral_zvt_tile_f16_16x16x4, "ax", @progbits
.global coral_zvt_tile_f16_16x16x4
.type coral_zvt_tile_f16_16x16x4, @function
coral_zvt_tile_f16_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle16.v       v8, (t3)
  vle16.v       v16, (t4)
  vtfmm.alt.tvv mt0, v8, v16
  addi          t3, t3, 32
  addi          t4, t4, 32
  addi          t5, t5, -1
  bnez          t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_f16_16x16x4, .-coral_zvt_tile_f16_16x16x4

.section .text.coral_zvt_tile_bf16_16x16x4, "ax", @progbits
.global coral_zvt_tile_bf16_16x16x4
.type coral_zvt_tile_bf16_16x16x4, @function
coral_zvt_tile_bf16_16x16x4:
  j         coral_zvt_tile_f16_16x16x4
.size coral_zvt_tile_bf16_16x16x4, .-coral_zvt_tile_bf16_16x16x4

.section .text.coral_zvt_tile_preload_f32_16x16x4, "ax", @progbits
.global coral_zvt_tile_preload_f32_16x16x4
.type coral_zvt_tile_preload_f32_16x16x4, @function
coral_zvt_tile_preload_f32_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1

  /* Preload existing accumulator C into mt0 via vtmv.t.v (instead of vtzero) */
  li        t2, 0
  mv        t3, a2
  li        t1, 16
0:
  vle32.v   v4, (t3)
  vtmv.t.v  t2, v4
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 0b

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle32.v   v8, (t3)
  vle32.v   v16, (t4)
  vtfmm.tvv mt0, v8, v16
  addi      t3, t3, 64
  addi      t4, t4, 64
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_preload_f32_16x16x4, .-coral_zvt_tile_preload_f32_16x16x4
```

## 导航

- 上一节：[7.2 节：`coral.tile_mma` 目标计算方言与别名安全检查](02-coral-dialect.md)
- 下一节：[7.4 节：Zvt 端到端验收与收尾缺口](04-zvt-acceptance.md)
- 返回：[全书总目录](../../README.md)
