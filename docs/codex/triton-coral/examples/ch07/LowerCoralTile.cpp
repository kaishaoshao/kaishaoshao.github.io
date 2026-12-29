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
