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

// 判定根缓冲是否属于可明确区分的独立来源（局部 alloc/alloca 或独立函数形参）。
bool isKnownOrigin(Value root) {
  if (isa<BlockArgument>(root))
    return true;
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(root.getDefiningOp());
}

// 确认输出累加缓冲 C 的根来源不与 A 或 B 别名（允许 A==B 做自乘 A*A，但禁止 C 覆写输入）。
bool hasSafeNonAliasingAcc(Value a, Value b, Value c) {
  Value rootA = unwrapMemRefOrigin(a);
  Value rootB = unwrapMemRefOrigin(b);
  Value rootC = unwrapMemRefOrigin(c);
  if (!isKnownOrigin(rootA) || !isKnownOrigin(rootB) || !isKnownOrigin(rootC))
    return false;
  // 若任一输入与 C 共享底层缓冲（即便经过不同 subview/cast），一律拒绝进入 tile_mma。
  if (rootC == rootA || rootC == rootB)
    return false;
  return true;
}

// 校验二维静态形状 memref 是否为紧凑行主序布局（identity 或紧凑 strided 视图）。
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
// 优化后支持：
//   1) 独立 alloc/alloca、函数参数以及穿透 subview/cast/reshape 的紧凑行主序 tile；
//   2) 允许 A * A 自乘，但通过根缓冲别名分析严格禁止 C 与 A/B 共享底层缓冲。
struct LinalgMatmulToCoralTile : OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    auto inputs = op.getInputs();
    auto outputs = op.getOutputs();
    if (!op.hasPureBufferSemantics() || inputs.size() != 2 || outputs.size() != 1 ||
        !linalg::MatmulOp::isDefaultIndexingMaps(op.getIndexingMaps()) ||
        op.getCast() != linalg::TypeFn::cast_signed)
      return failure();

    Value a = inputs[0], b = inputs[1], c = outputs[0];
    auto i8 = rewriter.getIntegerType(8);
    auto i32 = rewriter.getI32Type();
    auto f16 = rewriter.getF16Type();
    auto f32 = rewriter.getF32Type();
    bool isZvtI8 = matchesContiguousTile(a, {16, 32}, i8) &&
                   matchesContiguousTile(b, {32, 16}, i8) &&
                   matchesContiguousTile(c, {16, 16}, i32);
    bool isHalfF16 = matchesContiguousTile(a, {16, 16}, f16) &&
                     matchesContiguousTile(b, {16, 16}, f16) &&
                     matchesContiguousTile(c, {16, 16}, f32);
    if (!isZvtI8 && !isHalfF16)
      return failure();

    if (!hasSafeNonAliasingAcc(a, b, c))
      return rewriter.notifyMatchFailure(
          op, "coral.tile_mma requires known non-aliasing accumulator origin");

    // 构造 coral.tile_mma，保留有符号乘法属性供下游校验与代码生成读取。
    rewriter.replaceOpWithNewOp<TileMmaOp>(
        op, a, b, c, rewriter.getBoolAttr(true), rewriter.getBoolAttr(true));
    return success();
  }
};

// 阶段 2 Pattern：coral.tile_mma -> func.call @coral_zvt_accumulate_i8 / @coral_accumulate_f16。
// 后续若需要跳过 C 微内核、直接生成内联 Zvt LLVM intrinsic，只需替换这一条 Pattern。
struct CoralTileToDeviceCall : OpRewritePattern<TileMmaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TileMmaOp op,
                                PatternRewriter &rewriter) const override {
    Value a = op.getLhs(), b = op.getRhs(), c = op.getAcc();
    auto aTy = cast<MemRefType>(a.getType());
    StringRef callee = aTy.getElementType().isSignlessInteger(8)
                           ? "coral_zvt_accumulate_i8"
                           : "coral_accumulate_f16";

    auto module = op->getParentOfType<ModuleOp>();
    Location loc = op.getLoc();
    auto fnType = rewriter.getFunctionType({a.getType(), b.getType(), c.getType()}, {});

    // 在模块顶层查找或插入私有外部函数声明，并加 llvm.emit_c_interface 生成 C 描述符包装。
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
    return "Lift validated bufferized linalg.matmul ops to coral.tile_mma";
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
    return "Lower coral.tile_mma ops to Zvt/FP16 device microkernel calls";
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
