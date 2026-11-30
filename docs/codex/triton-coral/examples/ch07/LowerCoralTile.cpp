#include "LowerCoralTile.h"
#include "Coral.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;
using namespace mlir::coral;

namespace {

// 判断一个 memref 是否是独立的局部临时分配，确保三个 tile 缓冲互不相交。
bool isDistinctAllocation(Value value) {
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(value.getDefiningOp());
}

// 阶段 1 Pattern：bufferized linalg.matmul -> coral.tile_mma。
// 把硬件约束显式固化进 coral.tile_mma，便于在降级前统一做 Verifier 核对与指令调度分析。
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
    auto matches = [](Value v, ArrayRef<int64_t> shape, Type elem) {
      auto ty = dyn_cast<MemRefType>(v.getType());
      return ty && ty.getShape() == shape && ty.getLayout().isIdentity() &&
             !ty.getMemorySpace() && ty.getElementType() == elem;
    };

    auto i8 = rewriter.getIntegerType(8);
    auto i32 = rewriter.getI32Type();
    auto f16 = rewriter.getF16Type();
    auto f32 = rewriter.getF32Type();
    bool isZvtI8 = matches(a, {16, 32}, i8) && matches(b, {32, 16}, i8) &&
                   matches(c, {16, 16}, i32);
    bool isHalfF16 = matches(a, {16, 16}, f16) && matches(b, {16, 16}, f16) &&
                     matches(c, {16, 16}, f32);
    if (!isZvtI8 && !isHalfF16)
      return failure();

    // 只有确认三块缓冲来自不同的显式分配，才进入目标矩阵路径；其余保留通用循环降级。
    if (a == b || a == c || b == c ||
        !isDistinctAllocation(a) || !isDistinctAllocation(b) || !isDistinctAllocation(c))
      return rewriter.notifyMatchFailure(op, "coral.tile_mma requires disjoint tile buffers");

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
