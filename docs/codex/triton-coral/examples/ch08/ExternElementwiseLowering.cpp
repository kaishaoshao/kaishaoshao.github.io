// 完整可编译参考实现：将 tt.extern_elementwise（来自 libdevice.py）分别降级到：
//   1) triton-shared / Linalg 结构化主线（linalg.generic + func.call @expf/@asinf/@__coral_*）；
//   2) Ch02–Ch03 标量直降主线（llvm.call @expf/@asinf/@__coral_*）。
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::coral {
namespace tt = mlir::triton;

namespace {

// 在模块顶层查找或插入私有外部函数声明 `func.func private @symbol(args...) -> res`。
static FailureOr<func::FuncOp> getOrDeclareFunc(ModuleOp module, Location loc,
                                                StringRef symbol,
                                                FunctionType fnType,
                                                OpBuilder &builder) {
  if (Operation *existing = module.lookupSymbol(symbol)) {
    auto fn = dyn_cast<func::FuncOp>(existing);
    if (!fn || fn.getFunctionType() != fnType)
      return failure();
    return fn;
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto fn = func::FuncOp::create(builder, loc, symbol, fnType);
  fn.setPrivate();
  return fn;
}

// 路线 1（适配 triton-shared / Ch05 结构化 Linalg 主线）：
// 将张量或标量 tt.extern_elementwise 降成 linalg.generic + func.call @expf/@asinf/@__coral_*。
struct ExternElementwiseToLinalg : OpConversionPattern<tt::ExternElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ExternElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    StringRef symbol = op.getSymbol();
    if (symbol.empty())
      return rewriter.notifyMatchFailure(op, "extern_elementwise missing symbol");

    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    if (!module)
      return failure();

    Type resTy = op.getResult().getType();

    // 情况 A：纯标量调用 -> 直接替换为 func.call @symbol(...)。
    if (!isa<RankedTensorType>(resTy)) {
      SmallVector<Type> argTypes(adaptor.getSrcs().getTypes());
      auto fnType = rewriter.getFunctionType(argTypes, {resTy});
      if (failed(getOrDeclareFunc(module, loc, symbol, fnType, rewriter)))
        return rewriter.notifyMatchFailure(op, "conflicting extern declaration");
      rewriter.replaceOpWithNewOp<func::CallOp>(op, symbol, TypeRange{resTy},
                                                adaptor.getSrcs());
      return success();
    }

    // 情况 B：张量逐元素调用 -> 构造 linalg.generic，循环体内对每个标量元素调 func.call。
    auto tensorResTy = cast<RankedTensorType>(resTy);
    if (!tensorResTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "expected static-shape tensor");

    SmallVector<Type> elemArgTypes;
    for (Value src : adaptor.getSrcs()) {
      auto srcTensor = dyn_cast<RankedTensorType>(src.getType());
      if (!srcTensor || srcTensor.getShape() != tensorResTy.getShape())
        return rewriter.notifyMatchFailure(op, "mismatched operand tensor shape");
      elemArgTypes.push_back(srcTensor.getElementType());
    }
    Type elemResTy = tensorResTy.getElementType();
    auto fnType = rewriter.getFunctionType(elemArgTypes, {elemResTy});
    if (failed(getOrDeclareFunc(module, loc, symbol, fnType, rewriter)))
      return rewriter.notifyMatchFailure(op, "conflicting extern declaration");

    unsigned rank = tensorResTy.getRank();
    AffineMap idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> indexingMaps(adaptor.getSrcs().size() + 1, idMap);
    SmallVector<utils::IteratorType> iterTypes(rank, utils::IteratorType::parallel);

    Value emptyOut = tensor::EmptyOp::create(rewriter, loc, tensorResTy.getShape(),
                                             elemResTy);
    auto generic = linalg::GenericOp::create(
        rewriter, loc, TypeRange{tensorResTy}, adaptor.getSrcs(),
        ValueRange{emptyOut}, indexingMaps, iterTypes,
        [&](OpBuilder &nested, Location bodyLoc, ValueRange blockArgs) {
          // blockArgs 前 N 个对应输入标量元素，最后一个是输出槽占位。
          ValueRange callInputs = blockArgs.drop_back(1);
          auto call = func::CallOp::create(nested, bodyLoc, symbol,
                                           TypeRange{elemResTy}, callInputs);
          linalg::YieldOp::create(nested, bodyLoc, call.getResults());
        });

    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

// 路线 2（适配 Ch02–Ch03 直接 LLVM 标量主线）：
// 将标量 tt.extern_elementwise 直接降为 llvm.call @symbol(...)。
struct ExternElementwiseToLLVM : OpConversionPattern<tt::ExternElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ExternElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<RankedTensorType>(op.getResult().getType()))
      return rewriter.notifyMatchFailure(op, "scalarize 1D tensor before LLVM lowering");

    StringRef symbol = op.getSymbol();
    if (symbol.empty())
      return rewriter.notifyMatchFailure(op, "extern_elementwise missing symbol");

    auto module = op->getParentOfType<ModuleOp>();
    if (!module)
      return failure();

    Type resTy = getTypeConverter()->convertType(op.getResult().getType());
    if (!resTy)
      return failure();
    SmallVector<Type> argTypes(adaptor.getSrcs().getTypes());
    auto llvmFnTy = LLVM::LLVMFunctionType::get(resTy, argTypes, /*isVarArg=*/false);

    if (Operation *existing = module.lookupSymbol(symbol)) {
      auto fn = dyn_cast<LLVM::LLVMFuncOp>(existing);
      if (!fn || fn.getFunctionType() != llvmFnTy)
        return rewriter.notifyMatchFailure(op, "conflicting LLVM extern declaration");
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      LLVM::LLVMFuncOp::create(rewriter, op.getLoc(), symbol, llvmFnTy,
                               LLVM::Linkage::External);
    }

    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, TypeRange{resTy}, SymbolRefAttr::get(rewriter.getContext(), symbol),
        adaptor.getSrcs());
    return success();
  }
};

} // namespace

void populateExternElementwiseToLinalgPatterns(TypeConverter &converter,
                                               RewritePatternSet &patterns) {
  patterns.add<ExternElementwiseToLinalg>(converter, patterns.getContext());
}

void populateExternElementwiseToLLVMPatterns(TypeConverter &converter,
                                             RewritePatternSet &patterns) {
  patterns.add<ExternElementwiseToLLVM>(converter, patterns.getContext());
}

} // namespace mlir::triton::coral
