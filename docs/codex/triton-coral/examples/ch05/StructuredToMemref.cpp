#include "StructuredToMemref.h"
#include "TritonStructured.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::tts {

namespace {

static SmallVector<OpFoldResult> buildMixed(ArrayRef<int64_t> statics,
                                            ValueRange dynamics,
                                            OpBuilder &builder) {
  SmallVector<OpFoldResult> out;
  size_t dynIdx = 0;
  for (int64_t v : statics) {
    if (ShapedType::isDynamic(v))
      out.push_back(dynamics[dynIdx++]);
    else
      out.push_back(builder.getIndexAttr(v));
  }
  return out;
}

static Value toIndex(OpFoldResult ofr, Location loc, OpBuilder &builder) {
  if (auto v = dyn_cast<Value>(ofr))
    return v;
  return arith::ConstantIndexOp::create(
      builder, loc, cast<IntegerAttr>(cast<Attribute>(ofr)).getInt());
}

// 1. tts.make_tptr -> memref.reinterpret_cast (explicit base + linear offset + sizes + strides)
struct LowerMakeTensorPtr : OpConversionPattern<MakeTensorPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MakeTensorPtrOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resTy = cast<MemRefType>(op.getResult().getType());
    auto sizes = buildMixed(op.getStaticSizes(), adaptor.getSizes(), rewriter);
    auto strides = buildMixed(op.getStaticStrides(), adaptor.getStrides(), rewriter);
    auto offsets = buildMixed(op.getStaticOffsets(), adaptor.getOffsets(), rewriter);

    // Linearize multi-dim starting offset: linearOffset = sum_d (offsets[d] * strides[d]).
    Value linearOff = arith::ConstantIndexOp::create(rewriter, loc, 0);
    for (size_t d = 0; d < offsets.size(); ++d) {
      Value term = arith::MulIOp::create(rewriter, loc, toIndex(offsets[d], loc, rewriter),
                                         toIndex(strides[d], loc, rewriter));
      linearOff = arith::AddIOp::create(rewriter, loc, linearOff, term);
    }

    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
        op, resTy, adaptor.getBase(), OpFoldResult(linearOff), sizes, strides);
    return success();
  }
};

// 2. tts.load -> full bufferization.to_tensor OR masked subview + linalg.fill(other) + insert_slice
struct LowerStructuredLoad : OpConversionPattern<LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(LoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resTy = cast<RankedTensorType>(op.getResult().getType());

    // Unmasked fast path: directly view memref as tensor (zero copy).
    if (op.getStaticMaskDims().empty()) {
      rewriter.replaceOpWithNewOp<bufferization::ToTensorOp>(
          op, resTy, adaptor.getPtr(), /*restrict=*/true, /*writable=*/false);
      return success();
    }

    // Masked tail path: allocate tile tensor, fill with `other` (or 0), then copy ONLY valid subview.
    auto maskDims = buildMixed(op.getStaticMaskDims(), adaptor.getMaskDims(), rewriter);
    SmallVector<OpFoldResult> zeros(resTy.getRank(), rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> ones(resTy.getRank(), rewriter.getIndexAttr(1));

    Value empty = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), resTy.getElementType());
    Value fillVal = adaptor.getOther();
    if (!fillVal) {
      TypedAttr zeroAttr = rewriter.getZeroAttr(resTy.getElementType());
      fillVal = arith::ConstantOp::create(rewriter, loc, zeroAttr);
    }
    Value filled = linalg::FillOp::create(rewriter, loc, fillVal, empty).getResult(0);

    auto subview = memref::SubViewOp::create(rewriter, loc, adaptor.getPtr(), zeros, maskDims, ones);
    auto subTy = RankedTensorType::get(cast<MemRefType>(subview.getType()).getShape(),
                                       resTy.getElementType());
    Value loadedSlice = bufferization::ToTensorOp::create(
        rewriter, loc, subTy, subview.getResult(), /*restrict=*/true, /*writable=*/false);
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        op, loadedSlice, filled, zeros, maskDims, ones);
    return success();
  }
};

// 3. tts.store -> memref.subview (for valid mask_dims) + tensor.extract_slice + materialize_in_destination
struct LowerStructuredStore : OpConversionPattern<StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto valTy = cast<RankedTensorType>(op.getValue().getType());
    Value dstMem = adaptor.getPtr();
    Value srcTensor = adaptor.getValue();

    if (!op.getStaticMaskDims().empty()) {
      auto maskDims = buildMixed(op.getStaticMaskDims(), adaptor.getMaskDims(), rewriter);
      SmallVector<OpFoldResult> zeros(valTy.getRank(), rewriter.getIndexAttr(0));
      SmallVector<OpFoldResult> ones(valTy.getRank(), rewriter.getIndexAttr(1));
      dstMem = memref::SubViewOp::create(rewriter, loc, dstMem, zeros, maskDims, ones).getResult();
      srcTensor = tensor::ExtractSliceOp::create(rewriter, loc, srcTensor, zeros, maskDims, ones)
                      .getResult();
    }

    rewriter.replaceOpWithNewOp<bufferization::MaterializeInDestinationOp>(
        op, TypeRange{}, srcTensor, dstMem, /*restrict=*/true, /*writable=*/true);
    return success();
  }
};

// 4. tts.gather -> explicit scf.for + scf.if(mask) + memref.load (zero out-of-bounds read)
struct LowerStructuredGather : OpConversionPattern<GatherOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(GatherOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resTy = cast<RankedTensorType>(op.getResult().getType());
    if (resTy.getRank() != 1 || !resTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "Coral gather lowering expects static 1D tensor");

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value cN = arith::ConstantIndexOp::create(rewriter, loc, resTy.getDimSize(0));
    Value init = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), resTy.getElementType());
    Value fallback = adaptor.getOther();
    if (!fallback)
      fallback = arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(resTy.getElementType()));

    auto loop = scf::ForOp::create(
        rewriter, loc, c0, cN, c1, ValueRange{init},
        [&](OpBuilder &b, Location bodyLoc, Value iv, ValueRange iterArgs) {
          Value rawIdx = tensor::ExtractOp::create(b, bodyLoc, adaptor.getOffsets(), ValueRange{iv});
          Value idx = rawIdx.getType().isIndex()
                          ? rawIdx
                          : arith::IndexCastOp::create(b, bodyLoc, b.getIndexType(), rawIdx).getResult();
          Value elem;
          if (Value maskTensor = adaptor.getMask()) {
            Value cond = tensor::ExtractOp::create(b, bodyLoc, maskTensor, ValueRange{iv});
            auto ifOp = scf::IfOp::create(
                b, bodyLoc, cond,
                [&](OpBuilder &tb, Location tLoc) {
                  Value loaded = memref::LoadOp::create(tb, tLoc, adaptor.getPtr(), ValueRange{idx});
                  scf::YieldOp::create(tb, tLoc, loaded);
                },
                [&](OpBuilder &eb, Location eLoc) {
                  scf::YieldOp::create(eb, eLoc, fallback);
                });
            elem = ifOp.getResult(0);
          } else {
            elem = memref::LoadOp::create(b, bodyLoc, adaptor.getPtr(), ValueRange{idx});
          }
          Value updated = tensor::InsertOp::create(b, bodyLoc, elem, iterArgs[0], ValueRange{iv});
          scf::YieldOp::create(b, bodyLoc, updated);
        });

    rewriter.replaceOp(op, loop.getResults());
    return success();
  }
};

// 5. tts.scatter -> explicit scf.for + scf.if(mask) + memref.store (zero out-of-bounds write)
struct LowerStructuredScatter : OpConversionPattern<ScatterOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(ScatterOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto valTy = cast<RankedTensorType>(op.getValue().getType());
    if (valTy.getRank() != 1 || !valTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "Coral scatter lowering expects static 1D tensor");

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value cN = arith::ConstantIndexOp::create(rewriter, loc, valTy.getDimSize(0));

    scf::ForOp::create(
        rewriter, loc, c0, cN, c1, ValueRange{},
        [&](OpBuilder &b, Location bodyLoc, Value iv, ValueRange) {
          Value rawIdx = tensor::ExtractOp::create(b, bodyLoc, adaptor.getOffsets(), ValueRange{iv});
          Value idx = rawIdx.getType().isIndex()
                          ? rawIdx
                          : arith::IndexCastOp::create(b, bodyLoc, b.getIndexType(), rawIdx).getResult();
          Value val = tensor::ExtractOp::create(b, bodyLoc, adaptor.getValue(), ValueRange{iv});
          if (Value maskTensor = adaptor.getMask()) {
            Value cond = tensor::ExtractOp::create(b, bodyLoc, maskTensor, ValueRange{iv});
            scf::IfOp::create(
                b, bodyLoc, cond,
                [&](OpBuilder &tb, Location tLoc) {
                  memref::StoreOp::create(tb, tLoc, val, adaptor.getPtr(), ValueRange{idx});
                  scf::YieldOp::create(tb, tLoc);
                });
          } else {
            memref::StoreOp::create(b, bodyLoc, val, adaptor.getPtr(), ValueRange{idx});
          }
          scf::YieldOp::create(b, bodyLoc);
        });

    rewriter.eraseOp(op);
    return success();
  }
};

struct StructuredToMemrefPass
    : PassWrapper<StructuredToMemrefPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StructuredToMemrefPass)

  StringRef getArgument() const final { return "coral-structured-to-memref"; }
  StringRef getDescription() const final {
    return "Lower complete 6-Op TTS dialect into MemRef, Tensor, Linalg, SCF, and Bufferization";
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    ConversionTarget target(*ctx);
    target.addIllegalDialect<TritonStructuredDialect>();
    target.addLegalDialect<arith::ArithDialect, bufferization::BufferizationDialect,
                           linalg::LinalgDialect, memref::MemRefDialect,
                           scf::SCFDialect, tensor::TensorDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<LowerMakeTensorPtr, LowerStructuredLoad, LowerStructuredStore,
                 LowerStructuredGather, LowerStructuredScatter>(ctx);

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createStructuredToMemrefPass() {
  return std::make_unique<StructuredToMemrefPass>();
}

} // namespace mlir::tts
