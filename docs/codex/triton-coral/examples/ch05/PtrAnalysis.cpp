#include "PtrAnalysis.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::tts {

namespace {

static Value toIndexValue(OpFoldResult ofr, Location loc, OpBuilder &builder) {
  if (auto val = dyn_cast<Value>(ofr)) {
    if (val.getType().isIndex())
      return val;
    return arith::IndexCastOp::create(builder, loc, builder.getIndexType(), val);
  }
  int64_t cst = cast<IntegerAttr>(cast<Attribute>(ofr)).getInt();
  return arith::ConstantIndexOp::create(builder, loc, cst);
}

static OpFoldResult addOFR(OpFoldResult a, OpFoldResult b, Location loc, OpBuilder &builder) {
  auto ca = getConstantIntValue(a);
  auto cb = getConstantIntValue(b);
  if (ca && cb)
    return builder.getIndexAttr(*ca + *cb);
  if (ca && *ca == 0)
    return b;
  if (cb && *cb == 0)
    return a;
  return arith::AddIOp::create(builder, loc, toIndexValue(a, loc, builder),
                               toIndexValue(b, loc, builder))
      .getResult();
}

static OpFoldResult mulOFR(OpFoldResult a, OpFoldResult b, Location loc, OpBuilder &builder) {
  auto ca = getConstantIntValue(a);
  auto cb = getConstantIntValue(b);
  if (ca && cb)
    return builder.getIndexAttr(*ca * *cb);
  if ((ca && *ca == 0) || (cb && *cb == 0))
    return builder.getIndexAttr(0);
  if (ca && *ca == 1)
    return b;
  if (cb && *cb == 1)
    return a;
  return arith::MulIOp::create(builder, loc, toIndexValue(a, loc, builder),
                               toIndexValue(b, loc, builder))
      .getResult();
}

static void splitStaticDynamic(ArrayRef<OpFoldResult> ofrs,
                               SmallVectorImpl<int64_t> &statics,
                               SmallVectorImpl<Value> &dynamics,
                               Location loc, OpBuilder &builder) {
  statics.clear();
  dynamics.clear();
  for (OpFoldResult ofr : ofrs) {
    if (auto cst = getConstantIntValue(ofr)) {
      statics.push_back(*cst);
    } else {
      statics.push_back(ShapedType::kDynamic);
      dynamics.push_back(toIndexValue(ofr, loc, builder));
    }
  }
}

} // namespace

LogicalResult PtrState::addState(const PtrState &lhs, const PtrState &rhs,
                                 Location loc, OpBuilder &builder) {
  if (!lhs.structured || !rhs.structured || lhs.getRank() != rhs.getRank()) {
    structured = false;
    return failure();
  }
  if (lhs.source && rhs.source) {
    // Adding two independent base pointers is non-affine -> fallback to gather/scatter.
    structured = false;
    return failure();
  }
  source = lhs.source ? lhs.source : rhs.source;
  sizes = lhs.sizes;
  order = lhs.order;
  shape = !lhs.shape.empty() ? lhs.shape : rhs.shape;
  offsets.clear();
  strides.clear();
  for (int64_t d = 0; d < lhs.getRank(); ++d) {
    offsets.push_back(addOFR(lhs.offsets[d], rhs.offsets[d], loc, builder));
    strides.push_back(addOFR(lhs.strides[d], rhs.strides[d], loc, builder));
  }
  structured = true;
  return success();
}

LogicalResult PtrState::mulScalar(const PtrState &lhs, OpFoldResult scale,
                                  Location loc, OpBuilder &builder) {
  if (!lhs.structured || lhs.source) {
    structured = false;
    return failure();
  }
  source = Value();
  sizes = lhs.sizes;
  order = lhs.order;
  offsets.clear();
  strides.clear();
  for (int64_t d = 0; d < lhs.getRank(); ++d) {
    offsets.push_back(mulOFR(lhs.offsets[d], scale, loc, builder));
    strides.push_back(mulOFR(lhs.strides[d], scale, loc, builder));
  }
  structured = true;
  return success();
}

void PtrState::expandDim(int64_t axis, OpBuilder &builder) {
  auto one = builder.getIndexAttr(1);
  auto zero = builder.getIndexAttr(0);
  sizes.insert(sizes.begin() + axis, one);
  offsets.insert(offsets.begin() + axis, zero);
  strides.insert(strides.begin() + axis, zero);
  order.clear();
  for (int32_t d = static_cast<int32_t>(sizes.size()) - 1; d >= 0; --d)
    order.push_back(d);
}

LogicalResult PtrState::broadcastTo(ArrayRef<int64_t> targetShape, OpBuilder &builder) {
  if (!structured || static_cast<int64_t>(targetShape.size()) != getRank()) {
    structured = false;
    return failure();
  }
  for (int64_t d = 0; d < getRank(); ++d) {
    auto cur = getConstantIntValue(sizes[d]);
    if (cur && *cur == 1 && targetShape[d] > 1) {
      sizes[d] = builder.getIndexAttr(targetShape[d]);
      strides[d] = builder.getIndexAttr(0); // Broadcast dim has zero memory stride.
    } else if (!cur || *cur != targetShape[d]) {
      structured = false;
      return failure();
    }
  }
  return success();
}

MakeTensorPtrOp PtrState::createMakeTensorPtrOp(Location loc, OpBuilder &builder) const {
  SmallVector<int64_t> staticSizes, staticStrides, staticOffsets;
  SmallVector<Value> dynSizes, dynStrides, dynOffsets, dynShape;
  splitStaticDynamic(sizes, staticSizes, dynSizes, loc, builder);
  splitStaticDynamic(strides, staticStrides, dynStrides, loc, builder);
  splitStaticDynamic(offsets, staticOffsets, dynOffsets, loc, builder);
  for (OpFoldResult s : shape)
    dynShape.push_back(toIndexValue(s, loc, builder));

  auto baseTy = cast<MemRefType>(source.getType());
  auto layout = StridedLayoutAttr::get(
      builder.getContext(), ShapedType::kDynamic, staticStrides);
  auto resTy = MemRefType::get(staticSizes, baseTy.getElementType(), layout,
                               baseTy.getMemorySpace());

  SmallVector<int32_t> ord = order;
  if (ord.empty()) {
    for (int32_t d = static_cast<int32_t>(staticSizes.size()) - 1; d >= 0; --d)
      ord.push_back(d);
  }
  return MakeTensorPtrOp::create(
      builder, loc, resTy, source, dynSizes, dynStrides, dynOffsets, dynShape,
      builder.getDenseI64ArrayAttr(staticSizes),
      builder.getDenseI64ArrayAttr(staticStrides),
      builder.getDenseI64ArrayAttr(staticOffsets),
      builder.getDenseI32ArrayAttr(ord));
}

LogicalResult MaskState::analyzePrefixBound(OpFoldResult start, int64_t tileSize,
                                            OpFoldResult bound, Location loc,
                                            OpBuilder &builder) {
  if (tileSize <= 0) {
    structured = false;
    return failure();
  }
  // valid = clamp(bound - start, 0, tileSize)
  Value vStart = toIndexValue(start, loc, builder);
  Value vBound = toIndexValue(bound, loc, builder);
  Value vZero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value vTile = arith::ConstantIndexOp::create(builder, loc, tileSize);
  Value diff = arith::SubIOp::create(builder, loc, vBound, vStart);
  Value nonNeg = arith::MaxSIOp::create(builder, loc, diff, vZero);
  Value clamped = arith::MinSIOp::create(builder, loc, nonNeg, vTile);
  dims = {clamped};
  structured = true;
  return success();
}

LogicalResult MaskState::analyzeAnd(const MaskState &lhs, const MaskState &rhs,
                                    Location loc, OpBuilder &builder) {
  if (!lhs.isStructured() || !rhs.isStructured() || lhs.dims.size() != rhs.dims.size()) {
    structured = false;
    return failure();
  }
  dims.clear();
  for (size_t d = 0; d < lhs.dims.size(); ++d) {
    Value a = toIndexValue(lhs.dims[d], loc, builder);
    Value b = toIndexValue(rhs.dims[d], loc, builder);
    dims.push_back(arith::MinSIOp::create(builder, loc, a, b).getResult());
  }
  structured = true;
  return success();
}

LogicalResult resolveLoopStructuredState(GetStructuredStateOp op, Value structured,
                                         ValueRange offsets, ValueRange strides,
                                         PatternRewriter &rewriter) {
  if (structured.getType() != op.getStructured().getType() ||
      !llvm::equal(offsets.getTypes(), op.getOffsets().getTypes()) ||
      !llvm::equal(strides.getTypes(), op.getStrides().getTypes()))
    return rewriter.notifyMatchFailure(op, "inconsistent loop structured pointer state");
  SmallVector<Value> replacements{structured};
  llvm::append_range(replacements, offsets);
  llvm::append_range(replacements, strides);
  rewriter.replaceOp(op, replacements);
  return success();
}

} // namespace mlir::tts
