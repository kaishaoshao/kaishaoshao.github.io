#include "TritonStructured.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::tts;

#include "TritonStructuredDialect.cpp.inc"

void TritonStructuredDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TritonStructuredOps.cpp.inc"
      >();
}

static LogicalResult verifyDynamicCount(Operation *op, StringRef field,
                                        ArrayRef<int64_t> statics,
                                        size_t dynamicCount) {
  size_t expectedDynamic = 0;
  for (int64_t v : statics) {
    if (ShapedType::isDynamic(v))
      ++expectedDynamic;
  }
  if (expectedDynamic != dynamicCount)
    return op->emitOpError() << field << " expects " << expectedDynamic
                             << " dynamic SSA operands, got " << dynamicCount;
  return success();
}

LogicalResult MakeTensorPtrOp::verify() {
  auto resTy = dyn_cast<MemRefType>(getResult().getType());
  if (!resTy)
    return emitOpError("result must be a ranked memref");
  const size_t rank = static_cast<size_t>(resTy.getRank());
  if (getStaticSizes().size() != rank || getStaticStrides().size() != rank ||
      getStaticOffsets().size() != rank || getOrder().size() != rank)
    return emitOpError("static_sizes/strides/offsets/order must match result rank");
  if (failed(verifyDynamicCount(*this, "sizes", getStaticSizes(), getSizes().size())) ||
      failed(verifyDynamicCount(*this, "strides", getStaticStrides(), getStrides().size())) ||
      failed(verifyDynamicCount(*this, "offsets", getStaticOffsets(), getOffsets().size())))
    return failure();
  if (!getShape().empty() && getShape().size() != rank)
    return emitOpError("parent shape must be empty or match result rank");
  return success();
}

LogicalResult LoadOp::verify() {
  auto ptrTy = dyn_cast<MemRefType>(getPtr().getType());
  auto resTy = dyn_cast<RankedTensorType>(getResult().getType());
  if (!ptrTy || !resTy)
    return emitOpError("requires ranked memref pointer and ranked tensor result");
  if (ptrTy.getElementType() != resTy.getElementType())
    return emitOpError("pointer element type must match result tensor element type");
  if (!getStaticMaskDims().empty() &&
      static_cast<int64_t>(getStaticMaskDims().size()) != resTy.getRank())
    return emitOpError("static_mask_dims length must be 0 or match result rank");
  if (failed(verifyDynamicCount(*this, "mask_dims", getStaticMaskDims(), getMaskDims().size())))
    return failure();
  if (Value other = getOther()) {
    if (other.getType() != resTy.getElementType())
      return emitOpError("other fill value type must match result element type");
  }
  return success();
}

LogicalResult StoreOp::verify() {
  auto ptrTy = dyn_cast<MemRefType>(getPtr().getType());
  auto valTy = dyn_cast<RankedTensorType>(getValue().getType());
  if (!ptrTy || !valTy)
    return emitOpError("requires ranked memref pointer and ranked tensor value");
  if (ptrTy.getElementType() != valTy.getElementType())
    return emitOpError("pointer element type must match stored tensor element type");
  if (!getStaticMaskDims().empty() &&
      static_cast<int64_t>(getStaticMaskDims().size()) != valTy.getRank())
    return emitOpError("static_mask_dims length must be 0 or match value rank");
  return verifyDynamicCount(*this, "mask_dims", getStaticMaskDims(), getMaskDims().size());
}

LogicalResult GetStructuredStateOp::verify() {
  if (getStructured().getType() != getInput().getType())
    return emitOpError("structured result type must match input type");
  if (getOffsets().size() != getStrides().size())
    return emitOpError("offsets and strides result counts must match");
  return success();
}

LogicalResult GatherOp::verify() {
  auto ptrTy = dyn_cast<MemRefType>(getPtr().getType());
  auto offTy = dyn_cast<RankedTensorType>(getOffsets().getType());
  auto resTy = dyn_cast<RankedTensorType>(getResult().getType());
  if (!ptrTy || !offTy || !resTy)
    return emitOpError("requires ranked memref ptr, ranked offsets tensor, and ranked result");
  if (offTy.getShape() != resTy.getShape())
    return emitOpError("offsets shape must match result shape");
  if (ptrTy.getElementType() != resTy.getElementType())
    return emitOpError("pointer element type must match result element type");
  if (Value mask = getMask()) {
    auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskTy || !maskTy.getElementType().isInteger(1) || maskTy.getShape() != resTy.getShape())
      return emitOpError("mask must be an i1 tensor matching result shape");
  }
  if (Value other = getOther()) {
    if (other.getType() != resTy.getElementType())
      return emitOpError("other value type must match result element type");
  }
  return success();
}

LogicalResult ScatterOp::verify() {
  auto ptrTy = dyn_cast<MemRefType>(getPtr().getType());
  auto offTy = dyn_cast<RankedTensorType>(getOffsets().getType());
  auto valTy = dyn_cast<RankedTensorType>(getValue().getType());
  if (!ptrTy || !offTy || !valTy)
    return emitOpError("requires ranked memref ptr, ranked offsets tensor, and ranked value");
  if (offTy.getShape() != valTy.getShape())
    return emitOpError("offsets shape must match value shape");
  if (ptrTy.getElementType() != valTy.getElementType())
    return emitOpError("pointer element type must match value element type");
  if (Value mask = getMask()) {
    auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskTy || !maskTy.getElementType().isInteger(1) || maskTy.getShape() != valTy.getShape())
      return emitOpError("mask must be an i1 tensor matching value shape");
  }
  return success();
}

#define GET_OP_CLASSES
#include "TritonStructuredOps.cpp.inc"
