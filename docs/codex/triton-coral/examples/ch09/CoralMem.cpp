#include "CoralMem.h"
#include "mlir/IR/Matchers.h"

#include "CoralMemDialect.cpp.inc"
#define GET_OP_CLASSES
#include "CoralMemOps.cpp.inc"

using namespace mlir;
using namespace mlir::coral::mem;

void CoralMemDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "CoralMemOps.cpp.inc"
      >();
}

LogicalResult CopyOp::verify() {
  StringRef from = getFromRegion(), to = getToRegion();
  if (!((from == "hbf" && to == "dram") ||
        (from == "dram" && to == "dtcm") ||
        (from == "dtcm" && to == "dram")))
    return emitOpError("requires an HBF-to-DRAM or DRAM/DTCM route");
  int64_t bytes = getBytesAttr().getInt();
  if (bytes <= 0 || bytes % 4)
    return emitOpError("requires a nonzero four-byte-aligned span");
  bool privateSide = from == "dtcm" || to == "dtcm";
  auto owner = getOwner();
  if (privateSide != owner.has_value() || (owner && *owner > 3))
    return emitOpError("requires a valid owner exactly when using DTCM");
  auto deps = getDependencies();
  if (deps.size() > 2 || (deps.size() == 2 && deps[0] == deps[1]))
    return emitOpError("requires at most two distinct predecessor events");
  for (Value address : {getSource(), getTarget()}) {
    IntegerAttr constant;
    if (matchPattern(address, m_Constant(&constant)) && constant.getInt() % 4)
      return emitOpError("requires four-byte-aligned addresses");
  }
  return success();
}
