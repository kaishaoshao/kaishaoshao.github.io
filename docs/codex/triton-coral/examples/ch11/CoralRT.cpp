#include "CoralRT.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include <cstdint>

#include "CoralRTDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "CoralRTTypes.cpp.inc"
#define GET_OP_CLASSES
#include "CoralRTOps.cpp.inc"

using namespace mlir;
using namespace mlir::coral::rt;

void CoralRTDialect::initialize() {
  addTypes<EventType>();
  addOperations<
#define GET_OP_LIST
#include "CoralRTOps.cpp.inc"
      >();
}

LogicalResult LaunchOp::verify() {
  auto dimensions = getGrid();
  if (dimensions.size() != 3)
    return emitOpError("requires a three-dimensional grid");
  uint32_t total = 1;
  for (int32_t dimension : dimensions) {
    if (dimension <= 0 || total > UINT32_MAX / uint32_t(dimension))
      return emitOpError("requires a nonempty grid with a 32-bit program count");
    total *= uint32_t(dimension);
  }
  if (getCoreMask() == 0 || getCoreMask() > 15)
    return emitOpError("requires a nonzero four-bit core mask");
  if (getArgs().size() != 4)
    return emitOpError("requires four v2 argument words for the queue lesson");
  auto deps = getDependencies();
  if (deps.size() > 2 || (deps.size() == 2 && deps[0] == deps[1]))
    return emitOpError("requires at most two distinct predecessor events");
  return success();
}

LogicalResult JoinOp::verify() {
  if (getLeft() == getRight())
    return emitOpError("requires two distinct events");
  return success();
}
