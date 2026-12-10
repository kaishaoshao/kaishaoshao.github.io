#ifndef CORAL_TUTORIAL_LOWER_CONTROL_PLAN_H
#define CORAL_TUTORIAL_LOWER_CONTROL_PLAN_H
#include "llvm/ADT/StringMap.h"
#include "mlir/Support/LLVM.h"

namespace mlir::func { class FuncOp; }
namespace mlir::coral {
LogicalResult lowerSerialControlPlan(func::FuncOp function,
                                     const llvm::StringMap<unsigned> &kernelIds);
}
#endif
