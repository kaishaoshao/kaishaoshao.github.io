#ifndef CORAL_TUTORIAL_PORTABLE_WORKLOAD_CALLS_H
#define CORAL_TUTORIAL_PORTABLE_WORKLOAD_CALLS_H
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::coral {
enum class WorkloadLeaf { Softmax, Dropout, LayerNorm };
FailureOr<Value> emitPortableWorkloadCall(Operation *source, WorkloadLeaf leaf,
                                          ValueRange args, RewriterBase &rewriter);
} // namespace mlir::triton::coral
#endif
