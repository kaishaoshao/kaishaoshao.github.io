#ifndef CORAL_TRITON_TO_STRUCTURED_H
#define CORAL_TRITON_TO_STRUCTURED_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::tts {

/// Convert real 1D Triton TTIR kernels (tt.func, tt.make_range, tt.splat,
/// tt.addptr, tt.load, tt.store, arith/math elementwise ops) into standard
/// func.func + tts.{make_tptr,load,store} + linalg.generic + tensor ops so
/// CoralOpt (Fusion / DTCMTiling / LoopInterchange / StaticMemoryPlanner /
/// SoftwarePipelining) and StandardPipeline lower them end-to-end to RV32V.
std::unique_ptr<Pass> createTritonToStructuredPass();

/// Wrap post-LLVM memref-descriptor kernel funcs with flat !llvm.ptr Coral entry ABI
/// (matches backend/runtime/entry.c.in with alwaysinline zero descriptor overhead).
std::unique_ptr<Pass> createCoralBarePtrWrapperPass();

/// Fast zero-overhead predicate: returns true iff every op inside module
/// is cleanly supported by the optimized 1D structured pipeline.
bool canRunStructuredPipeline(mlir::ModuleOp module);

} // namespace mlir::tts

#endif // CORAL_TRITON_TO_STRUCTURED_H
