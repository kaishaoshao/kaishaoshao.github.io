// Call these helpers after proving the leaf's shape, alias and numeric contract.
#include "PortableWorkloadCalls.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::coral {
FailureOr<Value> emitPortableWorkloadCall(Operation *source, WorkloadLeaf leaf,
                                          ValueRange args, RewriterBase &rewriter) {
  auto module = source->getParentOfType<ModuleOp>();
  if (!module)
    return failure();
  auto loc = source->getLoc();
  auto ptr = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto i32 = rewriter.getI32Type();
  auto i64 = rewriter.getI64Type();
  auto f32 = rewriter.getF32Type();
  StringRef name;
  SmallVector<Type> types;
  switch (leaf) {
  case WorkloadLeaf::Softmax:
    name = "coral_softmax_row_f32";
    types = {ptr, ptr, i32};
    break;
  case WorkloadLeaf::Dropout:
    name = "coral_seeded_dropout_f32";
    types = {ptr, ptr, i32, i32, i64, f32};
    break;
  case WorkloadLeaf::LayerNorm:
    name = "coral_layer_norm_row_f32";
    types = {ptr, ptr, ptr, ptr, ptr, i32, f32};
    break;
  }
  if (!llvm::equal(args.getTypes(), types))
    return failure();
  auto abi = LLVM::LLVMFunctionType::get(i32, types);
  Operation *symbol = module.lookupSymbol(name);
  if (symbol) {
    auto function = dyn_cast<LLVM::LLVMFuncOp>(symbol);
    if (!function || function.getFunctionType() != abi)
      return failure();
  } else {
    OpBuilder::InsertionGuard restore(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    LLVM::LLVMFuncOp::create(rewriter, loc, name, abi);
  }
  // Status 0 is success. The enclosing kernel must branch on this value
  // before its wrapper writes done=1.
  return LLVM::CallOp::create(rewriter, loc, TypeRange{i32}, name, args).getResult();
}
} // namespace mlir::triton::coral
