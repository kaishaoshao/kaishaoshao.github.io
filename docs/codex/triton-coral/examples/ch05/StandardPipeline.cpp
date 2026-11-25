#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassManager.h"

void registerCoralBufferization(mlir::MLIRContext &context) {
  mlir::DialectRegistry registry;
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  context.appendDialectRegistry(registry);
}

void addCoralBufferize(mlir::PassManager &pm) {
  mlir::bufferization::OneShotBufferizePassOptions options;
  options.bufferizeFunctionBoundaries = true;
  pm.addPass(mlir::bufferization::createOneShotBufferizePass(options));
}

void addCoralStandardLLVM(mlir::PassManager &pm) {
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::memref::createExpandStridedMetadataPass());
  pm.addPass(mlir::createLowerAffinePass());

  // 所有使用 index 的转换统一用 RV32 位宽，避免描述符和地址运算变成 i64。
  mlir::FinalizeMemRefToLLVMConversionPassOptions memrefOptions;
  mlir::ArithToLLVMConversionPassOptions arithOptions;
  mlir::ConvertFuncToLLVMPassOptions funcOptions;
  mlir::ConvertControlFlowToLLVMPassOptions cfOptions;
  memrefOptions.indexBitwidth = arithOptions.indexBitwidth = 32;
  funcOptions.indexBitwidth = cfOptions.indexBitwidth = 32;
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass(memrefOptions));
  pm.addPass(mlir::createArithToLLVMConversionPass(arithOptions));
  pm.addPass(mlir::createConvertFuncToLLVMPass(funcOptions));
  pm.addPass(mlir::createConvertControlFlowToLLVMPass(cfOptions));
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
}

void setCoralStructuredTarget(mlir::ModuleOp module) {
  // Same RV32/ILP32 target as the scalar conversion in Chapter 2.
  auto *context = module.getContext();
  module->setAttr(mlir::LLVM::LLVMDialect::getTargetTripleAttrName(),
                  mlir::StringAttr::get(context, "riscv32-unknown-unknown-elf"));
  module->setAttr(mlir::LLVM::LLVMDialect::getDataLayoutAttrName(),
                  mlir::StringAttr::get(context, "e-m:e-p:32:32-i64:64-n32-S128"));
}
