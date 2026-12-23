#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace {

// Mid-End Optimization: Slice-Fusion & Dead Fill/Copy Elimination.
//
// Transforms:
//   %t0 = insert_slice (to_tensor %src0[0:%m]) into (linalg.fill %other) [0][%m][1]
//   %t1 = insert_slice (to_tensor %src1[0:%m]) into (linalg.fill %other) [0][%m][1]
//   %g  = linalg.generic ins(%t0, %t1) outs(tensor.empty() : tensor<BLOCKxT>)
//   materialize_in_destination (extract_slice %g[0][%m][1]) into %dst[0:%m]
//
// Into ONE zero-copy, zero-alloca, exact-bound fused generic:
//   %g_new = linalg.generic ins(%src0, %src1) outs(tensor.empty(%m) : tensor<?xT>)
//   materialize_in_destination %g_new into %dst[0:%m]
//
// Eliminates all temp memref.alloca buffers, all linalg.fill loops, all
// memref.copy loops, and all wasted tail-element computations.
struct CoralMidEndSliceFusionPass
    : mlir::PassWrapper<CoralMidEndSliceFusionPass,
                        mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralMidEndSliceFusionPass)

  mlir::StringRef getArgument() const final {
    return "coral-midend-slice-fusion";
  }
  mlir::StringRef getDescription() const final {
    return "Fuse masked extract_slice/insert_slice through 1D linalg.generic to eliminate fills and copies";
  }

  static bool isZeroToMOnetoOne(mlir::tensor::ExtractSliceOp ex,
                                mlir::Value &outM) {
    if (ex.getSourceType().getRank() != 1)
      return false;
    auto offs = ex.getMixedOffsets();
    auto strides = ex.getMixedStrides();
    auto sizes = ex.getMixedSizes();
    if (offs.size() != 1 || strides.size() != 1 || sizes.size() != 1)
      return false;
    auto oAttr = mlir::dyn_cast<mlir::Attribute>(offs[0]);
    auto sAttr = mlir::dyn_cast<mlir::Attribute>(strides[0]);
    if (!oAttr || !sAttr)
      return false;
    if (mlir::cast<mlir::IntegerAttr>(oAttr).getInt() != 0 ||
        mlir::cast<mlir::IntegerAttr>(sAttr).getInt() != 1)
      return false;
    auto mVal = mlir::dyn_cast<mlir::Value>(sizes[0]);
    if (!mVal)
      return false;
    outM = mVal;
    return true;
  }

  static bool isMatchingInsertSlice(mlir::Value v, mlir::Value expectedM,
                                    mlir::Value &outSrc) {
    auto ins = v.getDefiningOp<mlir::tensor::InsertSliceOp>();
    if (!ins || ins.getResultType().getRank() != 1)
      return false;
    auto offs = ins.getMixedOffsets();
    auto strides = ins.getMixedStrides();
    auto sizes = ins.getMixedSizes();
    if (offs.size() != 1 || strides.size() != 1 || sizes.size() != 1)
      return false;
    auto oAttr = mlir::dyn_cast<mlir::Attribute>(offs[0]);
    auto sAttr = mlir::dyn_cast<mlir::Attribute>(strides[0]);
    if (!oAttr || !sAttr)
      return false;
    if (mlir::cast<mlir::IntegerAttr>(oAttr).getInt() != 0 ||
        mlir::cast<mlir::IntegerAttr>(sAttr).getInt() != 1)
      return false;
    auto mVal = mlir::dyn_cast<mlir::Value>(sizes[0]);
    if (!mVal || mVal != expectedM)
      return false;
    outSrc = ins.getSource();
    return true;
  }

  void runOnOperation() override {
    mlir::func::FuncOp fn = getOperation();
    llvm::SmallVector<mlir::bufferization::MaterializeInDestinationOp> stores;
    fn.walk([&](mlir::bufferization::MaterializeInDestinationOp op) {
      stores.push_back(op);
    });

    mlir::OpBuilder b(fn.getContext());
    for (auto mat : stores) {
      auto ex = mat.getSource().getDefiningOp<mlir::tensor::ExtractSliceOp>();
      if (!ex || !ex->hasOneUse())
        continue;
      mlir::Value m;
      if (!isZeroToMOnetoOne(ex, m))
        continue;
      auto gen = ex.getSource().getDefiningOp<mlir::linalg::GenericOp>();
      if (!gen || !gen->hasOneUse() || gen.getNumLoops() != 1 ||
          gen.getNumResults() != 1 || !gen.hasPureTensorSemantics())
        continue;

      bool allId = true;
      for (mlir::AffineMap map : gen.getIndexingMapsArray()) {
        if (!map.isIdentity() || map.getNumDims() != 1) {
          allId = false;
          break;
        }
      }
      if (!allId)
        continue;

      llvm::SmallVector<mlir::Value> newIns;
      bool allInputsMatch = true;
      for (mlir::Value in : gen.getDpsInputs()) {
        mlir::Value src;
        if (isMatchingInsertSlice(in, m, src)) {
          newIns.push_back(src);
        } else {
          allInputsMatch = false;
          break;
        }
      }
      if (!allInputsMatch)
        continue;

      auto outElemTy =
          mlir::cast<mlir::RankedTensorType>(gen.getResult(0).getType())
              .getElementType();
      auto dynTy =
          mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, outElemTy);

      b.setInsertionPoint(mat);
      mlir::Location loc = gen.getLoc();
      // If every input comes from bufferization.to_tensor(memref), emit a pure
      // buffer-semantics linalg.generic directly onto mat.getDest() — ZERO malloc,
      // ZERO alloca, ZERO fill, ZERO copy!
      llvm::SmallVector<mlir::Value> bufIns;
      bool allMemrefs = true;
      for (mlir::Value src : newIns) {
        if (auto tt = src.getDefiningOp<mlir::bufferization::ToTensorOp>()) {
          bufIns.push_back(tt.getBuffer());
        } else {
          allMemrefs = false;
          break;
        }
      }
      if (allMemrefs && mlir::isa<mlir::MemRefType>(mat.getDest().getType())) {
        auto bufGen = mlir::linalg::GenericOp::create(
            b, loc, mlir::TypeRange{}, bufIns, mlir::ValueRange{mat.getDest()},
            gen.getIndexingMapsArray(), gen.getIteratorTypesArray());
        mlir::IRMapping regionMap;
        gen.getRegion().cloneInto(&bufGen.getRegion(), regionMap);
        mat.erase();
        ex.erase();
        gen.erase();
      } else {
        mlir::Value dstTensor = mlir::bufferization::ToTensorOp::create(
            b, loc, dynTy, mat.getDest(), /*restrict=*/true, /*writable=*/true);
        auto newGen = mlir::linalg::GenericOp::create(
            b, loc, mlir::TypeRange{dynTy}, newIns, mlir::ValueRange{dstTensor},
            gen.getIndexingMapsArray(), gen.getIteratorTypesArray());
        mlir::IRMapping regionMap;
        gen.getRegion().cloneInto(&newGen.getRegion(), regionMap);
        mat.getSourceMutable().assign(newGen.getResult(0));
        ex.erase();
        gen.erase();
      }
    }

    for (int iter = 0; iter < 4; ++iter) {
      llvm::SmallVector<mlir::Operation *> dead;
      fn.walk([&](mlir::Operation *op) {
        if (op->use_empty() &&
            llvm::isa<mlir::tensor::InsertSliceOp, mlir::linalg::FillOp,
                      mlir::tensor::EmptyOp, mlir::bufferization::ToTensorOp>(op))
          dead.push_back(op);
      });
      if (dead.empty())
        break;
      for (mlir::Operation *op : dead)
        op->erase();
    }
  }
};

struct LowerMemRefCopyToLoopsPass
    : mlir::PassWrapper<LowerMemRefCopyToLoopsPass,
                        mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerMemRefCopyToLoopsPass)

  mlir::StringRef getArgument() const final {
    return "coral-memref-copy-to-loops";
  }
  mlir::StringRef getDescription() const final {
    return "Lower ranked memref.copy into explicit scf.for load/store loops";
  }

  void runOnOperation() override {
    llvm::SmallVector<mlir::memref::CopyOp> copies;
    getOperation().walk([&](mlir::memref::CopyOp op) { copies.push_back(op); });
    for (mlir::memref::CopyOp op : copies) {
      auto srcTy = llvm::dyn_cast<mlir::MemRefType>(op.getSource().getType());
      auto dstTy = llvm::dyn_cast<mlir::MemRefType>(op.getTarget().getType());
      if (!srcTy || !dstTy || srcTy.getRank() != dstTy.getRank())
        continue;
      mlir::OpBuilder b(op);
      mlir::Location loc = op.getLoc();
      mlir::Value c0 = mlir::arith::ConstantIndexOp::create(b, loc, 0);
      mlir::Value c1 = mlir::arith::ConstantIndexOp::create(b, loc, 1);
      llvm::SmallVector<mlir::Value> ivs;
      int64_t rank = srcTy.getRank();
      for (int64_t d = 0; d < rank; ++d) {
        mlir::Value dim = mlir::memref::DimOp::create(b, loc, op.getSource(), d);
        auto loop = mlir::scf::ForOp::create(b, loc, c0, dim, c1);
        ivs.push_back(loop.getInductionVar());
        b.setInsertionPointToStart(loop.getBody());
      }
      mlir::Value v = mlir::memref::LoadOp::create(b, loc, op.getSource(), ivs);
      mlir::memref::StoreOp::create(b, loc, v, op.getTarget(), ivs);
      op.erase();
    }
  }
};

} // namespace

void registerCoralBufferization(mlir::MLIRContext &context) {
  mlir::DialectRegistry registry;
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  context.appendDialectRegistry(registry);
}

void addCoralMidEndSliceFusion(mlir::PassManager &pm) {
  pm.addNestedPass<mlir::func::FuncOp>(
      std::make_unique<CoralMidEndSliceFusionPass>());
}

void addCoralBufferize(mlir::PassManager &pm) {
  mlir::bufferization::OneShotBufferizePassOptions options;
  options.bufferizeFunctionBoundaries = true;
  options.allowUnknownOps = true;
  pm.addPass(mlir::bufferization::createOneShotBufferizePass(options));
}

void addCoralStandardLLVM(mlir::PassManager &pm) {
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  pm.addNestedPass<mlir::func::FuncOp>(std::make_unique<LowerMemRefCopyToLoopsPass>());
  pm.addPass(mlir::createConvertMathToLibmPass());
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::memref::createExpandStridedMetadataPass());
  pm.addPass(mlir::createLowerAffinePass());

  mlir::FinalizeMemRefToLLVMConversionPassOptions memrefOptions;
  mlir::ArithToLLVMConversionPassOptions arithOptions;
  mlir::ConvertFuncToLLVMPassOptions funcOptions;
  mlir::ConvertControlFlowToLLVMPassOptions cfOptions;
  memrefOptions.indexBitwidth = arithOptions.indexBitwidth = 32;
  funcOptions.indexBitwidth = cfOptions.indexBitwidth = 32;
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass(memrefOptions));
  pm.addPass(mlir::createArithToLLVMConversionPass(arithOptions));
  pm.addPass(mlir::createConvertMathToLLVMPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass(funcOptions));
  pm.addPass(mlir::createConvertControlFlowToLLVMPass(cfOptions));
  pm.addPass(mlir::createUBToLLVMConversionPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
}

void setCoralStructuredTarget(mlir::ModuleOp module) {
  auto *context = module.getContext();
  module->setAttr(mlir::LLVM::LLVMDialect::getTargetTripleAttrName(),
                  mlir::StringAttr::get(context, "riscv32-unknown-unknown-elf"));
  module->setAttr(mlir::LLVM::LLVMDialect::getDataLayoutAttrName(),
                  mlir::StringAttr::get(context, "e-m:e-p:32:32-i64:64-n32-S128"));
}
