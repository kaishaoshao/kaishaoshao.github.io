#include "Conversion/TritonToStructured/TritonToStructured.h"
#include "Analysis/PtrAnalysis.h"
#include "Dialect/TritonStructured/TritonStructured.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::tts {
namespace {

struct OffsetInfo {
  Value start;      // index scalar
  int64_t size = 0; // static 1D extent
};

static Value toI32(Value v, Location loc, OpBuilder &b) {
  if (v.getType().isInteger(32))
    return v;
  if (v.getType().isIndex())
    return arith::IndexCastOp::create(b, loc, b.getI32Type(), v);
  if (v.getType().isInteger() && v.getType().getIntOrFloatBitWidth() < 32)
    return arith::ExtSIOp::create(b, loc, b.getI32Type(), v);
  return v;
}

static Value toIndex(Value v, Location loc, OpBuilder &b) {
  if (v.getType().isIndex())
    return v;
  return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
}

static Value emitAbiWordLoad(uint32_t addr, Location loc, OpBuilder &b) {
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  Value addrCst = LLVM::ConstantOp::create(b, loc, b.getI32Type(),
                                           b.getI32IntegerAttr(static_cast<int32_t>(addr)));
  Value ptr = LLVM::IntToPtrOp::create(b, loc, ptrTy, addrCst);
  return LLVM::LoadOp::create(b, loc, b.getI32Type(), ptr);
}

// Convert a 1D tensor elementwise arith/math op into a standard `linalg.generic`
// so CoralElementwiseFusionPass can fuse consecutive chains (N -> 1).
static Value lowerElementwiseToLinalg(Operation *op, ArrayRef<Value> mappedOperands,
                                      Location loc, OpBuilder &b) {
  auto resTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resTy || resTy.getRank() != 1 || !resTy.hasStaticShape())
    return Value();

  SmallVector<Value> tensorIns;
  SmallVector<AffineMap> maps;
  SmallVector<bool> isTensorOperand;
  AffineMap idMap = b.getDimIdentityMap();
  // Map scalar operands via broadcast inside region; tensor operands via identity map
  idMap = AffineMap::getMultiDimIdentityMap(1, b.getContext());

  for (Value v : mappedOperands) {
    if (isa<RankedTensorType>(v.getType())) {
      tensorIns.push_back(v);
      maps.push_back(idMap);
      isTensorOperand.push_back(true);
    } else {
      isTensorOperand.push_back(false);
    }
  }
  maps.push_back(idMap);

  Value empty = tensor::EmptyOp::create(b, loc, resTy.getShape(), resTy.getElementType());
  SmallVector<utils::IteratorType> iters{utils::IteratorType::parallel};

  auto gen = linalg::GenericOp::create(
      b, loc, TypeRange{resTy}, tensorIns, ValueRange{empty}, maps, iters,
      [&](OpBuilder &rb, Location rLoc, ValueRange args) {
        IRMapping localMap;
        size_t tIdx = 0;
        for (size_t i = 0; i < mappedOperands.size(); ++i) {
          if (isTensorOperand[i])
            localMap.map(op->getOperand(i), args[tIdx++]);
          else
            localMap.map(op->getOperand(i), mappedOperands[i]);
        }
        Operation *cloned = rb.clone(*op, localMap);
        // Fix cloned result type from tensor<NxT> to scalar element T
        cloned->getResult(0).setType(resTy.getElementType());
        linalg::YieldOp::create(rb, rLoc, cloned->getResult(0));
      });
  return gen.getResult(0);
}

static bool isSupportedElementwiseOp(Operation *op) {
  if (op->getNumResults() != 1)
    return false;
  auto resTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resTy || resTy.getRank() != 1 || !resTy.hasStaticShape())
    return false;
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::RemFOp, arith::MaximumFOp, arith::MinimumFOp,
             arith::MaxNumFOp, arith::MinNumFOp, arith::NegFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::DivUIOp, arith::RemSIOp, arith::RemUIOp,
             arith::AndIOp, arith::OrIOp, arith::XOrIOp,
             arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
             arith::CmpFOp, arith::CmpIOp, arith::SelectOp,
             arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp,
             arith::ExtFOp, arith::TruncFOp, arith::ExtSIOp,
             arith::ExtUIOp, arith::TruncIOp,
             math::ExpOp, math::Exp2Op, math::ExpM1Op, math::LogOp, math::Log2Op,
             math::Log10Op, math::Log1pOp, math::TanhOp, math::SinhOp, math::CoshOp,
             math::ErfOp, math::ErfcOp, math::SinOp, math::CosOp, math::TanOp,
             math::AsinOp, math::AcosOp, math::AtanOp, math::Atan2Op,
             math::AsinhOp, math::AcoshOp, math::AtanhOp,
             math::SqrtOp, math::RsqrtOp, math::CbrtOp, math::PowFOp,
             math::AbsFOp, math::AbsIOp, math::FloorOp, math::CeilOp,
             math::TruncOp, math::RoundOp, math::CopySignOp, math::FmaOp>(op);
}

struct TritonToStructuredPass
    : PassWrapper<TritonToStructuredPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TritonToStructuredPass)

  StringRef getArgument() const final { return "coral-triton-to-structured"; }
  StringRef getDescription() const final {
    return "Convert 1D Triton TTIR kernels into func + tts + linalg.generic for CoralOpt";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    SmallVector<triton::FuncOp> funcs;
    module.walk([&](triton::FuncOp fn) { funcs.push_back(fn); });
    if (funcs.empty())
      return;

    OpBuilder builder(ctx);
    for (triton::FuncOp ttFn : funcs) {
      if (ttFn.isDeclaration())
        continue;
      if (failed(convertFunc(ttFn, builder))) {
        signalPassFailure();
        return;
      }
    }
  }

  LogicalResult convertFunc(triton::FuncOp ttFn, OpBuilder &b) {
    Location loc = ttFn.getLoc();
    MLIRContext *ctx = b.getContext();

    SmallVector<Type> newArgTypes;
    SmallVector<bool> isPtrArg;
    for (Type ty : ttFn.getFunctionType().getInputs()) {
      if (auto ptrTy = dyn_cast<triton::PointerType>(ty)) {
        newArgTypes.push_back(MemRefType::get({ShapedType::kDynamic}, ptrTy.getPointeeType()));
        isPtrArg.push_back(true);
      } else {
        newArgTypes.push_back(ty);
        isPtrArg.push_back(false);
      }
    }
    SmallVector<Type> newResTypes(ttFn.getFunctionType().getResults());
    auto funcTy = FunctionType::get(ctx, newArgTypes, newResTypes);

    b.setInsertionPoint(ttFn);
    auto newFn = func::FuncOp::create(b, loc, ttFn.getName(), funcTy);
    newFn->setAttr("coral.orig_arg_is_ptr", b.getBoolArrayAttr(
        SmallVector<bool>(isPtrArg.begin(), isPtrArg.end())));
    newFn.setPublic();

    Block *entry = newFn.addEntryBlock();
    b.setInsertionPointToStart(entry);

    DenseMap<Value, Value> valMap;
    DenseMap<Value, Value> scalarMap;   // tensor<NxT> splat/const -> scalar T
    DenseMap<Value, OffsetInfo> offMap; // tensor<Nxi32> affine range -> (start, size)
    DenseMap<Value, Value> tptrMap;     // tensor<Nx!tt.ptr<T>> -> tts.make_tptr memref
    DenseMap<Value, Value> maskMap;     // tensor<Nxi1> prefix mask -> validSize (index)
    DenseMap<Value, int64_t> maskSizeMap;

    for (auto [oldArg, newArg] : llvm::zip(ttFn.getArguments(), entry->getArguments()))
      valMap[oldArg] = newArg;

    Block &oldBody = ttFn.getBody().front();
    for (Operation &op : oldBody.without_terminator()) {
      Location opLoc = op.getLoc();

      if (auto pidOp = dyn_cast<triton::GetProgramIdOp>(&op)) {
        uint32_t addr = 0x10008u + static_cast<uint32_t>(pidOp.getAxisAsInt()) * 4u;
        valMap[pidOp.getResult()] = emitAbiWordLoad(addr, opLoc, b);
        continue;
      }
      if (auto npOp = dyn_cast<triton::GetNumProgramsOp>(&op)) {
        uint32_t addr = 0x10014u + static_cast<uint32_t>(npOp.getAxisAsInt()) * 4u;
        valMap[npOp.getResult()] = emitAbiWordLoad(addr, opLoc, b);
        continue;
      }
      if (auto cst = dyn_cast<arith::ConstantOp>(&op)) {
        if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue())) {
          if (dense.isSplat()) {
            Attribute splatAttr = dense.getSplatValue<Attribute>();
            Value scalar = arith::ConstantOp::create(b, opLoc, cast<TypedAttr>(splatAttr));
            scalarMap[cst.getResult()] = scalar;
            if (auto rty = dyn_cast<RankedTensorType>(cst.getType())) {
              valMap[cst.getResult()] = tensor::SplatOp::create(b, opLoc, scalar, rty);
            } else {
              valMap[cst.getResult()] = scalar;
            }
            continue;
          }
        }
        Operation *cloned = b.clone(op);
        valMap[cst.getResult()] = cloned->getResult(0);
        continue;
      }
      if (auto rng = dyn_cast<triton::MakeRangeOp>(&op)) {
        int64_t start = rng.getStart();
        int64_t size = rng.getEnd() - start;
        Value startIdx = arith::ConstantIndexOp::create(b, opLoc, start);
        offMap[rng.getResult()] = {startIdx, size};
        continue;
      }
      if (auto splat = dyn_cast<triton::SplatOp>(&op)) {
        Value src = valMap.lookup(splat.getSrc());
        if (!src)
          return op.emitOpError("unmapped splat source in coral-triton-to-structured");
        scalarMap[splat.getResult()] = src;
        if (auto rty = dyn_cast<RankedTensorType>(splat.getType())) {
          if (isa<triton::PointerType>(rty.getElementType()))
            continue; // pointer splats consumed directly by tt.addptr
          valMap[splat.getResult()] = tensor::SplatOp::create(b, opLoc, src, rty);
        }
        continue;
      }
      if (auto addI = dyn_cast<arith::AddIOp>(&op)) {
        auto itL = offMap.find(addI.getLhs());
        auto itR = offMap.find(addI.getRhs());
        if (itL != offMap.end() && scalarMap.count(addI.getRhs())) {
          Value sIdx = toIndex(scalarMap[addI.getRhs()], opLoc, b);
          Value sum = arith::AddIOp::create(b, opLoc, itL->second.start, sIdx);
          offMap[addI.getResult()] = {sum, itL->second.size};
          continue;
        }
        if (itR != offMap.end() && scalarMap.count(addI.getLhs())) {
          Value sIdx = toIndex(scalarMap[addI.getLhs()], opLoc, b);
          Value sum = arith::AddIOp::create(b, opLoc, itR->second.start, sIdx);
          offMap[addI.getResult()] = {sum, itR->second.size};
          continue;
        }
      }
      if (auto addptr = dyn_cast<triton::AddPtrOp>(&op)) {
        Value ptr = addptr.getPtr();
        Value off = addptr.getOffset();
        // Resolve base memref from either direct arg or tt.splat(arg)
        Value baseMem;
        if (valMap.count(ptr) && isa<MemRefType>(valMap[ptr].getType()))
          baseMem = valMap[ptr];
        else if (scalarMap.count(ptr) && isa<MemRefType>(scalarMap[ptr].getType()))
          baseMem = scalarMap[ptr];
        auto itOff = offMap.find(off);
        if (!baseMem || itOff == offMap.end())
          return op.emitOpError("non-affine tt.addptr not yet supported in structured pipeline");

        PtrState st;
        st.source = baseMem;
        st.sizes.push_back(b.getIndexAttr(itOff->second.size));
        st.strides.push_back(b.getIndexAttr(1));
        st.offsets.push_back(OpFoldResult(itOff->second.start));
        st.order.push_back(0);
        tptrMap[addptr.getResult()] = st.createMakeTensorPtrOp(opLoc, b).getResult();
        continue;
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(&op)) {
        auto itOff = offMap.find(cmp.getLhs());
        if (itOff != offMap.end() && scalarMap.count(cmp.getRhs()) &&
            (cmp.getPredicate() == arith::CmpIPredicate::slt ||
             cmp.getPredicate() == arith::CmpIPredicate::ult)) {
          Value boundIdx = toIndex(scalarMap[cmp.getRhs()], opLoc, b);
          MaskState ms;
          if (succeeded(ms.analyzePrefixBound(itOff->second.start, itOff->second.size,
                                              boundIdx, opLoc, b))) {
            Value valid = isa<Value>(ms.dims[0])
                              ? cast<Value>(ms.dims[0])
                              : arith::ConstantIndexOp::create(
                                    b, opLoc, cast<IntegerAttr>(cast<Attribute>(ms.dims[0])).getInt()).getResult();
            maskMap[cmp.getResult()] = valid;
            maskSizeMap[cmp.getResult()] = itOff->second.size;
            continue;
          }
        }
      }
      if (auto load = dyn_cast<triton::LoadOp>(&op)) {
        auto itPtr = tptrMap.find(load.getPtr());
        if (itPtr == tptrMap.end())
          return op.emitOpError("unstructured tt.load in structured pipeline");
        SmallVector<Value> maskDims;
        SmallVector<int64_t> staticMaskDims;
        if (Value m = load.getMask()) {
          if (!maskMap.count(m))
            return op.emitOpError("non-prefix mask in structured tt.load");
          maskDims.push_back(maskMap[m]);
          staticMaskDims.push_back(ShapedType::kDynamic);
        }
        Value otherVal;
        if (Value o = load.getOther()) {
          if (scalarMap.count(o))
            otherVal = scalarMap[o];
          else if (valMap.count(o))
            otherVal = valMap[o];
        }
        auto lOp = LoadOp::create(
            b, opLoc, load.getResult().getType(), itPtr->second, maskDims,
            b.getDenseI64ArrayAttr(staticMaskDims), otherVal);
        valMap[load.getResult()] = lOp.getResult();
        continue;
      }
      if (auto store = dyn_cast<triton::StoreOp>(&op)) {
        auto itPtr = tptrMap.find(store.getPtr());
        Value val = valMap.lookup(store.getValue());
        if (itPtr == tptrMap.end() || !val)
          return op.emitOpError("unstructured tt.store in structured pipeline");
        SmallVector<Value> maskDims;
        SmallVector<int64_t> staticMaskDims;
        if (Value m = store.getMask()) {
          if (!maskMap.count(m))
            return op.emitOpError("non-prefix mask in structured tt.store");
          maskDims.push_back(maskMap[m]);
          staticMaskDims.push_back(ShapedType::kDynamic);
        }
        StoreOp::create(b, opLoc, itPtr->second, val, maskDims,
                        b.getDenseI64ArrayAttr(staticMaskDims));
        continue;
      }
      if (isSupportedElementwiseOp(&op)) {
        SmallVector<Value> mapped;
        for (Value operand : op.getOperands()) {
          if (scalarMap.count(operand))
            mapped.push_back(scalarMap[operand]);
          else if (valMap.count(operand))
            mapped.push_back(valMap[operand]);
          else
            return op.emitOpError("unmapped operand in elementwise op");
        }
        Value res = lowerElementwiseToLinalg(&op, mapped, opLoc, b);
        if (!res)
          return op.emitOpError("failed to lower elementwise op to linalg.generic");
        valMap[op.getResult(0)] = res;
        continue;
      }
      // Scalar arith ops (e.g., pid * BLOCK)
      if (op.getNumResults() == 1 && !isa<ShapedType>(op.getResult(0).getType())) {
        IRMapping localMap;
        for (Value operand : op.getOperands()) {
          if (valMap.count(operand))
            localMap.map(operand, valMap[operand]);
          else if (scalarMap.count(operand))
            localMap.map(operand, scalarMap[operand]);
        }
        Operation *cloned = b.clone(op, localMap);
        valMap[op.getResult(0)] = cloned->getResult(0);
        continue;
      }
      return op.emitOpError("unsupported op in coral-triton-to-structured");
    }

    // Terminator: tt.return -> func.return
    Operation *term = oldBody.getTerminator();
    if (isa<triton::ReturnOp>(term)) {
      SmallVector<Value> rets;
      for (Value r : term->getOperands())
        rets.push_back(valMap.lookup(r));
      func::ReturnOp::create(b, term->getLoc(), rets);
    } else {
      return term->emitOpError("unsupported terminator in coral-triton-to-structured");
    }
    ttFn.erase();
    return success();
  }
};

// Post-LLVM pass: wrap every function originally taking memref args (5-field descriptor)
// with a flat bare-pointer Coral ABI wrapper matching entry.c.in verbatim.
struct CoralBarePtrWrapperPass
    : PassWrapper<CoralBarePtrWrapperPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralBarePtrWrapperPass)

  StringRef getArgument() const final { return "coral-bare-ptr-wrapper"; }
  StringRef getDescription() const final {
    return "Wrap LLVM memref-descriptor kernel funcs with flat !llvm.ptr Coral entry ABI";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    auto i32Ty = IntegerType::get(ctx, 32);

    SmallVector<LLVM::LLVMFuncOp> toWrap;
    module.walk([&](LLVM::LLVMFuncOp fn) {
      if (fn->hasAttr("coral.orig_arg_is_ptr"))
        toWrap.push_back(fn);
    });
    if (toWrap.empty())
      return;

    OpBuilder b(ctx);
    for (LLVM::LLVMFuncOp fn : toWrap) {
      auto flagsAttr = cast<ArrayAttr>(fn->getAttr("coral.orig_arg_is_ptr"));
      fn->removeAttr("coral.orig_arg_is_ptr");

      SmallVector<bool> isPtr;
      for (Attribute a : flagsAttr)
        isPtr.push_back(cast<BoolAttr>(a).getValue());

      // Check if FuncToLLVM expanded each memref<?xT> into 5 args: (ptr, ptr, i32, i32, i32)
      size_t expectedExpanded = 0;
      for (bool p : isPtr)
        expectedExpanded += p ? 5 : 1;
      auto origTy = fn.getFunctionType();
      if (origTy.getNumParams() != expectedExpanded)
        continue;

      std::string pubName = fn.getName().str();
      std::string implName = "__coral_impl_" + pubName;
      fn.setName(implName);
      fn.setLinkage(LLVM::Linkage::Internal);
      // Force alwaysinline so clang collapses the 5-tuple descriptor to zero overhead!
      fn->setAttr("passthrough", b.getStrArrayAttr({"alwaysinline"}));

      SmallVector<Type> wrapParams;
      for (bool p : isPtr)
        wrapParams.push_back(p ? Type(ptrTy) : Type(origTy.getParamType(0)));
      // Re-index scalar types accurately
      wrapParams.clear();
      size_t idx = 0;
      for (bool p : isPtr) {
        if (p) {
          wrapParams.push_back(ptrTy);
          idx += 5;
        } else {
          wrapParams.push_back(origTy.getParamType(idx));
          idx += 1;
        }
      }

      Location loc = fn.getLoc();
      b.setInsertionPointAfter(fn);
      auto wrapTy = LLVM::LLVMFunctionType::get(origTy.getReturnType(), wrapParams);
      auto wrapFn = LLVM::LLVMFuncOp::create(b, loc, pubName, wrapTy);
      Block *entry = wrapFn.addEntryBlock(b);
      b.setInsertionPointToStart(entry);

      Value c0 = LLVM::ConstantOp::create(b, loc, i32Ty, b.getI32IntegerAttr(0));
      Value c1 = LLVM::ConstantOp::create(b, loc, i32Ty, b.getI32IntegerAttr(1));
      Value cLen = LLVM::ConstantOp::create(b, loc, i32Ty, b.getI32IntegerAttr(1048576));
      SmallVector<Value> callArgs;
      for (size_t i = 0; i < isPtr.size(); ++i) {
        Value a = entry->getArgument(i);
        if (isPtr[i]) {
          callArgs.push_back(a);
          callArgs.push_back(a);
          callArgs.push_back(c0);
          callArgs.push_back(cLen);
          callArgs.push_back(c1);
        } else {
          callArgs.push_back(a);
        }
      }
      auto call = LLVM::CallOp::create(b, loc, fn, callArgs);
      if (isa<LLVM::LLVMVoidType>(origTy.getReturnType()))
        LLVM::ReturnOp::create(b, loc, ValueRange{});
      else
        LLVM::ReturnOp::create(b, loc, call.getResults());
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTritonToStructuredPass() {
  return std::make_unique<TritonToStructuredPass>();
}

std::unique_ptr<Pass> createCoralBarePtrWrapperPass() {
  return std::make_unique<CoralBarePtrWrapperPass>();
}


bool canRunStructuredPipeline(mlir::ModuleOp module) {
  bool ok = false;
  auto res = module.walk([&](triton::FuncOp ttFn) -> WalkResult {
    if (ttFn.isDeclaration())
      return WalkResult::advance();
    ok = true;
    // Check function arg types (only flat !tt.ptr<T> and scalar ints/floats)
    for (Type ty : ttFn.getFunctionType().getInputs()) {
      if (isa<ShapedType>(ty))
        return WalkResult::interrupt();
    }
    if (ttFn.getBody().empty())
      return WalkResult::advance();
    Block &body = ttFn.getBody().front();
    if (ttFn.getBody().getBlocks().size() != 1)
      return WalkResult::interrupt();

    DenseSet<Value> offVals;
    DenseSet<Value> ptrVals;
    DenseSet<Value> scalarVals;
    DenseSet<Value> maskVals;
    for (BlockArgument arg : body.getArguments()) {
      if (isa<triton::PointerType>(arg.getType()))
        ptrVals.insert(arg);
      else
        scalarVals.insert(arg);
    }

    for (Operation &op : body.without_terminator()) {
      if (op.getNumRegions() > 0)
        return WalkResult::interrupt();
      if (isa<triton::GetProgramIdOp, triton::GetNumProgramsOp>(&op)) {
        scalarVals.insert(op.getResult(0));
        continue;
      }
      if (auto cst = dyn_cast<arith::ConstantOp>(&op)) {
        if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue())) {
          if (!dense.isSplat())
            return WalkResult::interrupt();
          scalarVals.insert(cst.getResult());
          continue;
        }
        if (isa<ShapedType>(cst.getType()))
          return WalkResult::interrupt();
        scalarVals.insert(cst.getResult());
        continue;
      }
      if (auto rng = dyn_cast<triton::MakeRangeOp>(&op)) {
        offVals.insert(rng.getResult());
        continue;
      }
      if (auto splat = dyn_cast<triton::SplatOp>(&op)) {
        Value src = splat.getSrc();
        if (ptrVals.count(src))
          ptrVals.insert(splat.getResult());
        else if (scalarVals.count(src))
          scalarVals.insert(splat.getResult());
        else
          return WalkResult::interrupt();
        continue;
      }
      if (auto addI = dyn_cast<arith::AddIOp>(&op)) {
        if (offVals.count(addI.getLhs()) && scalarVals.count(addI.getRhs())) {
          offVals.insert(addI.getResult());
          continue;
        }
        if (offVals.count(addI.getRhs()) && scalarVals.count(addI.getLhs())) {
          offVals.insert(addI.getResult());
          continue;
        }
      }
      if (auto addptr = dyn_cast<triton::AddPtrOp>(&op)) {
        if (ptrVals.count(addptr.getPtr()) && offVals.count(addptr.getOffset())) {
          ptrVals.insert(addptr.getResult());
          continue;
        }
        return WalkResult::interrupt();
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(&op)) {
        if (offVals.count(cmp.getLhs()) && scalarVals.count(cmp.getRhs()) &&
            (cmp.getPredicate() == arith::CmpIPredicate::slt ||
             cmp.getPredicate() == arith::CmpIPredicate::ult)) {
          maskVals.insert(cmp.getResult());
          continue;
        }
      }
      if (auto load = dyn_cast<triton::LoadOp>(&op)) {
        if (!ptrVals.count(load.getPtr()))
          return WalkResult::interrupt();
        if (Value m = load.getMask()) {
          if (!maskVals.count(m))
            return WalkResult::interrupt();
        }
        continue;
      }
      if (auto store = dyn_cast<triton::StoreOp>(&op)) {
        if (!ptrVals.count(store.getPtr()))
          return WalkResult::interrupt();
        if (Value m = store.getMask()) {
          if (!maskVals.count(m))
            return WalkResult::interrupt();
        }
        continue;
      }
      if (isSupportedElementwiseOp(&op))
        continue;
      if (op.getNumResults() == 1 && !isa<ShapedType>(op.getResult(0).getType())) {
        scalarVals.insert(op.getResult(0));
        continue;
      }
      return WalkResult::interrupt();
    }
    if (!isa<triton::ReturnOp>(body.getTerminator()))
      return WalkResult::interrupt();
    // Require at least one structured load/store and avoid forcing math libm ops
    // whose StandardPipeline MathToLibm signatures differ from coral_libm.c
    bool hasMem = false;
    bool hasLibm = false;
    for (Operation &op : body.without_terminator()) {
      if (isa<triton::LoadOp, triton::StoreOp>(&op))
        hasMem = true;
      if (op.getDialect() && op.getDialect()->getNamespace() == "math" &&
          !isa<math::AbsFOp, math::AbsIOp, math::SqrtOp, math::FmaOp,
               math::FloorOp, math::CeilOp, math::TruncOp, math::RoundOp,
               math::CopySignOp>(&op))
        hasLibm = true;
    }
    if (!hasMem || hasLibm)
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return ok && !res.wasInterrupted();
}

} // namespace mlir::tts
