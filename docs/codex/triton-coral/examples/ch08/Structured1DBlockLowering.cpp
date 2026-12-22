#include "TritonCoralToLLVM/BlockLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::triton::coral {

namespace tt = mlir::triton;

namespace {

constexpr int64_t kMaxCoral1DBlock = 1024;
constexpr int64_t kMaxStructuredStackBlock = 256;

static std::optional<int64_t> get1DStaticLen(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || tensor.getRank() != 1 || !tensor.hasStaticShape() || tensor.getEncoding())
    return std::nullopt;
  int64_t len = tensor.getDimSize(0);
  if (len <= 0 || len > kMaxCoral1DBlock || (len & (len - 1)) != 0)
    return std::nullopt;
  return len;
}

static bool isSupportedScalarElem(Type t) {
  if (auto intTy = dyn_cast<IntegerType>(t)) {
    unsigned w = intTy.getWidth();
    return w == 1 || w == 8 || w == 16 || w == 32 || w == 64;
  }
  return t.isF32();
}

static bool isSupportedElementwiseScalarOrTensorOp(Operation *op) {
  if (isa<tt::BitcastOp, tt::MulhiUIOp, tt::ExternElementwiseOp>(op))
    return true;
  if (isa<math::ExpOp, math::Exp2Op, math::ExpM1Op, math::LogOp, math::Log2Op,
          math::Log10Op, math::Log1pOp, math::TanhOp, math::SinhOp, math::CoshOp,
          math::ErfOp, math::ErfcOp, math::SinOp, math::CosOp, math::TanOp,
          math::AsinOp, math::AcosOp, math::AtanOp, math::Atan2Op,
          math::AsinhOp, math::AcoshOp, math::AtanhOp,
          math::SqrtOp, math::RsqrtOp, math::CbrtOp, math::PowFOp,
          math::AbsFOp, math::AbsIOp, math::FloorOp, math::CeilOp,
          math::TruncOp, math::RoundOp, math::CopySignOp, math::FmaOp>(op))
    return true;
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
             arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
             arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::NegFOp, arith::MaxNumFOp, arith::MinNumFOp,
             arith::MaximumFOp, arith::MinimumFOp,
             arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op);
}

static bool isSupported1DTensorOp(Operation *op, int64_t &blockLen) {
  bool hasTensor = false;
  auto checkType = [&](Type ty) -> bool {
    if (!isa<RankedTensorType>(ty))
      return true;
    hasTensor = true;
    auto len = get1DStaticLen(ty);
    if (!len)
      return false;
    if (blockLen < 0)
      blockLen = *len;
    return *len == blockLen;
  };
  if (!llvm::all_of(op->getOperandTypes(), checkType) ||
      !llvm::all_of(op->getResultTypes(), checkType))
    return false;
  if (!hasTensor)
    return false;
  if (isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::LoadOp, tt::StoreOp>(op))
    return true;
  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.isSplat();
  }
  return isSupportedElementwiseScalarOrTensorOp(op);
}

// ============================================================================
// Structured 1D lowering (supports scf.for incl. tensor iter_args, tt.reduce,
// math.*, tt.extern_elementwise) using bounded DTCM stack slots ([BLOCK x T]).
// ============================================================================
struct PtrTensorInfo {
  Value basePtr;   // scalar !tt.ptr<T>
  Value offsetVal; // either scalar i32 (0) or stack slot !llvm.ptr of i32[BLOCK]
  Type elemTy;     // pointee element type T
  bool hasVecOff = false;
};

struct Structured1DLowerer {
  tt::FuncOp func;
  OpBuilder allocaBuilder;
  MLIRContext *ctx;
  Type i32, i8, i1, llvmPtrTy;
  DenseMap<Value, Value> slotMap;       // tensor<BLOCKxT> -> !llvm.ptr stack slot
  DenseMap<Value, PtrTensorInfo> ptrMap; // tensor<BLOCKx!tt.ptr<T>> -> info
  DenseMap<Value, Value> scalarMap;     // old scalar -> new scalar

  Structured1DLowerer(tt::FuncOp f)
      : func(f), allocaBuilder(&f.getBody().front(), f.getBody().front().begin()),
        ctx(f.getContext()), i32(allocaBuilder.getI32Type()),
        i8(allocaBuilder.getI8Type()), i1(allocaBuilder.getI1Type()),
        llvmPtrTy(LLVM::LLVMPointerType::get(ctx)) {}

  Type storageElemTy(Type elemTy) const {
    return elemTy.isSignlessInteger(1) ? i8 : elemTy;
  }

  unsigned storageAlign(Type elemTy) const {
    Type st = storageElemTy(elemTy);
    if (auto it = dyn_cast<IntegerType>(st))
      return std::max(1u, it.getWidth() / 8u);
    return 4u;
  }

  Value allocSlot(Location loc, int64_t len, Type elemTy) {
    Type st = storageElemTy(elemTy);
    Value count = LLVM::ConstantOp::create(allocaBuilder, loc, i32, len);
    return LLVM::AllocaOp::create(allocaBuilder, loc, llvmPtrTy, st, count,
                                  storageAlign(elemTy));
  }

  Value loadLane(OpBuilder &b, Location loc, Value slot, Type elemTy, Value lane) {
    Type st = storageElemTy(elemTy);
    Value gep = LLVM::GEPOp::create(b, loc, llvmPtrTy, st, slot, ValueRange{lane});
    Value v = LLVM::LoadOp::create(b, loc, st, gep, storageAlign(elemTy));
    if (elemTy.isSignlessInteger(1))
      v = arith::TruncIOp::create(b, loc, i1, v);
    return v;
  }

  void storeLane(OpBuilder &b, Location loc, Value slot, Type elemTy, Value lane, Value val) {
    Type st = storageElemTy(elemTy);
    if (elemTy.isSignlessInteger(1))
      val = arith::ExtUIOp::create(b, loc, i8, val);
    Value gep = LLVM::GEPOp::create(b, loc, llvmPtrTy, st, slot, ValueRange{lane});
    LLVM::StoreOp::create(b, loc, val, gep, storageAlign(elemTy));
  }

  Value mapScalar(Value v) const {
    auto it = scalarMap.find(v);
    return it != scalarMap.end() ? it->second : v;
  }

  Value emitScalarElementwise(OpBuilder &b, Operation *op, ArrayRef<Value> scalarArgs,
                              Type scalarResTy) {
    Location loc = op->getLoc();
    if (auto bc = dyn_cast<tt::BitcastOp>(op))
      return tt::BitcastOp::create(b, loc, scalarResTy, scalarArgs[0]).getResult();
    if (auto mhi = dyn_cast<tt::MulhiUIOp>(op)) {
      Type i64 = b.getI64Type();
      Value ea = arith::ExtUIOp::create(b, loc, i64, scalarArgs[0]);
      Value eb = arith::ExtUIOp::create(b, loc, i64, scalarArgs[1]);
      Value prod = arith::MulIOp::create(b, loc, ea, eb);
      Value sh = arith::ConstantIntOp::create(b, loc, i64, 32);
      Value hi = arith::ShRUIOp::create(b, loc, prod, sh);
      return arith::TruncIOp::create(b, loc, i32, hi).getResult();
    }
    if (auto ext = dyn_cast<tt::ExternElementwiseOp>(op)) {
      return tt::ExternElementwiseOp::create(
                 b, loc, scalarResTy, scalarArgs, ext.getLibnameAttr(),
                 ext.getLibpathAttr(), ext.getSymbolAttr(), ext.getPureAttr())
          .getResult();
    }
    OperationState state(loc, op->getName());
    state.addOperands(scalarArgs);
    state.addTypes(scalarResTy);
    state.addAttributes(op->getAttrs());
    return b.create(state)->getResult(0);
  }

  void copySlot(OpBuilder &b, Location loc, Value dst, Value src, int64_t len, Type elemTy) {
    if (dst == src)
      return;
    Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
    Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
    Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
    auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPoint(lp.getBody()->getTerminator());
    Value lane = lp.getInductionVar();
    storeLane(b, loc, dst, elemTy, lane, loadLane(b, loc, src, elemTy, lane));
  }

  LogicalResult lowerBlock(OpBuilder &b, Block &blk, SmallVectorImpl<Operation *> &toErase) {
    SmallVector<Operation *> ops;
    for (Operation &op : blk) {
      if (!op.hasTrait<OpTrait::IsTerminator>())
        ops.push_back(&op);
    }

    for (Operation *op : ops) {
      Location loc = op->getLoc();
      OpBuilder::InsertionGuard opGuard(b);
      b.setInsertionPoint(op);

      // Update scalar operands if mapped
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (failed(lowerForOp(b, forOp, toErase)))
          return failure();
        continue;
      }

      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        // Recurse into scalar scf.if regions if they contain tensor ops
        bool nestedTensor = false;
        ifOp.walk([&](Operation *sub) {
          for (Type t : sub->getResultTypes())
            if (isa<RankedTensorType>(t))
              nestedTensor = true;
        });
        if (nestedTensor)
          return op->emitOpError("tensor ops inside scf.if are not yet supported"), failure();
        for (OpOperand &oper : ifOp->getOpOperands())
          oper.set(mapScalar(oper.get()));
        continue;
      }

      if (auto red = dyn_cast<tt::ReduceOp>(op)) {
        if (failed(lowerReduceOp(b, red, toErase)))
          return failure();
        continue;
      }

      bool touchesTensor =
          llvm::any_of(op->getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
          llvm::any_of(op->getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
      if (!touchesTensor) {
        // Pure scalar op: just remap any scalar operands produced by lowered tt.reduce / scf.for
        for (OpOperand &oper : op->getOpOperands())
          oper.set(mapScalar(oper.get()));
        continue;
      }

      // Check all tensor shapes are 1D <= kMaxStructuredStackBlock
      int64_t len = -1;
      auto chk = [&](Type t) -> bool {
        if (!isa<RankedTensorType>(t))
          return true;
        auto l = get1DStaticLen(t);
        if (!l || *l > kMaxStructuredStackBlock)
          return false;
        if (len < 0)
          len = *l;
        return *l == len;
      };
      if (!llvm::all_of(op->getOperandTypes(), chk) || !llvm::all_of(op->getResultTypes(), chk))
        return op->emitOpError("unsupported tensor shape in structured 1D lowering (max BLOCK=256)"), failure();

      // 1. arith.constant dense<v> : tensor<BLOCKxT>
      if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
        if (!dense || !dense.isSplat())
          return op->emitOpError("only splat dense constants supported"), failure();
        auto rt = cast<RankedTensorType>(cst.getType());
        Type elemTy = rt.getElementType();
        if (!isSupportedScalarElem(elemTy))
          return op->emitOpError("unsupported constant element type"), failure();
        Value slot = allocSlot(loc, len, elemTy);
        auto attr = dense.getSplatValue<TypedAttr>();
        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
        Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
        auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
        {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPoint(lp.getBody()->getTerminator());
          Value s = arith::ConstantOp::create(b, loc, attr);
          storeLane(b, loc, slot, elemTy, lp.getInductionVar(), s);
        }
        slotMap[cst.getResult()] = slot;
        toErase.push_back(op);
        continue;
      }

      // 2. tt.make_range {start, end}
      if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
        Value slot = allocSlot(loc, len, i32);
        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
        Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
        auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
        {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPoint(lp.getBody()->getTerminator());
          Value val = lp.getInductionVar();
          if (range.getStart() != 0) {
            Value st = arith::ConstantIntOp::create(b, loc, i32, range.getStart());
            val = arith::AddIOp::create(b, loc, st, val);
          }
          storeLane(b, loc, slot, i32, lp.getInductionVar(), val);
        }
        slotMap[range.getResult()] = slot;
        toErase.push_back(op);
        continue;
      }

      // 3. tt.splat %s : S -> tensor<BLOCKxS>
      if (auto splat = dyn_cast<tt::SplatOp>(op)) {
        Value src = mapScalar(splat.getSrc());
        if (auto pt = dyn_cast<tt::PointerType>(src.getType())) {
          ptrMap[splat.getResult()] = PtrTensorInfo{src, Value(), pt.getPointeeType(), false};
          toErase.push_back(op);
          continue;
        }
        auto rt = cast<RankedTensorType>(splat.getResult().getType());
        Type elemTy = rt.getElementType();
        if (!isSupportedScalarElem(elemTy))
          return op->emitOpError("unsupported splat element type"), failure();
        Value slot = allocSlot(loc, len, elemTy);
        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
        Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
        auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
        {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPoint(lp.getBody()->getTerminator());
          storeLane(b, loc, slot, elemTy, lp.getInductionVar(), src);
        }
        slotMap[splat.getResult()] = slot;
        toErase.push_back(op);
        continue;
      }

      // 4. tt.addptr %ptrTensor, %offTensor
      if (auto ap = dyn_cast<tt::AddPtrOp>(op)) {
        auto pit = ptrMap.find(ap.getPtr());
        if (pit == ptrMap.end())
          return op->emitOpError("addptr base must come from tt.splat(ptr)"), failure();
        auto oit = slotMap.find(ap.getOffset());
        if (oit == slotMap.end())
          return op->emitOpError("addptr offset slot missing"), failure();
        PtrTensorInfo info = pit->second;
        if (!info.hasVecOff) {
          info.offsetVal = oit->second;
          info.hasVecOff = true;
        } else {
          Value sumSlot = allocSlot(loc, len, i32);
          Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
          Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
          Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
          auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
          {
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPoint(lp.getBody()->getTerminator());
            Value lane = lp.getInductionVar();
            Value a = loadLane(b, loc, info.offsetVal, i32, lane);
            Value o = loadLane(b, loc, oit->second, i32, lane);
            storeLane(b, loc, sumSlot, i32, lane, arith::AddIOp::create(b, loc, a, o));
          }
          info.offsetVal = sumSlot;
        }
        ptrMap[ap.getResult()] = info;
        toErase.push_back(op);
        continue;
      }

      // 5. tt.bitcast on pointer tensor
      if (auto bc = dyn_cast<tt::BitcastOp>(op)) {
        auto pit = ptrMap.find(bc.getSrc());
        if (pit != ptrMap.end()) {
          auto rt = cast<RankedTensorType>(bc.getResult().getType());
          auto pt = cast<tt::PointerType>(rt.getElementType());
          PtrTensorInfo info = pit->second;
          info.elemTy = pt.getPointeeType();
          ptrMap[bc.getResult()] = info;
          toErase.push_back(op);
          continue;
        }
      }

      // 6. tt.load %ptrs[, %mask[, %other]]
      if (auto load = dyn_cast<tt::LoadOp>(op)) {
        auto pit = ptrMap.find(load.getPtr());
        if (pit == ptrMap.end())
          return op->emitOpError("load pointer must come from tt.splat/addptr"), failure();
        PtrTensorInfo info = pit->second;
        Type elemTy = cast<RankedTensorType>(load.getType()).getElementType();
        Value resSlot = allocSlot(loc, len, elemTy);
        Value maskSlot = load.getMask() ? slotMap.lookup(load.getMask()) : Value();
        Value otherSlot = load.getOther() ? slotMap.lookup(load.getOther()) : Value();
        if (load.getMask() && !maskSlot)
          return op->emitOpError("load mask slot missing"), failure();
        if (load.getOther() && !otherSlot)
          return op->emitOpError("load other slot missing"), failure();

        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
        Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
        auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
        {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPoint(lp.getBody()->getTerminator());
          Value lane = lp.getInductionVar();
          Value off = info.hasVecOff ? loadLane(b, loc, info.offsetVal, i32, lane) : c0;
          Value base = info.basePtr;
          auto basePt = cast<tt::PointerType>(base.getType());
          if (basePt.getPointeeType() != info.elemTy) {
            auto castTy = tt::PointerType::get(info.elemTy, basePt.getAddressSpace());
            base = tt::BitcastOp::create(b, loc, castTy, base);
          }
          Value ptr = tt::AddPtrOp::create(b, loc, base.getType(), base, off);
          Value m = maskSlot ? loadLane(b, loc, maskSlot, i1, lane) : Value();
          Value o = otherSlot ? loadLane(b, loc, otherSlot, elemTy, lane) : Value();
          Value v = tt::LoadOp::create(
              b, loc, ptr, m, o, load.getCachePolicy().value_or(Attribute()), load.getIsVolatile());
          storeLane(b, loc, resSlot, elemTy, lane, v);
        }
        slotMap[load.getResult()] = resSlot;
        toErase.push_back(op);
        continue;
      }

      // 7. tt.store %ptrs, %vals[, %mask]
      if (auto store = dyn_cast<tt::StoreOp>(op)) {
        auto pit = ptrMap.find(store.getPtr());
        if (pit == ptrMap.end())
          return op->emitOpError("store pointer must come from tt.splat/addptr"), failure();
        PtrTensorInfo info = pit->second;
        Value valSlot = slotMap.lookup(store.getValue());
        if (!valSlot)
          return op->emitOpError("store value slot missing"), failure();
        Value maskSlot = store.getMask() ? slotMap.lookup(store.getMask()) : Value();
        Type elemTy = cast<RankedTensorType>(store.getValue().getType()).getElementType();

        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
        Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
        auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
        {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPoint(lp.getBody()->getTerminator());
          Value lane = lp.getInductionVar();
          Value off = info.hasVecOff ? loadLane(b, loc, info.offsetVal, i32, lane) : c0;
          Value base = info.basePtr;
          auto basePt = cast<tt::PointerType>(base.getType());
          if (basePt.getPointeeType() != info.elemTy) {
            auto castTy = tt::PointerType::get(info.elemTy, basePt.getAddressSpace());
            base = tt::BitcastOp::create(b, loc, castTy, base);
          }
          Value ptr = tt::AddPtrOp::create(b, loc, base.getType(), base, off);
          Value val = loadLane(b, loc, valSlot, elemTy, lane);
          Value m = maskSlot ? loadLane(b, loc, maskSlot, i1, lane) : Value();
          tt::StoreOp::create(b, loc, ptr, val, m,
                              store.getCachePolicy().value_or(Attribute()), store.getIgnoreCta());
        }
        toErase.push_back(op);
        continue;
      }

      // 8. Elementwise arith / math / tt.extern_elementwise / tt.mulhiui
      if (!isSupportedElementwiseScalarOrTensorOp(op) || op->getNumResults() != 1)
        return op->emitOpError("unsupported tensor op in structured 1D lowering"), failure();
      Type resElemTy = cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
      Value resSlot = allocSlot(loc, len, resElemTy);
      Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
      Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
      Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
      auto lp = scf::ForOp::create(b, loc, c0, cn, c1);
      {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPoint(lp.getBody()->getTerminator());
        Value lane = lp.getInductionVar();
        SmallVector<Value> args;
        for (Value oper : op->getOperands()) {
          if (auto rt = dyn_cast<RankedTensorType>(oper.getType())) {
            Value s = slotMap.lookup(oper);
            if (!s)
              return op->emitOpError("operand tensor slot missing"), failure();
            args.push_back(loadLane(b, loc, s, rt.getElementType(), lane));
          } else {
            args.push_back(mapScalar(oper));
          }
        }
        Value r = emitScalarElementwise(b, op, args, resElemTy);
        storeLane(b, loc, resSlot, resElemTy, lane, r);
      }
      slotMap[op->getResult(0)] = resSlot;
      toErase.push_back(op);
    }
    return success();
  }

  LogicalResult lowerReduceOp(OpBuilder &b, tt::ReduceOp red, SmallVectorImpl<Operation *> &toErase) {
    Location loc = red.getLoc();
    if (red.getNumOperands() != 1 || red.getNumResults() != 1 || red.getAxis() != 0)
      return red.emitOpError("only 1-operand axis=0 tt.reduce supported"), failure();
    auto inTy = dyn_cast<RankedTensorType>(red.getOperand(0).getType());
    if (!inTy || inTy.getRank() != 1 || !inTy.hasStaticShape())
      return red.emitOpError("only 1D static tt.reduce supported"), failure();
    int64_t len = inTy.getDimSize(0);
    Type elemTy = inTy.getElementType();
    Value inSlot = slotMap.lookup(red.getOperand(0));
    if (!inSlot)
      return red.emitOpError("reduce input slot missing"), failure();
    Block &body = red.getRegion().front();
    auto ret = dyn_cast<tt::ReduceReturnOp>(body.getTerminator());
    if (!ret || ret.getNumOperands() != 1 || body.getNumArguments() != 2)
      return red.emitOpError("unsupported reduce body"), failure();

    Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
    Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
    Value cn = arith::ConstantIntOp::create(b, loc, i32, len);
    Value init = loadLane(b, loc, inSlot, elemTy, c0);
    auto lp = scf::ForOp::create(b, loc, c1, cn, c1, ValueRange{init});
    {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToEnd(lp.getBody());
      Value lane = lp.getInductionVar();
      Value acc = lp.getRegionIterArg(0);
      Value elem = loadLane(b, loc, inSlot, elemTy, lane);
      IRMapping mapping;
      mapping.map(body.getArgument(0), acc);
      mapping.map(body.getArgument(1), elem);
      for (Operation &bop : body.without_terminator())
        b.clone(bop, mapping);
      Value next = mapping.lookup(ret.getOperand(0));
      scf::YieldOp::create(b, loc, ValueRange{next});
    }
    scalarMap[red.getResult()[0]] = lp.getResult(0);
    toErase.push_back(red);
    return success();
  }

  LogicalResult lowerForOp(OpBuilder &b, scf::ForOp forOp, SmallVectorImpl<Operation *> &toErase) {
    Location loc = forOp.getLoc();
    Value lb = mapScalar(forOp.getLowerBound());
    Value ub = mapScalar(forOp.getUpperBound());
    Value st = mapScalar(forOp.getStep());

    // Allocate persistent accumulator slots for any tensor iter_args
    SmallVector<Value> newInits;
    SmallVector<unsigned> tensorIterIndices;
    SmallVector<Value> tensorAccSlots;
    SmallVector<std::pair<int64_t, Type>> tensorShapes;
    SmallVector<unsigned> scalarIterIndices;

    for (unsigned idx = 0; idx < forOp.getNumRegionIterArgs(); ++idx) {
      Value init = forOp.getInitArgs()[idx];
      if (auto rt = dyn_cast<RankedTensorType>(init.getType())) {
        auto len = get1DStaticLen(rt);
        if (!len || *len > kMaxStructuredStackBlock)
          return forOp.emitOpError("unsupported tensor iter_arg shape"), failure();
        Value initSlot = slotMap.lookup(init);
        if (!initSlot)
          return forOp.emitOpError("iter_arg init slot missing"), failure();
        Value accSlot = allocSlot(loc, *len, rt.getElementType());
        copySlot(b, loc, accSlot, initSlot, *len, rt.getElementType());
        slotMap[forOp.getRegionIterArg(idx)] = accSlot;
        slotMap[forOp.getResult(idx)] = accSlot;
        tensorIterIndices.push_back(idx);
        tensorAccSlots.push_back(accSlot);
        tensorShapes.emplace_back(*len, rt.getElementType());
      } else {
        scalarIterIndices.push_back(idx);
        newInits.push_back(mapScalar(init));
      }
    }

    auto newFor = scf::ForOp::create(b, loc, lb, ub, st, newInits);
    scalarMap[forOp.getInductionVar()] = newFor.getInductionVar();
    for (unsigned k = 0; k < scalarIterIndices.size(); ++k) {
      unsigned idx = scalarIterIndices[k];
      scalarMap[forOp.getRegionIterArg(idx)] = newFor.getRegionIterArg(k);
      scalarMap[forOp.getResult(idx)] = newFor.getResult(k);
    }

    // Move old loop body ops into newFor body (before its default terminator)
    Block &oldBody = *forOp.getBody();
    Block &newBody = *newFor.getBody();
    auto oldYield = cast<scf::YieldOp>(oldBody.getTerminator());
    SmallVector<Value> oldYieldVals(oldYield.getOperands().begin(), oldYield.getOperands().end());

    Operation *newTerm =
        (!newBody.empty() && newBody.back().hasTrait<OpTrait::IsTerminator>())
            ? &newBody.back()
            : nullptr;
    auto insertPos = newTerm ? newTerm->getIterator() : newBody.end();
    newBody.getOperations().splice(insertPos, oldBody.getOperations(),
                                   oldBody.begin(), oldYield->getIterator());

    {
      OpBuilder::InsertionGuard g(b);
      if (newTerm)
        b.setInsertionPoint(newTerm);
      else
        b.setInsertionPointToEnd(&newBody);
      SmallVector<Operation *> bodyErase;
      if (failed(lowerBlock(b, newBody, bodyErase)))
        return failure();
      // Copy yielded tensor values into accumulator slots
      for (unsigned k = 0; k < tensorIterIndices.size(); ++k) {
        unsigned idx = tensorIterIndices[k];
        Value ySlot = slotMap.lookup(oldYieldVals[idx]);
        if (!ySlot)
          return forOp.emitOpError("yielded tensor slot missing"), failure();
        copySlot(b, loc, tensorAccSlots[k], ySlot, tensorShapes[k].first, tensorShapes[k].second);
      }
      // Update scalar yield operands
      if (!scalarIterIndices.empty()) {
        SmallVector<Value> sy;
        for (unsigned idx : scalarIterIndices)
          sy.push_back(mapScalar(oldYieldVals[idx]));
        scf::YieldOp::create(b, loc, sy);
        if (newTerm)
          newTerm->erase();
      } else if (!newTerm) {
        scf::YieldOp::create(b, loc);
      }
      for (Operation *eop : llvm::reverse(bodyErase)) {
        eop->dropAllUses();
        eop->erase();
      }
    }
    toErase.push_back(forOp);
    return success();
  }

  LogicalResult run() {
    OpBuilder b(ctx);
    b.setInsertionPoint(func.getBody().front().getTerminator());
    SmallVector<Operation *> toErase;
    if (failed(lowerBlock(b, func.getBody().front(), toErase)))
      return failure();
    for (Operation *op : llvm::reverse(toErase)) {
      op->dropAllUses();
      op->erase();
    }
    return success();
  }
};

static bool needsStructured1DLowering(tt::FuncOp func) {
  bool hasTensor = false;
  bool needsStruct = false;
  func.walk([&](Operation *op) {
    if (isa<tt::ReduceOp, tt::ExternElementwiseOp>(op) ||
        op->getName().getDialectNamespace() == math::MathDialect::getDialectNamespace()) {
      for (Type t : op->getOperandTypes())
        if (isa<RankedTensorType>(t))
          needsStruct = true;
      for (Type t : op->getResultTypes())
        if (isa<RankedTensorType>(t))
          needsStruct = true;
    }
    if (isa<scf::ForOp>(op)) {
      op->walk([&](Operation *sub) {
        for (Type t : sub->getResultTypes())
          if (isa<RankedTensorType>(t))
            needsStruct = true;
      });
    }
    for (Type t : op->getResultTypes())
      if (isa<RankedTensorType>(t))
        hasTensor = true;
  });
  return hasTensor && needsStruct;
}

static LogicalResult scalarizeFunc(tt::FuncOp func) {
  if (!llvm::hasSingleElement(func.getBody()))
    return success();

  // Route 2D tile / tt.dot kernels (e.g. official 03-matrix-multiplication.py) to Dot2DLowerer
  bool has2DTensor = false;
  func.walk([&](Operation *op) {
    if (isa<tt::DotOp, tt::ExpandDimsOp, tt::BroadcastOp>(op))
      has2DTensor = true;
    for (Type t : op->getResultTypes())
      if (auto rt = dyn_cast<RankedTensorType>(t); rt && rt.getRank() >= 2)
        has2DTensor = true;
  });
  if (has2DTensor)
    return lower2DDotFunc(func);

    // Route loop / reduction / math / extern 1D tensor kernels to structured stack-slot lowering
  if (needsStructured1DLowering(func)) {
    Structured1DLowerer lowerer(func);
    return lowerer.run();
  }

  Block &entry = func.getBody().front();
  int64_t blockLen = -1;
  SmallVector<Operation *> tensorOps;

  for (Operation &op : entry) {
    bool touchesTensor =
        llvm::any_of(op.getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
        llvm::any_of(op.getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
    if (!touchesTensor)
      continue;
    if (!isSupported1DTensorOp(&op, blockLen))
      return op.emitOpError("unsupported tensor op in Chapter 3 1D block lowering"), failure();
    tensorOps.push_back(&op);
  }

  if (tensorOps.empty())
    return success();

  for (Operation *op : tensorOps) {
    for (Operation *user : op->getUsers()) {
      if (user->getBlock() != &entry) {
        return op->emitOpError("tensor value is used inside a nested region; "
                               "loop/reduction lowering is required"),
               failure();
      }
    }
  }

  Operation *anchor = tensorOps.back();
  Location loc = anchor->getLoc();
  OpBuilder builder(anchor);
  Type i32 = builder.getI32Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i32, 0);
  Value limit = arith::ConstantIntOp::create(builder, loc, i32, blockLen);
  Value step = arith::ConstantIntOp::create(builder, loc, i32, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, limit, step);

  DenseMap<Value, Value> laneMap;
  auto mapValue = [&](Value v) -> Value {
    auto it = laneMap.find(v);
    return it != laneMap.end() ? it->second : v;
  };

  builder.setInsertionPoint(loop.getBody()->getTerminator());
  Value lane = loop.getInductionVar();

  for (Operation *op : tensorOps) {
    Location opLoc = op->getLoc();
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      Value val = lane;
      if (range.getStart() != 0) {
        Value start = arith::ConstantIntOp::create(builder, opLoc, i32, range.getStart());
        val = arith::AddIOp::create(builder, opLoc, start, lane);
      }
      laneMap[range.getResult()] = val;
      continue;
    }
    if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      laneMap[splat.getResult()] = mapValue(splat.getSrc());
      continue;
    }
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = cast<DenseElementsAttr>(cst.getValue());
      auto scalarAttr = dense.getSplatValue<TypedAttr>();
      auto scalarCst = arith::ConstantOp::create(builder, opLoc, scalarAttr);
      laneMap[cst.getResult()] = scalarCst.getResult();
      continue;
    }
    if (auto adaptr = dyn_cast<tt::AddPtrOp>(op)) {
      Value ptr = mapValue(adaptr.getPtr());
      Value off = mapValue(adaptr.getOffset());
      auto scalarAddptr = tt::AddPtrOp::create(builder, opLoc, ptr.getType(), ptr, off);
      laneMap[adaptr.getResult()] = scalarAddptr.getResult();
      continue;
    }
    if (auto bc = dyn_cast<tt::BitcastOp>(op)) {
      Value src = mapValue(bc.getSrc());
      Type resTy = bc.getResult().getType();
      if (auto rt = dyn_cast<RankedTensorType>(resTy))
        resTy = rt.getElementType();
      auto scalarBc = tt::BitcastOp::create(builder, opLoc, resTy, src);
      laneMap[bc.getResult()] = scalarBc.getResult();
      continue;
    }
    if (auto mhi = dyn_cast<tt::MulhiUIOp>(op)) {
      Value a = mapValue(mhi.getX());
      Value b = mapValue(mhi.getY());
      Type i64 = builder.getI64Type();
      Value ea = arith::ExtUIOp::create(builder, opLoc, i64, a);
      Value eb = arith::ExtUIOp::create(builder, opLoc, i64, b);
      Value prod = arith::MulIOp::create(builder, opLoc, ea, eb);
      Value shift = arith::ConstantIntOp::create(builder, opLoc, i64, 32);
      Value hi = arith::ShRUIOp::create(builder, opLoc, prod, shift);
      laneMap[mhi.getResult()] = arith::TruncIOp::create(builder, opLoc, i32, hi).getResult();
      continue;
    }
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      Value ptr = mapValue(load.getPtr());
      Value mask = load.getMask() ? mapValue(load.getMask()) : Value();
      Value other = load.getOther() ? mapValue(load.getOther()) : Value();
      auto scalarLoad = tt::LoadOp::create(
          builder, opLoc, ptr, mask, other,
          load.getCachePolicy().value_or(Attribute()), load.getIsVolatile());
      laneMap[load.getResult()] = scalarLoad.getResult();
      continue;
    }
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      Value ptr = mapValue(store.getPtr());
      Value val = mapValue(store.getValue());
      Value mask = store.getMask() ? mapValue(store.getMask()) : Value();
      tt::StoreOp::create(builder, opLoc, ptr, val, mask,
                          store.getCachePolicy().value_or(Attribute()),
                          store.getIgnoreCta());
      continue;
    }
    OperationState state(opLoc, op->getName());
    for (Value operand : op->getOperands())
      state.addOperands(mapValue(operand));
    for (Type resTy : op->getResultTypes()) {
      auto tensorTy = dyn_cast<RankedTensorType>(resTy);
      state.addTypes(tensorTy ? tensorTy.getElementType() : resTy);
    }
    state.addAttributes(op->getAttrs());
    Operation *scalarOp = builder.create(state);
    for (auto [oldRes, newRes] : llvm::zip(op->getResults(), scalarOp->getResults()))
      laneMap[oldRes] = newRes;
  }

  for (Operation *op : llvm::reverse(tensorOps))
    op->erase();
  return success();
}

} // namespace

LogicalResult scalarize1DBlocks(ModuleOp module) {
  for (tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if (!func.isPublic() || func.isExternal())
      continue;
    if (failed(scalarizeFunc(func)))
      return failure();
  }
  return success();
}

} // namespace mlir::triton::coral
