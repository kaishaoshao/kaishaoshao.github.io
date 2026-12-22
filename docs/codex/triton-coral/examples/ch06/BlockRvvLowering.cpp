#include "TritonCoralToLLVM/BlockLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::triton::coral {

namespace tt = mlir::triton;

namespace {

constexpr int64_t kRvvLanes = 4; // VLEN=128, SEW=32, LMUL=1 -> 4 lanes
constexpr int64_t kMaxBlock = 1024;

// Match contiguous pointer expression: tt.addptr(tt.splat(basePtr), idxVec)
static bool matchContiguousPtr(Value ptrTensor, Value &outBase, Value &outIdx,
                               Type *outElemTy = nullptr) {
  Type forcedElemTy;
  while (auto bc = ptrTensor.getDefiningOp<tt::BitcastOp>()) {
    if (!forcedElemTy) {
      auto rt = dyn_cast<RankedTensorType>(bc.getResult().getType());
      auto pt = rt ? dyn_cast<tt::PointerType>(rt.getElementType()) : tt::PointerType();
      if (pt)
        forcedElemTy = pt.getPointeeType();
    }
    ptrTensor = bc.getSrc();
  }
  auto addPtr = ptrTensor.getDefiningOp<tt::AddPtrOp>();
  if (!addPtr)
    return false;
  auto splat = addPtr.getPtr().getDefiningOp<tt::SplatOp>();
  if (!splat)
    return false;
  auto ptrTy = dyn_cast<tt::PointerType>(splat.getSrc().getType());
  if (!ptrTy || ptrTy.getAddressSpace() != tt::PtrAddrSpace::Global)
    return false;
  Type elemTy = forcedElemTy ? forcedElemTy : ptrTy.getPointeeType();
  if (!(elemTy.isF32() || elemTy.isSignlessInteger(32) || elemTy.isSignlessInteger(8)))
    return false;
  outBase = splat.getSrc();
  outIdx = addPtr.getOffset();
  if (outElemTy)
    *outElemTy = elemTy;
  return true;
}

static bool isVectorizable1DOp(Operation *op, int64_t &blockLen) {
  bool hasTensor = false;
  auto checkTy = [&](Type t) -> bool {
    auto rt = dyn_cast<RankedTensorType>(t);
    if (!rt)
      return true;
    hasTensor = true;
    if (rt.getRank() != 1 || !rt.hasStaticShape() || rt.getEncoding())
      return false;
    int64_t n = rt.getDimSize(0);
    if (n < kRvvLanes || n > kMaxBlock || (n % kRvvLanes) != 0)
      return false;
    Type e = rt.getElementType();
    if (!(e.isF32() || e.isSignlessInteger(32) || e.isSignlessInteger(8) ||
          e.isSignlessInteger(1) || isa<tt::PointerType>(e)))
      return false;
    if (blockLen < 0)
      blockLen = n;
    return blockLen == n;
  };
  if (!llvm::all_of(op->getOperandTypes(), checkTy) ||
      !llvm::all_of(op->getResultTypes(), checkTy))
    return false;
  if (!hasTensor)
    return false;
  if (auto load = dyn_cast<tt::LoadOp>(op)) {
    Value base, idx;
    return matchContiguousPtr(load.getPtr(), base, idx);
  }
  if (auto store = dyn_cast<tt::StoreOp>(op)) {
    Value base, idx;
    return matchContiguousPtr(store.getPtr(), base, idx);
  }
  if (isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::BitcastOp>(op))
    return true;
  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.isSplat();
  }
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp,
             arith::AndIOp, arith::OrIOp, arith::XOrIOp,
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op);
}

// Build a fixed-length splat vector purely in LLVM dialect (avoids vector dialect conversion).
static Value llvmSplat(OpBuilder &b, Location loc, VectorType vecTy, Value scalar) {
  Value poison = LLVM::PoisonOp::create(b, loc, vecTy);
  Value c0 = LLVM::ConstantOp::create(b, loc, b.getI32Type(), 0);
  Value inserted = LLVM::InsertElementOp::create(b, loc, poison, scalar, c0);
  SmallVector<int32_t, 4> mask(vecTy.getNumElements(), 0);
  return LLVM::ShuffleVectorOp::create(b, loc, inserted, poison, mask);
}

static bool vectorizeFunc(tt::FuncOp func) {
  if (!llvm::hasSingleElement(func.getBody()))
    return false;
  Block &entry = func.getBody().front();
  int64_t blockLen = -1;
  SmallVector<Operation *> tensorOps;

  for (Operation &op : entry) {
    bool touches =
        llvm::any_of(op.getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
        llvm::any_of(op.getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
    if (!touches)
      continue;
    if (!isVectorizable1DOp(&op, blockLen))
      return false;
    tensorOps.push_back(&op);
  }
  if (tensorOps.empty())
    return false;
  for (Operation *op : tensorOps) {
    for (Operation *user : op->getUsers()) {
      if (user->getBlock() != &entry)
        return false;
    }
  }

  // Verify every offset index vector comes strictly from linear step-1 expression:
  // either `make_range(start, end)` or `splat(baseScalar) + make_range(start, end)`.
  auto isUnitStrideIdx = [&](Value v, Value &baseScalar, int64_t &startConst) -> bool {
    if (auto r = v.getDefiningOp<tt::MakeRangeOp>()) {
      baseScalar = Value();
      startConst = r.getStart();
      return true;
    }
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      if (auto sp = add.getLhs().getDefiningOp<tt::SplatOp>()) {
        if (auto r = add.getRhs().getDefiningOp<tt::MakeRangeOp>()) {
          baseScalar = sp.getSrc();
          startConst = r.getStart();
          return true;
        }
      }
      if (auto sp = add.getRhs().getDefiningOp<tt::SplatOp>()) {
        if (auto r = add.getLhs().getDefiningOp<tt::MakeRangeOp>()) {
          baseScalar = sp.getSrc();
          startConst = r.getStart();
          return true;
        }
      }
    }
    return false;
  };

  for (Operation *op : tensorOps) {
    Value base, idx, bs;
    int64_t sc = 0;
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      if (!matchContiguousPtr(load.getPtr(), base, idx) || !isUnitStrideIdx(idx, bs, sc))
        return false;
    } else if (auto store = dyn_cast<tt::StoreOp>(op)) {
      if (!matchContiguousPtr(store.getPtr(), base, idx) || !isUnitStrideIdx(idx, bs, sc))
        return false;
    }
  }

  Operation *anchor = tensorOps.back();
  Location loc = anchor->getLoc();
  OpBuilder b(anchor);
  Type i32 = b.getI32Type();
  auto vecI32 = VectorType::get({kRvvLanes}, i32);
  auto vecI1 = VectorType::get({kRvvLanes}, b.getI1Type());

  Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
  Value cN = arith::ConstantIntOp::create(b, loc, i32, blockLen);
  Value cStep = arith::ConstantIntOp::create(b, loc, i32, kRvvLanes);
  auto loop = scf::ForOp::create(b, loc, c0, cN, cStep);

  DenseMap<Value, Value> vecMap;
  auto mapVal = [&](Value v) -> Value {
    auto it = vecMap.find(v);
    return it != vecMap.end() ? it->second : v;
  };

  b.setInsertionPoint(loop.getBody()->getTerminator());
  Value iv = loop.getInductionVar();
  Value ramp = arith::ConstantOp::create(
      b, loc, vecI32,
      DenseIntElementsAttr::get(vecI32, ArrayRef<int32_t>{0, 1, 2, 3}));
  Value ivVec = llvmSplat(b, loc, vecI32, iv);
  Value allTrue = arith::ConstantOp::create(
      b, loc, vecI1, DenseElementsAttr::get(vecI1, b.getBoolAttr(true)));

  for (Operation *op : tensorOps) {
    Location l = op->getLoc();
    if (auto r = dyn_cast<tt::MakeRangeOp>(op)) {
      Value v = arith::AddIOp::create(b, l, ivVec, ramp);
      if (r.getStart() != 0) {
        Value s = arith::ConstantIntOp::create(b, l, i32, r.getStart());
        Value sv = llvmSplat(b, l, vecI32, s);
        v = arith::AddIOp::create(b, l, sv, v);
      }
      vecMap[r.getResult()] = v;
      continue;
    }
    if (auto sp = dyn_cast<tt::SplatOp>(op)) {
      auto rt = cast<RankedTensorType>(sp.getResult().getType());
      if (isa<tt::PointerType>(rt.getElementType()))
        continue; // pointer splats are handled directly by load/store lowering
      auto vt = VectorType::get({kRvvLanes}, rt.getElementType());
      vecMap[sp.getResult()] = llvmSplat(b, l, vt, mapVal(sp.getSrc()));
      continue;
    }
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = cast<DenseElementsAttr>(cst.getValue());
      auto rt = cast<RankedTensorType>(cst.getType());
      auto vt = VectorType::get({kRvvLanes}, rt.getElementType());
      auto scalarAttr = dense.getSplatValue<TypedAttr>();
      vecMap[cst.getResult()] = arith::ConstantOp::create(
          b, l, vt, DenseElementsAttr::get(vt, scalarAttr));
      continue;
    }
    if (isa<tt::AddPtrOp, tt::BitcastOp>(op)) {
      continue; // handled directly inside LoadOp / StoreOp via unit-stride scalar GEP
    }
    auto makeLanePtr = [&](Value ptrTensor, Type &elemTyOut) -> Value {
      Value base, idx, bs;
      int64_t sc = 0;
      matchContiguousPtr(ptrTensor, base, idx, &elemTyOut);
      isUnitStrideIdx(idx, bs, sc);
      Value scalarOff = iv;
      if (sc != 0) {
        Value scVal = arith::ConstantIntOp::create(b, l, i32, sc);
        scalarOff = arith::AddIOp::create(b, l, scalarOff, scVal);
      }
      if (bs)
        scalarOff = arith::AddIOp::create(b, l, bs, scalarOff);
      Value laneBase = base;
      auto basePt = cast<tt::PointerType>(base.getType());
      if (basePt.getPointeeType() != elemTyOut) {
        auto castTy = tt::PointerType::get(elemTyOut, basePt.getAddressSpace());
        laneBase = tt::BitcastOp::create(b, l, castTy, base);
      }
      return tt::AddPtrOp::create(b, l, laneBase.getType(), laneBase, scalarOff);
    };
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      Type elemTy;
      auto ptr = makeLanePtr(load.getPtr(), elemTy);
      unsigned align = elemTy.getIntOrFloatBitWidth() / 8;
      auto vt = VectorType::get({kRvvLanes}, elemTy);
      Value mask = load.getMask() ? mapVal(load.getMask()) : allTrue;
      Value passthru = load.getOther()
                           ? mapVal(load.getOther())
                           : Value(LLVM::ZeroOp::create(b, l, vt));
      auto castPtr = UnrealizedConversionCastOp::create(
          b, l, LLVM::LLVMPointerType::get(b.getContext()), ptr);
      auto mload = LLVM::MaskedLoadOp::create(
          b, l, vt, castPtr.getResult(0), mask, passthru, /*alignment=*/align);
      vecMap[load.getResult()] = mload.getResult();
      continue;
    }
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      Type elemTy;
      auto ptr = makeLanePtr(store.getPtr(), elemTy);
      unsigned align = elemTy.getIntOrFloatBitWidth() / 8;
      Value val = mapVal(store.getValue());
      Value mask = store.getMask() ? mapVal(store.getMask()) : allTrue;
      auto castPtr = UnrealizedConversionCastOp::create(
          b, l, LLVM::LLVMPointerType::get(b.getContext()), ptr);
      LLVM::MaskedStoreOp::create(b, l, val, castPtr.getResult(0), mask, /*alignment=*/align);
      continue;
    }
    // Elementwise arith ops -> vector<4xT>
    OperationState state(l, op->getName());
    for (Value operand : op->getOperands())
      state.addOperands(mapVal(operand));
    for (Type resTy : op->getResultTypes()) {
      auto rt = dyn_cast<RankedTensorType>(resTy);
      state.addTypes(rt ? Type(VectorType::get({kRvvLanes}, rt.getElementType())) : resTy);
    }
    state.addAttributes(op->getAttrs());
    Operation *vecOp = b.create(state);
    for (auto [oldR, newR] : llvm::zip(op->getResults(), vecOp->getResults()))
      vecMap[oldR] = newR;
  }

  for (Operation *op : llvm::reverse(tensorOps))
    op->erase();
  return true;
}

} // namespace

bool vectorize1DBlocksRvv(ModuleOp module) {
  bool any = false;
  for (tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if (vectorizeFunc(func))
      any = true;
  }
  return any;
}

} // namespace mlir::triton::coral
