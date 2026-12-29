#include <cstdlib>
#include "TritonCoralToLLVM/BlockLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <string>

namespace mlir::triton::coral {

namespace tt = mlir::triton;

namespace {

constexpr int64_t kMax2DTileElems = 512; // 16x16 = 256 (1 KiB f32 tile)

struct TileView {
  Value slot;               // !llvm.ptr to contiguous .bss array (or null if constant/scalar)
  Value constScalar;        // non-null when view is a zero-byte splat/constant!
  SmallVector<int64_t, 2> shape;
  SmallVector<int64_t, 2> strides; // 0 for broadcast/expand axes
  Type elemTy;

  bool isSplat() const { return !slot && bool(constScalar); }
  int64_t rank() const { return static_cast<int64_t>(shape.size()); }
};

struct Ptr2DView {
  Value basePtr;            // scalar !tt.ptr<T> (or ptr to scalar !llvm.ptr slot if loop-carried)
  bool baseIsSlot = false;
  TileView offView;         // logical shape matching pointer tensor
  Type elemTy;
  bool hasOff = false;
};

struct Dot2DLowerer {
  tt::FuncOp func;
  ModuleOp mod;
  MLIRContext *ctx;
  Type i32, i16, i8, i1, f32, llvmPtrTy;
  unsigned bssCounter = 0;

  // Simple .bss reuse? We create private zero-init globals; keep total minimal by zero-byte splats/views!
  DenseMap<Value, TileView> viewMap;
  DenseMap<Value, Ptr2DView> ptrMap;
  DenseMap<Value, Value> scalarMap;
  DenseMap<Value, Value> ptrIterBaseSlot; // loop-carried ptr base slot (!llvm.ptr storing !llvm.ptr)

  Dot2DLowerer(tt::FuncOp f)
      : func(f), mod(f->getParentOfType<ModuleOp>()), ctx(f.getContext()),
        i32(IntegerType::get(ctx, 32)), i16(IntegerType::get(ctx, 16)),
        i8(IntegerType::get(ctx, 8)), i1(IntegerType::get(ctx, 1)),
        f32(Float32Type::get(ctx)), llvmPtrTy(LLVM::LLVMPointerType::get(ctx)) {}

  Type storageElemTy(Type t) const {
    if (t.isSignlessInteger(1)) return i8;
    if (t.isF16() || t.isBF16()) return i16;
    return t;
  }

  unsigned storageAlign(Type t) const {
    Type st = storageElemTy(t);
    if (auto it = dyn_cast<IntegerType>(st))
      return std::max(1u, it.getWidth() / 8u);
    return 4u;
  }

  Value allocBss(Location loc, int64_t count, Type elemTy) {
    OpBuilder mb(mod.getBody(), mod.getBody()->begin());
    Type st = storageElemTy(elemTy);
    auto arrTy = LLVM::LLVMArrayType::get(st, count);
    std::string name = "__coral_2d_tile_" + func.getName().str() + "_" + std::to_string(bssCounter++);
    auto zero = mb.getZeroAttr(arrTy);
    auto glob = LLVM::GlobalOp::create(
        mb, loc, arrTy, /*isConstant=*/false, LLVM::Linkage::Private,
        name, zero, /*alignment=*/storageAlign(elemTy));
    glob.setAddrSpace(0);
    OpBuilder eb(&func.getBody().front(), func.getBody().front().begin());
    return LLVM::AddressOfOp::create(eb, loc, glob);
  }

  LLVM::LLVMFuncOp getOrDeclareHelper(StringRef sym, Type retTy, ArrayRef<Type> argTys) {
    if (auto ex = mod.lookupSymbol<LLVM::LLVMFuncOp>(sym))
      return ex;
    OpBuilder mb(mod.getBody(), mod.getBody()->begin());
    auto fnTy = LLVM::LLVMFunctionType::get(retTy, argTys, false);
    return LLVM::LLVMFuncOp::create(mb, mod.getLoc(), sym, fnTy);
  }

  Value mapScalar(Value v) const {
    auto it = scalarMap.find(v);
    return it != scalarMap.end() ? it->second : v;
  }

  Value computeFlat(OpBuilder &b, Location loc, const TileView &v, ArrayRef<Value> idxs) {
    Value flat = arith::ConstantIntOp::create(b, loc, i32, 0);
    for (int64_t d = 0; d < v.rank(); ++d) {
      if (v.strides[d] == 0) continue;
      Value term = idxs[d];
      if (v.strides[d] != 1) {
        Value s = arith::ConstantIntOp::create(b, loc, i32, v.strides[d]);
        term = arith::MulIOp::create(b, loc, term, s);
      }
      flat = arith::AddIOp::create(b, loc, flat, term);
    }
    return flat;
  }

  Value loadElem(OpBuilder &b, Location loc, const TileView &v, ArrayRef<Value> idxs) {
    if (v.isSplat())
      return mapScalar(v.constScalar);
    Type st = storageElemTy(v.elemTy);
    Value flat = computeFlat(b, loc, v, idxs);
    Value gep = LLVM::GEPOp::create(b, loc, llvmPtrTy, st, v.slot, ValueRange{flat});
    Value val = LLVM::LoadOp::create(b, loc, st, gep, storageAlign(v.elemTy));
    if (v.elemTy.isSignlessInteger(1))
      val = arith::TruncIOp::create(b, loc, i1, val);
    return val;
  }

  void storeElem(OpBuilder &b, Location loc, const TileView &v, ArrayRef<Value> idxs, Value val) {
    Type st = storageElemTy(v.elemTy);
    if (v.elemTy.isSignlessInteger(1))
      val = arith::ExtUIOp::create(b, loc, i8, val);
    Value flat = computeFlat(b, loc, v, idxs);
    Value gep = LLVM::GEPOp::create(b, loc, llvmPtrTy, st, v.slot, ValueRange{flat});
    LLVM::StoreOp::create(b, loc, val, gep, storageAlign(v.elemTy));
  }

  TileView makeContigView(Location loc, ArrayRef<int64_t> shape, Type elemTy) {
    int64_t total = 1;
    for (int64_t d : shape) total *= d;
    TileView v;
    v.slot = allocBss(loc, total, elemTy);
    v.shape.assign(shape.begin(), shape.end());
    v.strides.resize(shape.size());
    int64_t s = 1;
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
      v.strides[d] = shape[d] == 1 ? 0 : s;
      s *= shape[d];
    }
    v.elemTy = elemTy;
    return v;
  }

  void emitNestedLoop(OpBuilder &b, Location loc, ArrayRef<int64_t> shape,
                      llvm::function_ref<void(OpBuilder &, ArrayRef<Value>)> bodyFn) {
    Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
    Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
    SmallVector<Value, 2> idxs;
    auto rec = [&](auto &&self, size_t d) -> void {
      if (d == shape.size()) {
        bodyFn(b, idxs);
        return;
      }
      Value ub = arith::ConstantIntOp::create(b, loc, i32, shape[d]);
      auto lp = scf::ForOp::create(b, loc, c0, ub, c1);
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPoint(lp.getBody()->getTerminator());
      idxs.push_back(lp.getInductionVar());
      self(self, d + 1);
      idxs.pop_back();
    };
    rec(rec, 0);
  }

  void copyView(OpBuilder &b, Location loc, const TileView &dst, const TileView &src) {
    if (dst.slot == src.slot && !src.isSplat()) return;
    emitNestedLoop(b, loc, dst.shape, [&](OpBuilder &lb, ArrayRef<Value> idxs) {
      storeElem(lb, loc, dst, idxs, loadElem(lb, loc, src, idxs));
    });
  }

  Value loadBasePtr(OpBuilder &b, Location loc, const Ptr2DView &pv) {
    if (!pv.baseIsSlot)
      return mapScalar(pv.basePtr);
    Value raw = LLVM::LoadOp::create(b, loc, llvmPtrTy, pv.basePtr, 4);
    auto ptTy = tt::PointerType::get(pv.elemTy, tt::PtrAddrSpace::Global);
    return UnrealizedConversionCastOp::create(b, loc, ptTy, raw).getResult(0);
  }

  void storeBasePtr(OpBuilder &b, Location loc, Value slot, Value ptrVal) {
    Value raw = UnrealizedConversionCastOp::create(b, loc, llvmPtrTy, ptrVal).getResult(0);
    LLVM::StoreOp::create(b, loc, raw, slot, 4);
  }

  // Peel broadcast/splat to extract uniform scalar delta from ptr addptr(ptr, splat(scalar))
  bool matchUniformScalar(Value v, Value &outScalar) {
    auto it = viewMap.find(v);
    if (it != viewMap.end() && it->second.isSplat()) {
      outScalar = mapScalar(it->second.constScalar);
      return true;
    }
    return false;
  }

  LogicalResult lowerBlock(OpBuilder &b, Block &blk, SmallVectorImpl<Operation *> &toErase) {
    SmallVector<Operation *> ops;
    for (Operation &op : blk)
      if (!op.hasTrait<OpTrait::IsTerminator>())
        ops.push_back(&op);

    for (Operation *op : ops) {
      Location loc = op->getLoc();
      OpBuilder::InsertionGuard og(b);
      b.setInsertionPoint(op);

      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        if (failed(lowerForOp(b, forOp, toErase)))
          return failure();
        continue;
      }

      bool touchesTensor =
          llvm::any_of(op->getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
          llvm::any_of(op->getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
      if (!touchesTensor) {
        for (OpOperand &oper : op->getOpOperands())
          oper.set(mapScalar(oper.get()));
        continue;
      }

      // Check shapes (rank 1 or 2, total <= kMax2DTileElems)
      auto okShape = [](Type t) -> bool {
        auto rt = dyn_cast<RankedTensorType>(t);
        if (!rt) return true;
        if (rt.getRank() < 1 || rt.getRank() > 2 || !rt.hasStaticShape() || rt.getEncoding())
          return false;
        int64_t total = 1;
        for (int64_t d : rt.getShape()) total *= d;
        return total > 0 && total <= kMax2DTileElems;
      };
      if (!llvm::all_of(op->getOperandTypes(), okShape) ||
          !llvm::all_of(op->getResultTypes(), okShape))
        return op->emitOpError("unsupported 2D tile shape in Dot2DLowerer"), failure();

      // 1. arith.constant dense<v> -> zero-byte splat view!
      if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
        if (!dense || !dense.isSplat())
          return op->emitOpError("only splat dense constants supported in 2D"), failure();
        auto rt = cast<RankedTensorType>(cst.getType());
        Value s = arith::ConstantOp::create(b, loc, dense.getSplatValue<TypedAttr>());
        TileView v;
        v.constScalar = s;
        v.shape.assign(rt.getShape().begin(), rt.getShape().end());
        v.strides.assign(rt.getRank(), 0);
        v.elemTy = rt.getElementType();
        viewMap[cst.getResult()] = v;
        toErase.push_back(op);
        continue;
      }

      // 2. tt.splat -> zero-byte splat view (or Ptr2DView)!
      if (auto sp = dyn_cast<tt::SplatOp>(op)) {
        auto rt = cast<RankedTensorType>(sp.getResult().getType());
        Value src = mapScalar(sp.getSrc());
        if (auto pt = dyn_cast<tt::PointerType>(src.getType())) {
          Ptr2DView pv;
          pv.basePtr = src;
          pv.elemTy = pt.getPointeeType();
          pv.hasOff = false;
          pv.offView.shape.assign(rt.getShape().begin(), rt.getShape().end());
          pv.offView.strides.assign(rt.getRank(), 0);
          pv.offView.elemTy = i32;
          ptrMap[sp.getResult()] = pv;
          toErase.push_back(op);
          continue;
        }
        TileView v;
        v.constScalar = src;
        v.shape.assign(rt.getShape().begin(), rt.getShape().end());
        v.strides.assign(rt.getRank(), 0);
        v.elemTy = rt.getElementType();
        viewMap[sp.getResult()] = v;
        toErase.push_back(op);
        continue;
      }

      // 3. tt.make_range -> 1D .bss slot
      if (auto mr = dyn_cast<tt::MakeRangeOp>(op)) {
        auto rt = cast<RankedTensorType>(mr.getType());
        TileView v = makeContigView(loc, rt.getShape(), i32);
        emitNestedLoop(b, loc, rt.getShape(), [&](OpBuilder &lb, ArrayRef<Value> idxs) {
          Value val = idxs[0];
          if (mr.getStart() != 0)
            val = arith::AddIOp::create(lb, loc, arith::ConstantIntOp::create(lb, loc, i32, mr.getStart()), val);
          storeElem(lb, loc, v, idxs, val);
        });
        viewMap[mr.getResult()] = v;
        toErase.push_back(op);
        continue;
      }

      // 4. tt.expand_dims -> zero-byte view reshape!
      if (auto ed = dyn_cast<tt::ExpandDimsOp>(op)) {
        int64_t axis = ed.getAxis();
        auto vit = viewMap.find(ed.getSrc());
        if (vit != viewMap.end()) {
          TileView nv = vit->second;
          nv.shape.insert(nv.shape.begin() + axis, 1);
          nv.strides.insert(nv.strides.begin() + axis, 0);
          viewMap[ed.getResult()] = nv;
          toErase.push_back(op);
          continue;
        }
        auto pit = ptrMap.find(ed.getSrc());
        if (pit != ptrMap.end()) {
          Ptr2DView np = pit->second;
          np.offView.shape.insert(np.offView.shape.begin() + axis, 1);
          np.offView.strides.insert(np.offView.strides.begin() + axis, 0);
          ptrMap[ed.getResult()] = np;
          toErase.push_back(op);
          continue;
        }
        return op->emitOpError("expand_dims source missing"), failure();
      }

      // 5. tt.broadcast -> zero-byte stride=0 view!
      if (auto bc = dyn_cast<tt::BroadcastOp>(op)) {
        auto rt = cast<RankedTensorType>(bc.getType());
        auto vit = viewMap.find(bc.getSrc());
        if (vit != viewMap.end()) {
          TileView nv = vit->second;
          for (int64_t d = 0; d < rt.getRank(); ++d) {
            if (nv.shape[d] == 1 && rt.getDimSize(d) > 1) {
              nv.shape[d] = rt.getDimSize(d);
              nv.strides[d] = 0;
            }
          }
          viewMap[bc.getResult()] = nv;
          toErase.push_back(op);
          continue;
        }
        auto pit = ptrMap.find(bc.getSrc());
        if (pit != ptrMap.end()) {
          Ptr2DView np = pit->second;
          for (int64_t d = 0; d < rt.getRank(); ++d) {
            if (np.offView.shape[d] == 1 && rt.getDimSize(d) > 1) {
              np.offView.shape[d] = rt.getDimSize(d);
              np.offView.strides[d] = 0;
            }
          }
          ptrMap[bc.getResult()] = np;
          toErase.push_back(op);
          continue;
        }
        return op->emitOpError("broadcast source missing"), failure();
      }

      // 6. tt.addptr -> Ptr2DView (zero pointer array!)
      if (auto ap = dyn_cast<tt::AddPtrOp>(op)) {
        auto pit = ptrMap.find(ap.getPtr());
        if (pit == ptrMap.end())
          return op->emitOpError("2D addptr base missing"), failure();
        Ptr2DView np = pit->second;
        Value uniformOff;
        if (matchUniformScalar(ap.getOffset(), uniformOff)) {
          // Uniform scalar shift -> advance base pointer directly! (handles K-loop step!)
          Value curBase = loadBasePtr(b, loc, np);
          np.basePtr = tt::AddPtrOp::create(b, loc, curBase.getType(), curBase, uniformOff);
          np.baseIsSlot = false;
          ptrMap[ap.getResult()] = np;
          toErase.push_back(op);
          continue;
        }
        auto oit = viewMap.find(ap.getOffset());
        if (oit == viewMap.end())
          return op->emitOpError("2D addptr offset missing"), failure();
        if (!np.hasOff) {
          np.offView = oit->second;
          np.hasOff = true;
        } else {
          auto rt = cast<RankedTensorType>(ap.getType());
          TileView sum = makeContigView(loc, rt.getShape(), i32);
          emitNestedLoop(b, loc, rt.getShape(), [&](OpBuilder &lb, ArrayRef<Value> idxs) {
            Value a = loadElem(lb, loc, np.offView, idxs);
            Value o = loadElem(lb, loc, oit->second, idxs);
            storeElem(lb, loc, sum, idxs, arith::AddIOp::create(lb, loc, a, o));
          });
          np.offView = sum;
        }
        ptrMap[ap.getResult()] = np;
        toErase.push_back(op);
        continue;
      }

      // 7. tt.load (2D or 1D)
      if (auto load = dyn_cast<tt::LoadOp>(op)) {
        auto pit = ptrMap.find(load.getPtr());
        if (pit == ptrMap.end())
          return op->emitOpError("2D load ptr missing"), failure();
        auto rt = cast<RankedTensorType>(load.getType());
        Ptr2DView pv = pit->second;
        TileView res = makeContigView(loc, rt.getShape(), rt.getElementType());
        bool hasMask = bool(load.getMask());
        bool hasOther = bool(load.getOther());
        TileView mv = hasMask ? viewMap.lookup(load.getMask()) : TileView();
        TileView ov = hasOther ? viewMap.lookup(load.getOther()) : TileView();
        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        emitNestedLoop(b, loc, rt.getShape(), [&](OpBuilder &lb, ArrayRef<Value> idxs) {
          Value base = loadBasePtr(lb, loc, pv);
          Value off = pv.hasOff ? loadElem(lb, loc, pv.offView, idxs) : c0;
          Value ptr = tt::AddPtrOp::create(lb, loc, base.getType(), base, off);
          Value m = hasMask ? loadElem(lb, loc, mv, idxs) : Value();
          Value o = hasOther ? loadElem(lb, loc, ov, idxs) : Value();
          Value v = tt::LoadOp::create(lb, loc, ptr, m, o,
                                       load.getCachePolicy().value_or(Attribute()), load.getIsVolatile());
          storeElem(lb, loc, res, idxs, v);
        });
        viewMap[load.getResult()] = res;
        toErase.push_back(op);
        continue;
      }

      // 8. tt.store (2D or 1D)
      if (auto st = dyn_cast<tt::StoreOp>(op)) {
        auto pit = ptrMap.find(st.getPtr());
        if (pit == ptrMap.end())
          return op->emitOpError("2D store ptr missing"), failure();
        Ptr2DView pv = pit->second;
        TileView vv = viewMap.lookup(st.getValue());
        bool hasMask = bool(st.getMask());
        TileView mv = hasMask ? viewMap.lookup(st.getMask()) : TileView();
        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        emitNestedLoop(b, loc, vv.shape, [&](OpBuilder &lb, ArrayRef<Value> idxs) {
          Value base = loadBasePtr(lb, loc, pv);
          Value off = pv.hasOff ? loadElem(lb, loc, pv.offView, idxs) : c0;
          Value ptr = tt::AddPtrOp::create(lb, loc, base.getType(), base, off);
          Value val = loadElem(lb, loc, vv, idxs);
          Value m = hasMask ? loadElem(lb, loc, mv, idxs) : Value();
          tt::StoreOp::create(lb, loc, ptr, val, m,
                              st.getCachePolicy().value_or(Attribute()), st.getIgnoreCta());
        });
        toErase.push_back(op);
        continue;
      }

      // 9. tt.dot(A, B, C) -> RVV 1.0 vector<4xf32> outer-product (vfmacc.vf / vle32.v / vse32.v)
      //    when CORAL_ENABLE_RVV=1 and contiguous f32 B, C with N % 4 == 0; else scalar fallback.
      if (auto dot = dyn_cast<tt::DotOp>(op)) {
        TileView a = viewMap.lookup(dot.getA());
        TileView bv = viewMap.lookup(dot.getB());
        TileView cv = viewMap.lookup(dot.getC());
        auto rt = cast<RankedTensorType>(dot.getType());
        int64_t M = rt.getDimSize(0), N = rt.getDimSize(1), K = a.shape[1];
        TileView dst = cv.isSplat() ? makeContigView(loc, rt.getShape(), rt.getElementType()) : cv;
        if (cv.isSplat())
          copyView(b, loc, dst, cv);
        // Direct Zvt auto-wiring: when CORAL_ENABLE_ZVT=1, route supported 16x16x{16,32}
        // tt.dot ops straight to bare-ptr @coral_zvt_accumulate_{i8,f32,f16,bf16}
        // (implemented in coral_zvt_host.c + coral_zvt.S).
        const char *zvtEnv = std::getenv("CORAL_ENABLE_ZVT");
        if (zvtEnv && zvtEnv[0] == '1') {
          Type lhsTy = a.elemTy, rhsTy = bv.elemTy, accTy = rt.getElementType();
          const char *zvtSym = nullptr;
          if (lhsTy.isSignlessInteger(8) && rhsTy.isSignlessInteger(8) &&
              accTy.isSignlessInteger(32) && M == 16 && N == 16 && K == 32)
            zvtSym = "coral_zvt_accumulate_i8";
          else if (lhsTy.isF32() && rhsTy.isF32() && accTy.isF32() &&
                   M == 16 && N == 16 && K == 16)
            zvtSym = "coral_zvt_accumulate_f32";
          else if (lhsTy.isF16() && rhsTy.isF16() && accTy.isF32() &&
                   M == 16 && N == 16 && K == 16)
            zvtSym = "coral_zvt_accumulate_f16";
          else if (lhsTy.isBF16() && rhsTy.isBF16() && accTy.isF32() &&
                   M == 16 && N == 16 && K == 16)
            zvtSym = "coral_zvt_accumulate_bf16";
          if (zvtSym) {
            auto ensureContig = [&](TileView v) -> TileView {
              if (!v.isSplat() && v.strides[1] == 1 && v.strides[0] == v.shape[1])
                return v;
              TileView cpy = makeContigView(loc, v.shape, v.elemTy);
              copyView(b, loc, cpy, v);
              return cpy;
            };
            TileView aC = ensureContig(a);
            TileView bC = ensureContig(bv);
            auto mod = dot->getParentOfType<ModuleOp>();
            auto voidTy = LLVM::LLVMVoidType::get(b.getContext());
            auto fnTy = LLVM::LLVMFunctionType::get(voidTy, {llvmPtrTy, llvmPtrTy, llvmPtrTy}, false);
            auto callee = mod.lookupSymbol<LLVM::LLVMFuncOp>(zvtSym);
            if (!callee) {
              OpBuilder::InsertionGuard mg(b);
              b.setInsertionPointToStart(mod.getBody());
              callee = LLVM::LLVMFuncOp::create(b, loc, zvtSym, fnTy);
            }
            LLVM::CallOp::create(b, loc, callee, ValueRange{aC.slot, bC.slot, dst.slot});
            viewMap[dot.getResult()] = dst;
            toErase.push_back(op);
            continue;
          }
        }
        const char *rvvEnv = std::getenv("CORAL_ENABLE_RVV");
        bool useRvv = rvvEnv && rvvEnv[0] == '1' && rt.getElementType().isF32() &&
                      !bv.isSplat() && bv.strides[1] == 1 && dst.strides[1] == 1 &&
                      (N % 4 == 0);
        Value c0 = arith::ConstantIntOp::create(b, loc, i32, 0);
        Value c1 = arith::ConstantIntOp::create(b, loc, i32, 1);
        Value cm = arith::ConstantIntOp::create(b, loc, i32, M);
        Value cn = arith::ConstantIntOp::create(b, loc, i32, N);
        Value ck = arith::ConstantIntOp::create(b, loc, i32, K);
        if (useRvv) {
          Value c4 = arith::ConstantIntOp::create(b, loc, i32, 4);
          auto vecF32 = VectorType::get({4}, f32);
          auto lm = scf::ForOp::create(b, loc, c0, cm, c1);
          {
            OpBuilder::InsertionGuard gm(b);
            b.setInsertionPoint(lm.getBody()->getTerminator());
            Value m = lm.getInductionVar();
            auto ln = scf::ForOp::create(b, loc, c0, cn, c4);
            {
              OpBuilder::InsertionGuard gn(b);
              b.setInsertionPoint(ln.getBody()->getTerminator());
              Value n = ln.getInductionVar();
              Value cFlat = computeFlat(b, loc, dst, {m, n});
              Value cGep = LLVM::GEPOp::create(b, loc, llvmPtrTy, f32, dst.slot, ValueRange{cFlat});
              Value init = LLVM::LoadOp::create(b, loc, vecF32, cGep, 4);
              auto lk = scf::ForOp::create(b, loc, c0, ck, c1, ValueRange{init});
              {
                OpBuilder::InsertionGuard gk(b);
                b.setInsertionPointToEnd(lk.getBody());
                Value k = lk.getInductionVar();
                Value acc = lk.getRegionIterArg(0);
                Value av = loadElem(b, loc, a, {m, k});
                // Splat scalar a[m,k] into vector<4xf32> using LLVM poison+insert+shuffle
                Value poison = LLVM::PoisonOp::create(b, loc, vecF32);
                Value aIns = LLVM::InsertElementOp::create(b, loc, poison, av, c0);
                Value aSplat = LLVM::ShuffleVectorOp::create(
                    b, loc, aIns, poison, ArrayRef<int32_t>{0, 0, 0, 0});
                Value bFlat = computeFlat(b, loc, bv, {k, n});
                Value bGep = LLVM::GEPOp::create(b, loc, llvmPtrTy, f32, bv.slot, ValueRange{bFlat});
                Value bVec = LLVM::LoadOp::create(b, loc, vecF32, bGep, 4);
                Value next = LLVM::FMAOp::create(b, loc, aSplat, bVec, acc);
                scf::YieldOp::create(b, loc, ValueRange{next});
              }
              LLVM::StoreOp::create(b, loc, lk.getResult(0), cGep, 4);
            }
          }
        } else {
          auto lm = scf::ForOp::create(b, loc, c0, cm, c1);
          {
            OpBuilder::InsertionGuard gm(b);
            b.setInsertionPoint(lm.getBody()->getTerminator());
            Value m = lm.getInductionVar();
            auto ln = scf::ForOp::create(b, loc, c0, cn, c1);
            {
              OpBuilder::InsertionGuard gn(b);
              b.setInsertionPoint(ln.getBody()->getTerminator());
              Value n = ln.getInductionVar();
              Value init = loadElem(b, loc, dst, {m, n});
              auto lk = scf::ForOp::create(b, loc, c0, ck, c1, ValueRange{init});
              {
                OpBuilder::InsertionGuard gk(b);
                b.setInsertionPointToEnd(lk.getBody());
                Value k = lk.getInductionVar();
                Value acc = lk.getRegionIterArg(0);
                Value av = loadElem(b, loc, a, {m, k});
                Value bval = loadElem(b, loc, bv, {k, n});
                Value prod = arith::MulFOp::create(b, loc, av, bval);
                Value sum = arith::AddFOp::create(b, loc, acc, prod);
                scf::YieldOp::create(b, loc, ValueRange{sum});
              }
              storeElem(b, loc, dst, {m, n}, lk.getResult(0));
            }
          }
        }
        viewMap[dot.getResult()] = dst;
        toErase.push_back(op);
        continue;
      }

      // 10. arith.truncf f32->f16 and arith.extf f16->f32 (real IEEE-754 software helpers!)
      if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
        auto inTy = cast<RankedTensorType>(tr.getIn().getType());
        auto outTy = cast<RankedTensorType>(tr.getType());
        if (inTy.getElementType().isF32() && outTy.getElementType().isF16()) {
          TileView src = viewMap.lookup(tr.getIn());
          TileView dst = makeContigView(loc, outTy.getShape(), i16);
          auto fn = getOrDeclareHelper("coral_f32_to_f16", i16, {f32});
          emitNestedLoop(b, loc, outTy.getShape(), [&](OpBuilder &lb, ArrayRef<Value> idxs) {
            Value v = loadElem(lb, loc, src, idxs);
            Value h = LLVM::CallOp::create(lb, loc, fn, ValueRange{v}).getResult();
            storeElem(lb, loc, dst, idxs, h);
          });
          viewMap[tr.getResult()] = dst;
          toErase.push_back(op);
          continue;
        }
      }
      if (auto ex = dyn_cast<arith::ExtFOp>(op)) {
        auto inTy = cast<RankedTensorType>(ex.getIn().getType());
        auto outTy = cast<RankedTensorType>(ex.getType());
        if (inTy.getElementType().isF16() && outTy.getElementType().isF32()) {
          TileView src = viewMap.lookup(ex.getIn());
          TileView dst = makeContigView(loc, outTy.getShape(), f32);
          auto fn = getOrDeclareHelper("coral_f16_to_f32", f32, {i16});
          emitNestedLoop(b, loc, outTy.getShape(), [&](OpBuilder &lb, ArrayRef<Value> idxs) {
            Value h = loadElem(lb, loc, src, idxs);
            Value v = LLVM::CallOp::create(lb, loc, fn, ValueRange{h}).getResult();
            storeElem(lb, loc, dst, idxs, v);
          });
          viewMap[ex.getResult()] = dst;
          toErase.push_back(op);
          continue;
        }
      }

      // 11. Generic elementwise arith (addi/subi/muli/remsi/andi/ori/cmpi/addf/mulf/select...)
      if (op->getNumResults() != 1)
        return op->emitOpError("unsupported multi-result op in 2D lowering"), failure();
      auto rt = cast<RankedTensorType>(op->getResult(0).getType());
      TileView dst = makeContigView(loc, rt.getShape(), rt.getElementType());
      emitNestedLoop(b, loc, rt.getShape(), [&](OpBuilder &lb, ArrayRef<Value> idxs) {
        SmallVector<Value> args;
        for (Value oper : op->getOperands()) {
          if (isa<RankedTensorType>(oper.getType()))
            args.push_back(loadElem(lb, loc, viewMap.lookup(oper), idxs));
          else
            args.push_back(mapScalar(oper));
        }
        OperationState st(loc, op->getName());
        st.addOperands(args);
        st.addTypes(rt.getElementType());
        st.addAttributes(op->getAttrs());
        Value r = lb.create(st)->getResult(0);
        storeElem(lb, loc, dst, idxs, r);
      });
      viewMap[op->getResult(0)] = dst;
      toErase.push_back(op);
    }
    return success();
  }

  LogicalResult lowerForOp(OpBuilder &b, scf::ForOp forOp, SmallVectorImpl<Operation *> &toErase) {
    Location loc = forOp.getLoc();
    Value lb = mapScalar(forOp.getLowerBound());
    Value ub = mapScalar(forOp.getUpperBound());
    Value st = mapScalar(forOp.getStep());

    SmallVector<unsigned> ptrIters, tileIters;
    SmallVector<Value> ptrBaseSlots;
    SmallVector<TileView> tileAccs;

    for (unsigned idx = 0; idx < forOp.getNumRegionIterArgs(); ++idx) {
      Value init = forOp.getInitArgs()[idx];
      auto rt = dyn_cast<RankedTensorType>(init.getType());
      if (!rt)
        return forOp.emitOpError("scalar iter_arg inside 2D loop not yet wired"), failure();
      if (isa<tt::PointerType>(rt.getElementType())) {
        Ptr2DView pv = ptrMap.lookup(init);
        Value bSlot = allocBss(loc, 1, llvmPtrTy);
        storeBasePtr(b, loc, bSlot, loadBasePtr(b, loc, pv));
        Ptr2DView iterPv = pv;
        iterPv.basePtr = bSlot;
        iterPv.baseIsSlot = true;
        ptrMap[forOp.getRegionIterArg(idx)] = iterPv;
        ptrMap[forOp.getResult(idx)] = iterPv;
        ptrIters.push_back(idx);
        ptrBaseSlots.push_back(bSlot);
      } else {
        TileView iv = viewMap.lookup(init);
        TileView acc = makeContigView(loc, rt.getShape(), rt.getElementType());
        copyView(b, loc, acc, iv);
        viewMap[forOp.getRegionIterArg(idx)] = acc;
        viewMap[forOp.getResult(idx)] = acc;
        tileIters.push_back(idx);
        tileAccs.push_back(acc);
      }
    }

    auto newFor = scf::ForOp::create(b, loc, lb, ub, st);
    scalarMap[forOp.getInductionVar()] = newFor.getInductionVar();
    Block &oldBody = *forOp.getBody();
    Block &newBody = *newFor.getBody();
    auto oldYield = cast<scf::YieldOp>(oldBody.getTerminator());
    SmallVector<Value> oldYieldVals(oldYield.getOperands().begin(), oldYield.getOperands().end());
    Operation *newTerm = newBody.getTerminator();
    newBody.getOperations().splice(newTerm->getIterator(), oldBody.getOperations(),
                                   oldBody.begin(), oldYield->getIterator());
    {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPoint(newTerm);
      SmallVector<Operation *> bodyErase;
      if (failed(lowerBlock(b, newBody, bodyErase)))
        return failure();
      for (unsigned k = 0; k < ptrIters.size(); ++k) {
        Ptr2DView ypv = ptrMap.lookup(oldYieldVals[ptrIters[k]]);
        storeBasePtr(b, loc, ptrBaseSlots[k], loadBasePtr(b, loc, ypv));
      }
      for (unsigned k = 0; k < tileIters.size(); ++k) {
        TileView yv = viewMap.lookup(oldYieldVals[tileIters[k]]);
        copyView(b, loc, tileAccs[k], yv);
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

} // namespace

LogicalResult lower2DDotFunc(tt::FuncOp func) {
  Dot2DLowerer lowerer(func);
  return lowerer.run();
}

} // namespace mlir::triton::coral
