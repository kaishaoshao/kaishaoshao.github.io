// CoralRvvIntrinsicsPass.cpp — Ch06 路线 B（MLIR -> llvm.intr.riscv.* 可伸缩内建指令）：
// 直接把标准 MLIR `vector` 方言不好表达、或 LLVM 自动向量化器选不出来的 RVV 特色算子
// 降级为可扩展 RVV 1.0 LLVM Intrinsics（仍由 LLVM 完成寄存器分配、spill 与指令调度）。
//
// 当前支持（按可配 LMUL=1/2/4 发射动态 `vsetvli` 循环）：
//   1. `coral_intr_cumsum_i32(ptr in, ptr out, i32 n)`
//      -> `vsetvli` + `vle32.v` + `vslideup.vx` (Hillis-Steele) + `vadd.vv/vx` + `vse32.v`
//   2. `coral_intr_find_eq_i32(ptr in, i32 target, i32 n) -> i32`
//      -> `vsetvli` + `vle32.v` + `vmseq.vx` + `vfirst.m` (argmax/argmin 并列下标核心)
//   3. `coral_intr_select_eq_i32(ptr a, ptr b, i32 target, ptr out, i32 n)`
//      -> `vsetvli` + `vle32.v` + `vmseq.vx` + `vmerge.vvm` + `vse32.v`
//   4. `coral_intr_nclip_i32_to_i16(ptr in, i32 shift, ptr out, i32 n)`
//      -> `vsetvli` + `vle32.v` + `vnclip.wx (RNU=0)` + `vse16.v` (第 9 章量化窄化基础)
//
// 使用说明：在 LLVM Dialect 阶段（或只包含这些函数声明的 ModuleOp）运行本 Pass，
// `mlir-translate --mlir-to-llvmir` 会自动补齐重载 intrinsic 声明。
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

static int64_t sanitizeIntrLmul(int64_t lmul) {
  if (lmul >= 4)
    return 4;
  if (lmul >= 2)
    return 2;
  return 1;
}

// RVV vsetvli vlmul 编码：m1=0, m2=1, m4=2；vsew 编码：e32=2。
static int32_t lmulToVtypeCode(int64_t lmul) {
  if (lmul == 4)
    return 2;
  if (lmul == 2)
    return 1;
  return 0;
}

static Value cI32(OpBuilder &b, Location loc, int32_t v) {
  return LLVM::ConstantOp::create(b, loc, b.getI32Type(), b.getI32IntegerAttr(v));
}

static Value emitIntrinsic(OpBuilder &b, Location loc, Type resTy,
                           StringRef name, ValueRange args) {
  if (resTy)
    return LLVM::CallIntrinsicOp::create(b, loc, resTy, b.getStringAttr(name),
                                         args)
        .getResults();
  LLVM::CallIntrinsicOp::create(b, loc, TypeRange{}, b.getStringAttr(name), args,
                                LLVM::FastmathFlagsAttr{});
  return Value();
}

static Value emitVsetvliE32(OpBuilder &b, Location loc, Value avl, int64_t lmul) {
  return emitIntrinsic(b, loc, b.getI32Type(), "llvm.riscv.vsetvli",
                       {avl, cI32(b, loc, /*e32=*/2),
                        cI32(b, loc, lmulToVtypeCode(lmul))});
}

static Value emitVle(OpBuilder &b, Location loc, Type vecTy, Value ptr, Value vl) {
  Value poison = LLVM::PoisonOp::create(b, loc, vecTy);
  return emitIntrinsic(b, loc, vecTy, "llvm.riscv.vle", {poison, ptr, vl});
}

static void emitVse(OpBuilder &b, Location loc, Value vec, Value ptr, Value vl) {
  (void)emitIntrinsic(b, loc, Type(), "llvm.riscv.vse", {vec, ptr, vl});
}

static LLVM::LLVMFuncOp resetFuncBody(ModuleOp mod, StringRef name,
                                      LLVM::LLVMFunctionType fnTy) {
  if (auto existing = mod.lookupSymbol<LLVM::LLVMFuncOp>(name)) {
    if (existing.getFunctionType() == fnTy) {
      while (!existing.getBody().empty())
        existing.getBody().front().erase();
      existing.setPublic();
      existing.setLinkage(LLVM::Linkage::External);
      return existing;
    }
    return nullptr;
  }
  return nullptr;
}

// 1) coral_intr_cumsum_i32(ptr in, ptr out, i32 n)
//    Hillis-Steele: 每个 strip 内用 vslideup.vx 偏移 1, 2, 4, ... 做向量内前缀和，
//    再加跨 strip 标量 carry。
static void buildCumsumI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vi32 = LLVM::getVectorType(i32, static_cast<unsigned>(2 * lmul),
                                  /*isScalable=*/true);

  Block *entry = fn.addEntryBlock(b);
  Block *header = b.createBlock(&fn.getBody());
  Block *body = b.createBlock(&fn.getBody());
  Block *exit = b.createBlock(&fn.getBody());

  b.setInsertionPointToEnd(entry);
  Value idxInit = cI32(b, loc, 0);
  Value carryInit = cI32(b, loc, 0);
  LLVM::BrOp::create(b, loc, ValueRange{idxInit, carryInit}, header);

  Value idx = header->addArgument(i32, loc);
  Value carry = header->addArgument(i32, loc);
  Value inPtr = entry->getArgument(0);
  Value outPtr = entry->getArgument(1);
  Value n = entry->getArgument(2);

  b.setInsertionPointToEnd(header);
  Value cond = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult, idx, n);
  LLVM::CondBrOp::create(b, loc, cond, body, ValueRange{}, exit, ValueRange{});

  b.setInsertionPointToEnd(body);
  Value rem = LLVM::SubOp::create(b, loc, n, idx);
  Value vl = emitVsetvliE32(b, loc, rem, lmul);
  Value inOff = LLVM::GEPOp::create(b, loc, ptr, i32, inPtr, ValueRange{idx});
  Value outOff = LLVM::GEPOp::create(b, loc, ptr, i32, outPtr, ValueRange{idx});
  Value v = emitVle(b, loc, vi32, inOff, vl);
  Value poison = LLVM::PoisonOp::create(b, loc, vi32);
  Value zeroVec = emitIntrinsic(b, loc, vi32, "llvm.riscv.vmv.v.x",
                                {poison, cI32(b, loc, 0), vl});

  // VLEN=128, e32 -> VLMAX = 4 * lmul，Hillis-Steele 步长 1, 2, ..., VLMAX/2。
  int64_t vlmax = 4 * lmul;
  for (int64_t off = 1; off < vlmax; off <<= 1) {
    // policy=3 (ta|ma) 下前 off 个 lane 保持 passthru=0，再与 v 相加。
    Value shifted = emitIntrinsic(b, loc, vi32, "llvm.riscv.vslideup",
                                  {zeroVec, v, cI32(b, loc, static_cast<int32_t>(off)),
                                   vl, cI32(b, loc, 3)});
    v = emitIntrinsic(b, loc, vi32, "llvm.riscv.vadd", {poison, v, shifted, vl});
  }
  v = emitIntrinsic(b, loc, vi32, "llvm.riscv.vadd", {poison, v, carry, vl});
  emitVse(b, loc, v, outOff, vl);

  // 更新 carry = out[idx + vl - 1]，供下一个 strip 累加。
  Value lastIdx = LLVM::SubOp::create(
      b, loc, LLVM::AddOp::create(b, loc, idx, vl), cI32(b, loc, 1));
  Value lastPtr = LLVM::GEPOp::create(b, loc, ptr, i32, outPtr, ValueRange{lastIdx});
  Value nextCarry = LLVM::LoadOp::create(b, loc, i32, lastPtr);
  Value nextIdx = LLVM::AddOp::create(b, loc, idx, vl);
  LLVM::BrOp::create(b, loc, ValueRange{nextIdx, nextCarry}, header);

  b.setInsertionPointToEnd(exit);
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 2) coral_intr_find_eq_i32(ptr in, i32 target, i32 n) -> i32
//    返回第一个等于 target 的下标（否则 -1），直接用于 argmax/argmin 并列破平。
static void buildFindEqI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Type i1 = b.getI1Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, /*isScalable=*/true);
  Type vmask = LLVM::getVectorType(i1, nScale, /*isScalable=*/true);

  Block *entry = fn.addEntryBlock(b);
  Block *header = b.createBlock(&fn.getBody());
  Block *body = b.createBlock(&fn.getBody());
  Block *found = b.createBlock(&fn.getBody());
  Block *cont = b.createBlock(&fn.getBody());
  Block *notFound = b.createBlock(&fn.getBody());

  b.setInsertionPointToEnd(entry);
  LLVM::BrOp::create(b, loc, ValueRange{cI32(b, loc, 0)}, header);

  Value idx = header->addArgument(i32, loc);
  Value inPtr = entry->getArgument(0);
  Value target = entry->getArgument(1);
  Value n = entry->getArgument(2);

  b.setInsertionPointToEnd(header);
  Value cond = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult, idx, n);
  LLVM::CondBrOp::create(b, loc, cond, body, ValueRange{}, notFound, ValueRange{});

  b.setInsertionPointToEnd(body);
  Value rem = LLVM::SubOp::create(b, loc, n, idx);
  Value vl = emitVsetvliE32(b, loc, rem, lmul);
  Value inOff = LLVM::GEPOp::create(b, loc, ptr, i32, inPtr, ValueRange{idx});
  Value v = emitVle(b, loc, vi32, inOff, vl);
  Value mask = emitIntrinsic(b, loc, vmask, "llvm.riscv.vmseq", {v, target, vl});
  Value first = emitIntrinsic(b, loc, i32, "llvm.riscv.vfirst", {mask, vl});
  Value isHit = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::sge, first,
                                     cI32(b, loc, 0));
  LLVM::CondBrOp::create(b, loc, isHit, found, ValueRange{first}, cont, ValueRange{});

  Value hitFirst = found->addArgument(i32, loc);
  b.setInsertionPointToEnd(found);
  Value hitIdx = LLVM::AddOp::create(b, loc, idx, hitFirst);
  LLVM::ReturnOp::create(b, loc, hitIdx);

  b.setInsertionPointToEnd(cont);
  Value nextIdx = LLVM::AddOp::create(b, loc, idx, vl);
  LLVM::BrOp::create(b, loc, ValueRange{nextIdx}, header);

  b.setInsertionPointToEnd(notFound);
  LLVM::ReturnOp::create(b, loc, cI32(b, loc, -1));
}

// 3) coral_intr_select_eq_i32(ptr a, ptr b, i32 target, ptr out, i32 n)
//    out[i] = (a[i] == target) ? a[i] : b[i]  (演示 vmseq.vx + vmerge.vvm)
static void buildSelectEqI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Type i1 = b.getI1Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, /*isScalable=*/true);
  Type vmask = LLVM::getVectorType(i1, nScale, /*isScalable=*/true);

  Block *entry = fn.addEntryBlock(b);
  Block *header = b.createBlock(&fn.getBody());
  Block *body = b.createBlock(&fn.getBody());
  Block *exit = b.createBlock(&fn.getBody());

  b.setInsertionPointToEnd(entry);
  LLVM::BrOp::create(b, loc, ValueRange{cI32(b, loc, 0)}, header);

  Value idx = header->addArgument(i32, loc);
  Value aPtr = entry->getArgument(0);
  Value bPtr = entry->getArgument(1);
  Value target = entry->getArgument(2);
  Value outPtr = entry->getArgument(3);
  Value n = entry->getArgument(4);

  b.setInsertionPointToEnd(header);
  Value cond = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult, idx, n);
  LLVM::CondBrOp::create(b, loc, cond, body, ValueRange{}, exit, ValueRange{});

  b.setInsertionPointToEnd(body);
  Value rem = LLVM::SubOp::create(b, loc, n, idx);
  Value vl = emitVsetvliE32(b, loc, rem, lmul);
  Value aOff = LLVM::GEPOp::create(b, loc, ptr, i32, aPtr, ValueRange{idx});
  Value bOff = LLVM::GEPOp::create(b, loc, ptr, i32, bPtr, ValueRange{idx});
  Value outOff = LLVM::GEPOp::create(b, loc, ptr, i32, outPtr, ValueRange{idx});
  Value va = emitVle(b, loc, vi32, aOff, vl);
  Value vb = emitVle(b, loc, vi32, bOff, vl);
  Value mask = emitIntrinsic(b, loc, vmask, "llvm.riscv.vmseq", {va, target, vl});
  Value poison = LLVM::PoisonOp::create(b, loc, vi32);
  Value merged = emitIntrinsic(b, loc, vi32, "llvm.riscv.vmerge",
                               {poison, vb, va, mask, vl});
  emitVse(b, loc, merged, outOff, vl);
  Value nextIdx = LLVM::AddOp::create(b, loc, idx, vl);
  LLVM::BrOp::create(b, loc, ValueRange{nextIdx}, header);

  b.setInsertionPointToEnd(exit);
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 4) coral_intr_nclip_i32_to_i16(ptr in, i32 shift, ptr out, i32 n)
//    演示饱和窄化 vnclip.wx (vxrm=0 RNU) + vse16.v（量化算子核心指令）。
static void buildNclipI32ToI16(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Type i16 = b.getI16Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, /*isScalable=*/true);
  Type vi16 = LLVM::getVectorType(i16, nScale, /*isScalable=*/true);

  Block *entry = fn.addEntryBlock(b);
  Block *header = b.createBlock(&fn.getBody());
  Block *body = b.createBlock(&fn.getBody());
  Block *exit = b.createBlock(&fn.getBody());

  b.setInsertionPointToEnd(entry);
  LLVM::BrOp::create(b, loc, ValueRange{cI32(b, loc, 0)}, header);

  Value idx = header->addArgument(i32, loc);
  Value inPtr = entry->getArgument(0);
  Value shift = entry->getArgument(1);
  Value outPtr = entry->getArgument(2);
  Value n = entry->getArgument(3);

  b.setInsertionPointToEnd(header);
  Value cond = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult, idx, n);
  LLVM::CondBrOp::create(b, loc, cond, body, ValueRange{}, exit, ValueRange{});

  b.setInsertionPointToEnd(body);
  Value rem = LLVM::SubOp::create(b, loc, n, idx);
  Value vl = emitVsetvliE32(b, loc, rem, lmul);
  Value inOff = LLVM::GEPOp::create(b, loc, ptr, i32, inPtr, ValueRange{idx});
  Value outOff = LLVM::GEPOp::create(b, loc, ptr, i16, outPtr, ValueRange{idx});
  Value v = emitVle(b, loc, vi32, inOff, vl);
  Value poison16 = LLVM::PoisonOp::create(b, loc, vi16);
  // vxrm=0 (rnu: round-to-nearest-up)
  Value clipped = emitIntrinsic(b, loc, vi16, "llvm.riscv.vnclip",
                                {poison16, v, shift, cI32(b, loc, 0), vl});
  emitVse(b, loc, clipped, outOff, vl);
  Value nextIdx = LLVM::AddOp::create(b, loc, idx, vl);
  LLVM::BrOp::create(b, loc, ValueRange{nextIdx}, header);

  b.setInsertionPointToEnd(exit);
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

struct CoralRvvIntrinsicsPass
    : public PassWrapper<CoralRvvIntrinsicsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralRvvIntrinsicsPass)

  int64_t lmul = 1;

  CoralRvvIntrinsicsPass() = default;
  explicit CoralRvvIntrinsicsPass(int64_t lmulFactor)
      : lmul(sanitizeIntrLmul(lmulFactor)) {}

  StringRef getArgument() const final { return "coral-rvv-intrinsics"; }
  StringRef getDescription() const final {
    return "Lower RVV-specific stubs directly to scalable llvm.intr.riscv.* intrinsics";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();
    Type i32 = IntegerType::get(ctx, 32);
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    Type voidTy = LLVM::LLVMVoidType::get(ctx);

    if (auto fn = resetFuncBody(
            mod, "coral_intr_cumsum_i32",
            LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32}))) {
      buildCumsumI32(fn, lmul);
    }
    if (auto fn = resetFuncBody(
            mod, "coral_intr_find_eq_i32",
            LLVM::LLVMFunctionType::get(i32, {ptr, i32, i32}))) {
      buildFindEqI32(fn, lmul);
    }
    if (auto fn = resetFuncBody(
            mod, "coral_intr_select_eq_i32",
            LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32, ptr, i32}))) {
      buildSelectEqI32(fn, lmul);
    }
    if (auto fn = resetFuncBody(
            mod, "coral_intr_nclip_i32_to_i16",
            LLVM::LLVMFunctionType::get(voidTy, {ptr, i32, ptr, i32}))) {
      buildNclipI32ToI16(fn, lmul);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralRvvIntrinsicsPass(int64_t lmul = 1) {
  return std::make_unique<CoralRvvIntrinsicsPass>(lmul);
}

} // namespace mlir::coral
