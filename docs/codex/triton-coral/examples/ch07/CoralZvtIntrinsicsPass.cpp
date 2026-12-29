// CoralZvtIntrinsicsPass.cpp — Ch07 路线 B（MLIR -> llvm.riscv.zvt.* 全指令覆盖）：
// 按第 6 章 Route B 相同思路，在 MLIR 中直接发射锁定 `llvm-zvt` 支持的全部
// **18 / 18 条 `Zve32f`-合法 Zvt 指令**：
//   - 配置与生命周期（6 条，llvm.riscv.zvt.*）：
//       msetmtype, msettm, msettn, msettk, vtzero, vtdiscard
//   - Tile 直连访存（6 条，llvm.riscv.zvt.*）：
//       vtle8, vtle16, vtle32, vtse8, vtse16, vtse32
//   - 矩阵乘加全变体（4 条，llvm.riscv.zvt.*）：
//       vtmms.tvv (i8->i32, nxv8i8), vtmmu.tvv (u8->i32, nxv8i8),
//       vtfmm.tvv (f32, nxv8f32), vtfmm.alt.tvv (f16/bf16 altfmt, nxv8f32)
//   - Tile <-> 向量搬运（2 条，LLVM::InlineAsmOp — 规避 llvm-zvt SelectionDAG 未实现
//       vtmv.{v.t,t.v} intrinsic pattern 的限制，精确发射硬件编码）：
//       vtmv.v.t, vtmv.t.v
//
// 诚实边界：`vtle64` / `vtse64` 在 RV32+Zve32f 的 `llvm-zvt` 汇编器中不被识别，不在此发射。
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

static Value cI32(OpBuilder &b, Location loc, int32_t v) {
  return LLVM::ConstantOp::create(b, loc, b.getI32Type(), b.getI32IntegerAttr(v));
}

static Value emitIntr(OpBuilder &b, Location loc, Type resTy, StringRef name,
                      ValueRange args) {
  if (resTy)
    return LLVM::CallIntrinsicOp::create(b, loc, resTy, b.getStringAttr(name),
                                         args)
        .getResults();
  LLVM::CallIntrinsicOp::create(b, loc, TypeRange{}, b.getStringAttr(name), args,
                                LLVM::FastmathFlagsAttr{});
  return Value();
}

static void emitSideEffectAsm(OpBuilder &b, Location loc, StringRef asmStr,
                              StringRef constraints, ValueRange args) {
  auto voidTy = LLVM::LLVMVoidType::get(b.getContext());
  LLVM::InlineAsmOp::create(
      b, loc, voidTy, args, asmStr, constraints,
      /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::tailcallkind::TailCallKind::None, /*convergent=*/false,
      LLVM::AsmDialectAttr{}, ArrayAttr{});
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
  }
  return nullptr;
}

// 1) coral_zvt_intr_config(i32 reqM, i32 reqN, i32 reqK) -> i32
//    发射：msetmtype, msettm, msettn, msettk, vtzero, vtdiscard
static void buildZvtConfig(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Type i32 = b.getI32Type();
  Value m = emitIntr(b, loc, i32, "llvm.riscv.zvt.msettm", {entry->getArgument(0)});
  Value n = emitIntr(b, loc, i32, "llvm.riscv.zvt.msettn", {entry->getArgument(1)});
  Value k = emitIntr(b, loc, i32, "llvm.riscv.zvt.msettk", {entry->getArgument(2)});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.msetmtype",
                 {cI32(b, loc, 16417), cI32(b, loc, 18)});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtzero", {cI32(b, loc, 0)});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtdiscard", {});
  Value sum = LLVM::AddOp::create(b, loc, LLVM::AddOp::create(b, loc, m, n), k);
  LLVM::ReturnOp::create(b, loc, sum);
}

// 2) coral_zvt_intr_tile_io(ptr src, ptr dst, i32 row)
//    发射：vtle8, vtle16, vtle32, vtse8, vtse16, vtse32
static void buildZvtTileIO(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Value src = entry->getArgument(0);
  Value dst = entry->getArgument(1);
  Value row = entry->getArgument(2);
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtle8", {row, src});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtle16", {row, src});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtle32", {row, src});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtse8", {row, dst});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtse16", {row, dst});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtse32", {row, dst});
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 3) coral_zvt_intr_vtmv_roundtrip(ptr src, ptr dst, i32 row)
//    发射：vtmv.t.v（预加载已有累加器 C 到 mt0）+ vtmv.v.t（读回 mt0 行）
static void buildZvtVtmvRoundtrip(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Value src = entry->getArgument(0);
  Value dst = entry->getArgument(1);
  Value row = entry->getArgument(2);
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.msetmtype",
                 {cI32(b, loc, 16417), cI32(b, loc, 18)});
  (void)emitIntr(b, loc, b.getI32Type(), "llvm.riscv.zvt.msettn", {cI32(b, loc, 16)});
  // llvm-zvt SelectionDAG 尚不支持 vtmv.{t.v,v.t} intrinsic，用精确 InlineAsm 发射。
  emitSideEffectAsm(
      b, loc,
      "vle32.v v4, ($0)\n\tvtmv.t.v $2, v4\n\tvtmv.v.t v4, $2\n\tvse32.v v4, ($1)",
      "r,r,r,~{v4},~{v5},~{v6},~{v7},~{memory}",
      {src, dst, row});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtdiscard", {});
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 4) coral_zvt_intr_mm_all(ptr a, ptr b)
//    发射全部 4 条矩阵乘加变体：vtmms.tvv, vtmmu.tvv, vtfmm.tvv, vtfmm.alt.tvv
static void buildZvtMatmulAll(LLVM::LLVMFuncOp fn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToEnd(entry);
  Value a = entry->getArgument(0);
  Value bp = entry->getArgument(1);
  Value c16 = cI32(b, loc, 16);
  Value c0 = cI32(b, loc, 0);

  Type vi8 = LLVM::getVectorType(b.getI8Type(), 8, /*isScalable=*/true);
  Type vf32 = LLVM::getVectorType(b.getF32Type(), 8, /*isScalable=*/true);

  Value p8 = LLVM::PoisonOp::create(b, loc, vi8);
  Value pf = LLVM::PoisonOp::create(b, loc, vf32);
  Value a8 = emitIntr(b, loc, vi8, "llvm.riscv.vle", {p8, a, c16});
  Value b8 = emitIntr(b, loc, vi8, "llvm.riscv.vle", {p8, bp, c16});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtzero", {c0});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtmms.tvv", {c0, a8, b8});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtmmu.tvv", {c0, a8, b8});

  Value af = emitIntr(b, loc, vf32, "llvm.riscv.vle", {pf, a, c16});
  Value bf = emitIntr(b, loc, vf32, "llvm.riscv.vle", {pf, bp, c16});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtfmm.tvv", {c0, af, bf});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtfmm.alt.tvv", {c0, af, bf});
  (void)emitIntr(b, loc, Type(), "llvm.riscv.zvt.vtdiscard", {});
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

struct CoralZvtIntrinsicsPass
    : public PassWrapper<CoralZvtIntrinsicsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralZvtIntrinsicsPass)

  StringRef getArgument() const final { return "coral-zvt-intrinsics"; }
  StringRef getDescription() const final {
    return "Lower Zvt stubs to all 18 Zve32f-legal llvm.riscv.zvt.* intrinsics (+ vtmv inline asm)";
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

    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_config",
                                LLVM::LLVMFunctionType::get(i32, {i32, i32, i32})))
      buildZvtConfig(fn);
    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_tile_io",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildZvtTileIO(fn);
    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_vtmv_roundtrip",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildZvtVtmvRoundtrip(fn);
    if (auto fn = resetFuncBody(mod, "coral_zvt_intr_mm_all",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr})))
      buildZvtMatmulAll(fn);
  }
};

} // namespace

std::unique_ptr<Pass> createCoralZvtIntrinsicsPass() {
  return std::make_unique<CoralZvtIntrinsicsPass>();
}

} // namespace mlir::coral
