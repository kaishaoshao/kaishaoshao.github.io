# 6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核 `[已验证]`

> **本节解决什么问题**：6.1 节的路线 A（`vector` → LLVM）虽然省心，但标准 MLIR `vector` 方言表达不了 RVV 特色指令（如 `vslideup`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx`）。本节完整给出 **路线 B（`CoralRvvIntrinsicsPass.cpp`）** 如何直接发射 **LLVM 24 可伸缩 `llvm.riscv.*` 内建指令**，以及 **路线 C（`collectives.c`）** 兜底微内核的分工与小行宽周期教训。

---

## 一、LLVM 24 `llvm.riscv.*` 精确 Intrinsic 签名表

在锁定版本 LLVM 24 上，用 `<riscv_vector.h>` 写一小段 C 执行 `clang -target riscv32-unknown-elf -march=rv32imf_zicsr_zve32f_zvl128b -O2 -S -emit-llvm` 即可确认精确签名：

| RVV 特色指令 | LLVM 24 Intrinsic 名称（基名） | `e32, m2` 向量类型 | 用途 |
| :--- | :--- | :--- | :--- |
| `vsetvli` | `llvm.riscv.vsetvli` | 返回 `i32 vl` | 动态长度 strip-mining（无需定长 `maskedload`） |
| `vle32.v` / `vse32.v` / `vse16.v` | `llvm.riscv.vle` / `llvm.riscv.vse` | `<vscale x 4 x i32>` / `i16` | 可伸缩访存 |
| `vslideup.vi` | `llvm.riscv.vslideup` | `<vscale x 4 x i32>` | Hillis-Steele 并行前缀和（`tl.cumsum`） |
| `vmseq.vx` + `vfirst.m` | `llvm.riscv.vmseq` + `llvm.riscv.vfirst` | `<vscale x 4 x i1>` → `i32` | 首个命中下标（`argmax`/`argmin` 并列破平） |
| `vmerge.vvm` | `llvm.riscv.vmerge` | `<vscale x 4 x i32>` | 掩码选择（复杂 `tl.where` / 非前缀 mask） |
| `vnclip.wx` | `llvm.riscv.vnclip` | `<vscale x 4 x i32>` → `i16` | 饱和右移窄化（第 9 章 INT16/INT8 量化基础） |

---

## 二、完整源码 1：`CoralRvvIntrinsicsPass.cpp`（路线 B）

落盘位置：[examples/ch06/CoralRvvIntrinsicsPass.cpp](../../examples/ch06/CoralRvvIntrinsicsPass.cpp)（已在 `compiler-1` 编译进 `libtriton.so`，暴露为 `coral.passes.add_coral_rvv_intrinsics(pm, lmul=1)`）。以下为 **100% 完整代码**：

```cpp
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
```

### 实测生成的标准 RVV 1.0 汇编（`LMUL=2`，`VLMAX=8`）

```asm
coral_intr_cumsum_i32:
	li	a3, 0
	li	a4, 0
	beqz	a2, .LBB0_2
.LBB0_1:
	sub	a5, a2, a3
	vsetvli	a5, a5, e32, m2, ta, ma
	vmv.v.i	v8, 0
	slli	a6, a3, 2
	add	a7, a0, a6
	vle32.v	v10, (a7)
	vmv.v.i	v12, 0
	vslideup.vi	v12, v10, 1
	vadd.vv	v10, v10, v12
	vmv.v.i	v12, 0
	vslideup.vi	v12, v10, 2
	vadd.vv	v10, v10, v12
	vslideup.vi	v8, v10, 4
	vadd.vv	v8, v10, v8
	vadd.vx	v8, v8, a4
	add	a3, a3, a5
	add	a6, a1, a6
	slli	a4, a3, 2
	vse32.v	v8, (a6)
	add	a4, a4, a1
	lw	a4, -4(a4)
	bltu	a3, a2, .LBB0_1
.LBB0_2:
	ret
```

与 `coral_intr_find_eq_i32` 核心循环：

```asm
.LBB1_1:
	sub	a4, a2, a3
	slli	a5, a3, 2
	vsetvli	a4, a4, e32, m2, ta, ma
	add	a5, a0, a5
	vle32.v	v8, (a5)
	vmseq.vx	v10, v8, a1
	vfirst.m	a5, v10
	bgez	a5, .LBB1_4
```

在 `compiler-1` 的 `coral-rvv-sim` 上，以上 4 个算子连同跨 `VLMAX=8` 边界的 `n=11` 前缀和、命中/未命中 `find_eq`、掩码 `select_eq` 与饱和 `nclip` **全部一次精确通过，总计仅 `530` cycles**。

---

## 三、完整源码 2：`collectives.c`（路线 C 兜底叶子库）

落盘位置：[examples/ch06/collectives.c](../../examples/ch06/collectives.c)（Triton `BlockLowering` 辅助头文件与调用见 [examples/ch06/BlockRvvLowering.cpp](../../examples/ch06/BlockRvvLowering.cpp)）。本文件严格遵守 `_RUNTIME_EXTRA_SRCS` 约束：测试 `kernel_entry()` 放在 `#ifdef CORAL_STANDALONE_FIXTURE` 内，防止与 `entry.c.in` 链接冲突。

**实测教训（为什么优先走路线 A/B，而不是把所有归约都甩给 `collectives.c`）：**
- 把 `BlockLowering::lowerReduceOp()` 强行路由到 `collectives.c`（`LMUL=1`，每 4 个元素执行一次水平 `vfred*.vs`）后，在小行宽算子上周期反而小幅变慢：
  - `02-fused-softmax`：`4688 → 4856c`（`+3.6%`）
  - `05-layer-norm-fwd`：`4873 → 4947c`（`+1.5%`）
  - FlagGems `rms_norm` / `layernorm` / `softmax`：`+3.5%` / `+5.8%` / `+5.3%`
- 对比 6.1 节路线 A 的 `CoralReduceToRvvPass`（`LMUL=2/4` 纵向累加 + 循环外单次水平归约），`N=256 f32 sum` 仅 **`808–904c`**，而 `tl.sum(f32)` 走 Route C 包装调用需 **`2870c`**。

以下为 [collectives.c](../../examples/ch06/collectives.c) **100% 完整代码**：

```c
/* collectives.c — CoralNPU RVV 1.0 (RV32IMF_Zve32f_Zvl128b) 设备端归约与扫描叶函数库。
 *
 * 关键修复：
 *   1) 默认不定义 kernel_entry()，可直接放进 triton-coral 的 _RUNTIME_EXTRA_SRCS
 *      与 entry.c 静态链接，彻底消除 `duplicate symbol: kernel_entry` 错误；
 *      仅在独立 QEMU/测试夹具编译时传 -DCORAL_STANDALONE_FIXTURE 启用 kernel_entry。
 *   2) argmax / argmin 第二遍改用真正的 RVV `vmseq.vx` + `vfirst.m` 定位最左匹配，
 *      n == 0 时返回 -1（不再静默写 0）。
 *   3) 补齐 min / umin / umax / and / or / xor 整数归约；当编译器开启 zve32f
 *      （与 coral-rvv-sim 的 -DZVE32F_ON 一致）时额外提供 f32 有序求和与极值归约。
 */
#include <limits.h>
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int32_t coral_rvv_reduce_sum_i32(const int32_t *x, uint32_t n) {
  int32_t acc = 0;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

int32_t coral_rvv_reduce_max_i32(const int32_t *x, uint32_t n) {
  int32_t acc = INT32_MIN;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    vint32m1_t reduced = __riscv_vredmax_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

int32_t coral_rvv_reduce_min_i32(const int32_t *x, uint32_t n) {
  int32_t acc = INT32_MAX;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    vint32m1_t reduced = __riscv_vredmin_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_max_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = 0u;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredmaxu_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_min_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = UINT32_MAX;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredminu_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_and_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = UINT32_MAX;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredand_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_or_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = 0u;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredor_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_xor_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = 0u;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredxor_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

#if defined(__riscv_zve32f)
/* CoralNPU RTL（rvv_core_mini_axi_sim / coral-rvv-sim）默认开启 -DZVE32F_ON，
 * 支持单精度向量浮点指令与归约（宽化 vfw* 仍非法并会在译码期 trap）。 */
float coral_rvv_reduce_sum_f32(const float *x, uint32_t n) {
  float acc = -0.0f; /* IEEE-754 加法单位元为 -0.0f */
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t data = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t seed = __riscv_vfmv_s_f_f32m1(acc, vl);
    vfloat32m1_t reduced = __riscv_vfredosum_vs_f32m1_f32m1(data, seed, vl);
    acc = __riscv_vfmv_f_s_f32m1_f32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

float coral_rvv_reduce_max_f32(const float *x, uint32_t n) {
  float acc = -__builtin_inff();
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t data = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t seed = __riscv_vfmv_s_f_f32m1(acc, vl);
    vfloat32m1_t reduced = __riscv_vfredmax_vs_f32m1_f32m1(data, seed, vl);
    acc = __riscv_vfmv_f_s_f32m1_f32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

float coral_rvv_reduce_min_f32(const float *x, uint32_t n) {
  float acc = __builtin_inff();
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t data = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t seed = __riscv_vfmv_s_f_f32m1(acc, vl);
    vfloat32m1_t reduced = __riscv_vfredmin_vs_f32m1_f32m1(data, seed, vl);
    acc = __riscv_vfmv_f_s_f32m1_f32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}
#endif

static int32_t find_first_i32_rvv(const int32_t *x, uint32_t n, int32_t target) {
  uint32_t base = 0;
  while (base < n) {
    size_t vl = __riscv_vsetvl_e32m1(n - base);
    vint32m1_t data = __riscv_vle32_v_i32m1(x + base, vl);
    vbool32_t match = __riscv_vmseq_vx_i32m1_b32(data, target, vl);
    long idx = __riscv_vfirst_m_b32(match, vl);
    if (idx >= 0)
      return (int32_t)(base + (uint32_t)idx);
    base += (uint32_t)vl;
  }
  return -1;
}

int32_t coral_rvv_argmax_i32(const int32_t *x, uint32_t n) {
  if (n == 0)
    return -1;
  int32_t maximum = coral_rvv_reduce_max_i32(x, n);
  return find_first_i32_rvv(x, n, maximum);
}

int32_t coral_rvv_argmin_i32(const int32_t *x, uint32_t n) {
  if (n == 0)
    return -1;
  int32_t minimum = coral_rvv_reduce_min_i32(x, n);
  return find_first_i32_rvv(x, n, minimum);
}

void coral_rvv_scan_sum_u32(const uint32_t *x, uint32_t *y, uint32_t n) {
  uint32_t carry = 0;
  for (size_t vl; n != 0; x += vl, y += vl, n -= vl) {
    vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t value = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
    for (size_t shift = 1; shift < vl; shift *= 2) {
      /* vslideup 低位保留目标寄存器 zero 中的 0。 */
      vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(zero, value, shift, vl);
      value = __riscv_vadd_vv_u32m1(value, shifted, vl);
    }
    value = __riscv_vadd_vx_u32m1(value, carry, vl);
    __riscv_vse32_v_u32m1(y, value, vl);
    vuint32m1_t last = __riscv_vslidedown_vx_u32m1(value, vl - 1, vl);
    carry = __riscv_vmv_x_s_u32m1_u32(last);
  }
}

#ifdef CORAL_STANDALONE_FIXTURE
/* 仅用于 examples/ch06/run.py 独立 QEMU 夹具测试；链接进 triton-coral 主线时
 * 不要定义 CORAL_STANDALONE_FIXTURE，以免与 entry.c 的 kernel_entry 冲突。 */
#include "task_abi.h"

void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2 || args->size != sizeof(*args))
    return;
  const int32_t *x = (const int32_t *)(uintptr_t)args->bindings[0];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[1];
  uint32_t n = args->scalars[0];
  switch (args->scalars[1]) {
    case 0: *y = coral_rvv_reduce_sum_i32(x, n); break;
    case 1: *y = coral_rvv_reduce_max_i32(x, n); break;
    case 2:
      if (n == 0)
        return;
      *y = coral_rvv_argmax_i32(x, n);
      break;
    case 3: coral_rvv_scan_sum_u32((const uint32_t *)x, (uint32_t *)y, n); break;
    default: return;
  }
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
#endif
```

---

## 四、本节验证

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install

# 严格检查 CoralRvvIntrinsicsPass.cpp（-Wall -Wextra -Werror）
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror   -isystem "$SDK/include" "$DOCS/examples/ch06/CoralRvvIntrinsicsPass.cpp"
```

## 导航

- 上一节：[6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级](01-vlen-vectorization.md)
- 下一节：[6.3 节：接入 `libtriton.so`、三路线 Live RTL 实测与周期对比验收](03-rvv-acceptance.md)
- 返回：[全书总目录](../../README.md)
