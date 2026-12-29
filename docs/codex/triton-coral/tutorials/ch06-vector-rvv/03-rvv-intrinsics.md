# 6.3 节：路线 B — 13 个 `llvm.intr.riscv.*` 可伸缩原语 `[已验证]`

> **本节主题**：为什么说 **Route B 是 RVV 编译器真正的“杀手锏”**？因为标准 MLIR `vector` 方言是跨平台设计的，根本没有 `vslideup`、`vfirst.m`、`vnclip`、`viota` 这些 RVV 特色语义。本节教你用 `LLVM::CallIntrinsicOp` 直接发可伸缩 `<vscale x 2*LMUL x T>` LLVM Intrinsics，既**精准命中硬件指令**，又白嫖 **LLVM 的寄存器分配、调度与立即数折叠**。完整代码见文末 [CoralRvvIntrinsicsPass.cpp](../../examples/ch06/CoralRvvIntrinsicsPass.cpp)。

---

## 一、Route B 的工作原理：可伸缩向量 + 统一 `strip-mining` 循环

在 RVV 1.0 里，`e32, m2` 在 `VLEN=128` 上是 8 个元素，在 `VLEN=256` 上是 16 个元素。LLVM 用**可伸缩向量类型** `<vscale x 4 x i32>` 表示 `e32, m2`（其中 `vscale = VLEN / 64`，在 CoralNPU `VLEN=128` 时 `vscale = 2`）：
- `e32, m1` → `<vscale x 2 x i32>`（`vtype` 编码 `lmul=0`）
- `e32, m2` → `<vscale x 4 x i32>`（`vtype` 编码 `lmul=1`）
- `e32, m4` → `<vscale x 8 x i32>`（`vtype` 编码 `lmul=2`）

**为什么 Route B 不需要 `maskedload` 尾块？**
看 Pass 里的 `emitStripMineLoop()` 骨架：每次循环开头调用 `vl = llvm.riscv.vsetvli(rem, sew, lmul)`，硬件自动把 `vl` 截断为 `min(rem, VLMAX)`！当 `n=11`、`m2`（`VLMAX=8`）时：
- 第 1 轮：`rem=11` → 硬件返回 `vl=8`，算完 `[0..7]`；
- 第 2 轮：`rem=3` → 硬件返回 `vl=3`，算完 `[8..10]`，**绝不越界访问第 11 个元素**；
- `rem=0` → 退出循环。

这比 Route A 的定长 `create_mask + maskedload + ConstantMaskToArith` 更短、分支更少，而且天生兼容不同 `VLEN`。

---

## 二、4 组核心原语拆解（看懂指令是怎么配合的）

### 1. 前缀扫描：`cumsum`（Hillis-Steele `vslideup.vi`）
串行前缀和 `out[i] = out[i-1] + in[i]` 存在数据依赖。`buildCumsumI32()` 用经典的 **Hillis-Steele 并行扫描**，在 `VLMAX=8` 内只需 `log2(8) = 3` 步：
- 初始 `v = [1, 2, 3, 4, 5, 6, 7, 8]`
- `off = 1`：`vslideup.vi` 填 `0` 得 `[0, 1, 2, 3, 4, 5, 6, 7]`，相加得 `[1, 3, 5, 7, 9, 11, 13, 15]`
- `off = 2`：右移 2 位相加得 `[1, 3, 6, 10, 14, 18, 22, 26]`
- `off = 4`：右移 4 位相加得 **`[1, 3, 6, 10, 15, 21, 28, 36]`**
- 跨 strip 时加上上一轮的标量尾值 `carry`（`vadd.vx`），最后 `lw a4, -4(a4)` 取出本轮末尾写回 `carry`。

`llc` 实际生成的 RVV 汇编（留意 LLVM 自动把寄存器偏移折叠成了更紧凑的 **`vslideup.vi`**）：

```asm
	vsetvli	a5, a5, e32, m2, ta, ma
	vle32.v	v10, (a7)
	vslideup.vi	v12, v10, 1
	vadd.vv	v10, v10, v12
	vslideup.vi	v12, v10, 2
	vadd.vv	v10, v10, v12
	vslideup.vi	v8, v10, 4
	vadd.vv	v8, v10, v8
	vadd.vx	v8, v8, a4
	vse32.v	v8, (a6)
```

### 2. 查找与破平：`find_eq`（`vmseq.vx + vfirst.m`）与 `select_eq`（`vmerge.vvm`）
- `find_eq` 用 `vmseq.vx` 生成 1-bit 掩码，再调 **`vfirst.m`** 硬件指令一步找出**最小下标**的命中位置（全部为 0 则返回 `-1`）。一旦命中立即 `return idx + first` 提前退出循环。
- 这正是 Triton `tl.argmax` / `tl.argmin` 遇到多个并列最大值时“返回最小下标”的标准语义——所以 `BlockLowering` 可以放心地把 Triton 的两步 `argmax` 重定向到这里！
- `select_eq` 同理用 `vmseq.vx` + **`vmerge.vvm`** 完成无分支向量条件选择（`tl.where`）。

### 3. 排列 / 滑动 / 稀疏压缩：`vrgather`、`vslidedown`、`vcompress`、`vid`、`viota`
- `vrgather.vv`：任意向量内下标查表/置换（如 `flip`、`transpose`、小型 LUT）；
- `vslidedown.vx`：滑动窗口左移（stencil / 邻域差分）；
- `vmsgt.vi` + `vcompress.vm`：把满足条件的元素紧凑压到向量开头（LLVM 自动把 `x > 0` 优化成 **`vmsgt.vi`**）；
- `vid.v` + `viota.m`：硬件直接生成 `[0, 1, 2, ...]` 索引序列与掩码前缀计数（稀疏算子 / scatter 目标偏移计算）。

### 4. 量化 / 近似倒数 / 索引访存：`vwadd/vwmul/vwmacc`、`vsadd`、`vnclip/vnclipu`、`vfrec7/vfrsqrt7`、`vluxei32/vsuxei32`
- **整型扩宽是合法的！** CoralNPU 只 trap *浮点*扩宽（`f32 → f64`），`i16 (e16, m1) → i32 (e32, m2)` 的 `vwadd`/`vwmul`/`vwmacc` 在 `Zve32f` 上完全合法且实测精确。
- **饱和运算**：`vsadd.vv` 溢出时钳位到 `INT32_MAX` / `INT32_MIN`（实测 `-0x7fffffff + (-10) = -2147483648`）；`vnclip.wx` / `vnclipu.wx` 带舍入模式 `vxrm = 0`（`RNU` 就近向上舍入），是第 9 章 INT16/INT8 量化反量化的核心。
- **`vfrec7.v` / `vfrsqrt7.v`**：7-bit 硬件近似倒数与平方根倒数（`softmax`/`layernorm`/`rms_norm` 可先发 `vfrsqrt7.v`，再接 1~2 步牛顿迭代逼近完整 FP32 精度）。
- **`vluxei32.v` / `vsuxei32.v`**：硬件按字节偏移向量做 gather / scatter 访存。

> **小技巧：以后想给 Route B 再加新指令，怎么查 LLVM 24 精确签名？**
> 不要翻几千行 `.td` 猜！直接用 `<riscv_vector.h>` 写 3 行 C，跑：
> `clang -target riscv32-unknown-elf -march=rv32imf_zicsr_zve32f_zvl128b -O2 -S -emit-llvm test.c -o - | grep llvm.riscv.`
> 5 秒就能拿到 100% 精确的参数个数、顺序与 `immarg` 编码。

---

## 三、13 个原语与 LLVM 24 Intrinsic 映射总表

| # | 导出的函数 | 生成的标准 RVV 1.0 操作码 | LLVM 24 Intrinsic |
| :---: | :--- | :--- | :--- |
| 1 | `coral_intr_cumsum_i32` | `vsetvli`, `vle32.v`, **`vslideup.vi`**, `vadd.vv`, `vadd.vx`, `vse32.v` | `llvm.riscv.vslideup` |
| 2 | `coral_intr_find_eq_i32` | **`vmseq.vx`**, **`vfirst.m`** | `llvm.riscv.vmseq` + `vfirst` |
| 3 | `coral_intr_select_eq_i32` | `vmseq.vx`, **`vmerge.vvm`** | `llvm.riscv.vmerge` |
| 4 | `coral_intr_nclip_i32_to_i16` | **`vnclip.wx`** (`RNU=0`), `vse16.v` | `llvm.riscv.vnclip` |
| 5 | `coral_intr_gather_i32` | **`vrgather.vv`** | `llvm.riscv.vrgather.vv` |
| 6 | `coral_intr_slidedown_i32` | **`vslidedown.vx`** | `llvm.riscv.vslidedown` |
| 7 | `coral_intr_compress_pos_i32` | **`vmsgt.vi`**, **`vcompress.vm`** | `llvm.riscv.vmsgt` + `vcompress` |
| 8 | `coral_intr_vid_iota_pos_i32` | **`vid.v`**, `vmsgt.vi`, **`viota.m`**, `vadd.vv` | `llvm.riscv.vid` + `viota` |
| 9 | `coral_intr_widen_int_i16_to_i32` | **`vwadd.vv`**, **`vwmul.vv`**, **`vwmacc.vv`** (`i16→i32`) | `llvm.riscv.vwadd/vwmul/vwmacc` |
| 10 | `coral_intr_sadd_i32` | **`vsadd.vv`** | `llvm.riscv.vsadd` |
| 11 | `coral_intr_nclipu_u32_to_u16` | **`vnclipu.wx`** (`RNU=0`), `vse16.v` | `llvm.riscv.vnclipu` |
| 12 | `coral_intr_frec7_rsqrt7_f32` | **`vfrec7.v`**, **`vfrsqrt7.v`** | `llvm.riscv.vfrec7/vfrsqrt7` |
| 13 | `coral_intr_indexed_copy_i32` | **`vluxei32.v`**, **`vsuxei32.v`** | `llvm.riscv.vluxei/vsuxei` |

---

## 四、完整源码：`CoralRvvIntrinsicsPass.cpp`

```cpp
// CoralRvvIntrinsicsPass.cpp — Ch06 路线 B（MLIR -> llvm.intr.riscv.* 可伸缩内建指令）：
// 直接把标准 MLIR `vector` 方言不好表达、或 LLVM 自动向量化器选不出来的 RVV 特色算子
// 降级为可扩展 RVV 1.0 LLVM Intrinsics（仍由 LLVM 完成寄存器分配、spill 与指令调度）。
//
// 完整支持 13 个 Zve32f 原语（全部经 coral-rvv-sim Live RTL 验证，可配 LMUL=1/2/4）：
//   1.  `coral_intr_cumsum_i32(in, out, n)`            -> vsetvli + vslideup.vi + vadd.vv/vx
//   2.  `coral_intr_find_eq_i32(in, target, n) -> i32` -> vmseq.vx + vfirst.m (argmax/argmin 破平)
//   3.  `coral_intr_select_eq_i32(a, b, target, out, n)-> vmseq.vx + vmerge.vvm
//   4.  `coral_intr_nclip_i32_to_i16(in, shift, out, n)-> vnclip.wx (RNU) + vse16.v
//   5.  `coral_intr_gather_i32(in, idx, out, n)`       -> vrgather.vv
//   6.  `coral_intr_slidedown_i32(in, off, out, n)`    -> vslidedown.vx
//   7.  `coral_intr_compress_pos_i32(in, out, n)`      -> vmsgt.vx + vcompress.vm
//   8.  `coral_intr_vid_iota_pos_i32(in, out, n)`      -> vid.v + vmsgt.vx + viota.m + vadd.vv
//   9.  `coral_intr_widen_int_i16_to_i32(a, b, out, n)`-> vwadd.vv + vwmul.vv + vwmacc.vv (i16->i32)
//   10. `coral_intr_sadd_i32(a, b, out, n)`            -> vsadd.vv
//   11. `coral_intr_nclipu_u32_to_u16(in, sh, out, n)` -> vnclipu.wx (RNU) + vse16.v
//   12. `coral_intr_frec7_rsqrt7_f32(in, r0, r1, n)`   -> vfrec7.v + vfrsqrt7.v
//   13. `coral_intr_indexed_copy_i32(in, idx, out, n)` -> vluxei32.v + vsuxei32.v
//
// （注：`vlseg2e32/vsseg2e32` 与 BF16 `vfncvtbf16/vfwcvtbf16/vfwmaccbf16` 见同章 rvv_bf16_seg.c。）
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

// RVV vsetvli vlmul 编码：m1=0, m2=1, m4=2；vsew 编码：e16=1, e32=2。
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

static Value emitVsetvli(OpBuilder &b, Location loc, Value avl, int32_t sewCode,
                         int64_t lmul) {
  return emitIntrinsic(b, loc, b.getI32Type(), "llvm.riscv.vsetvli",
                       {avl, cI32(b, loc, sewCode),
                        cI32(b, loc, lmulToVtypeCode(lmul))});
}

static Value emitVsetvliE32(OpBuilder &b, Location loc, Value avl, int64_t lmul) {
  return emitVsetvli(b, loc, avl, /*e32=*/2, lmul);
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

// 通用 strip-mining 循环骨架：header(idx < n) -> body(idx, vl) -> exit。
template <typename BodyFn>
static void emitStripMineLoop(LLVM::LLVMFuncOp fn, Value nArg, int32_t sewCode,
                              int64_t lmul, BodyFn &&bodyFn) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Block *entry = fn.getBody().empty() ? fn.addEntryBlock(b) : &fn.getBody().front();
  Block *header = b.createBlock(&fn.getBody());
  Block *body = b.createBlock(&fn.getBody());
  Block *exit = b.createBlock(&fn.getBody());

  b.setInsertionPointToEnd(entry);
  LLVM::BrOp::create(b, loc, ValueRange{cI32(b, loc, 0)}, header);

  Value idx = header->addArgument(i32, loc);
  b.setInsertionPointToEnd(header);
  Value cond = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ult, idx, nArg);
  LLVM::CondBrOp::create(b, loc, cond, body, ValueRange{}, exit, ValueRange{});

  b.setInsertionPointToEnd(body);
  Value rem = LLVM::SubOp::create(b, loc, nArg, idx);
  Value vl = emitVsetvli(b, loc, rem, sewCode, lmul);
  bodyFn(b, loc, idx, vl);
  Value nextIdx = LLVM::AddOp::create(b, loc, idx, vl);
  LLVM::BrOp::create(b, loc, ValueRange{nextIdx}, header);

  b.setInsertionPointToEnd(exit);
  LLVM::ReturnOp::create(b, loc, ValueRange{});
}

// 1) coral_intr_cumsum_i32(ptr in, ptr out, i32 n)
static void buildCumsumI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vi32 = LLVM::getVectorType(i32, static_cast<unsigned>(2 * lmul), true);

  Block *entry = fn.addEntryBlock(b);
  Block *header = b.createBlock(&fn.getBody());
  Block *body = b.createBlock(&fn.getBody());
  Block *exit = b.createBlock(&fn.getBody());

  b.setInsertionPointToEnd(entry);
  LLVM::BrOp::create(b, loc, ValueRange{cI32(b, loc, 0), cI32(b, loc, 0)}, header);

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
  int64_t vlmax = 4 * lmul;
  for (int64_t off = 1; off < vlmax; off <<= 1) {
    Value shifted = emitIntrinsic(b, loc, vi32, "llvm.riscv.vslideup",
                                  {zeroVec, v, cI32(b, loc, static_cast<int32_t>(off)),
                                   vl, cI32(b, loc, 3)});
    v = emitIntrinsic(b, loc, vi32, "llvm.riscv.vadd", {poison, v, shifted, vl});
  }
  v = emitIntrinsic(b, loc, vi32, "llvm.riscv.vadd", {poison, v, carry, vl});
  emitVse(b, loc, v, outOff, vl);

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
static void buildFindEqI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Location loc = fn.getLoc();
  Type i32 = b.getI32Type();
  Type i1 = b.getI1Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Type vmask = LLVM::getVectorType(i1, nScale, true);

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
  LLVM::ReturnOp::create(b, loc, LLVM::AddOp::create(b, loc, idx, hitFirst));

  b.setInsertionPointToEnd(cont);
  LLVM::BrOp::create(b, loc, ValueRange{LLVM::AddOp::create(b, loc, idx, vl)}, header);

  b.setInsertionPointToEnd(notFound);
  LLVM::ReturnOp::create(b, loc, cI32(b, loc, -1));
}

// 3) coral_intr_select_eq_i32(ptr a, ptr b, i32 target, ptr out, i32 n)
static void buildSelectEqI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type i1 = b.getI1Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Type vmask = LLVM::getVectorType(i1, nScale, true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(4), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value idx, Value vl) {
                      Value aOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{idx});
                      Value bOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(1), ValueRange{idx});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(3), ValueRange{idx});
                      Value va = emitVle(lb, loc, vi32, aOff, vl);
                      Value vb = emitVle(lb, loc, vi32, bOff, vl);
                      Value mask = emitIntrinsic(lb, loc, vmask, "llvm.riscv.vmseq",
                                                 {va, entry->getArgument(2), vl});
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value merged = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vmerge",
                                                   {poison, vb, va, mask, vl});
                      emitVse(lb, loc, merged, outOff, vl);
                    });
}

// 4) coral_intr_nclip_i32_to_i16(ptr in, i32 shift, ptr out, i32 n)
static void buildNclipI32ToI16(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type i16 = b.getI16Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Type vi16 = LLVM::getVectorType(i16, nScale, true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value idx, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{idx});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i16, entry->getArgument(2), ValueRange{idx});
                      Value v = emitVle(lb, loc, vi32, inOff, vl);
                      Value p16 = LLVM::PoisonOp::create(lb, loc, vi16);
                      Value c = emitIntrinsic(lb, loc, vi16, "llvm.riscv.vnclip",
                                              {p16, v, entry->getArgument(1), cI32(lb, loc, 0), vl});
                      emitVse(lb, loc, c, outOff, vl);
                    });
}

// 5) coral_intr_gather_i32(ptr in, ptr idx, ptr out, i32 n) -> vrgather.vv
static void buildGatherI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vi32 = LLVM::getVectorType(i32, static_cast<unsigned>(2 * lmul), true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{i});
                      Value idxOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(1), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(2), ValueRange{i});
                      Value va = emitVle(lb, loc, vi32, inOff, vl);
                      Value vidx = emitVle(lb, loc, vi32, idxOff, vl);
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value g = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vrgather.vv",
                                              {poison, va, vidx, vl});
                      emitVse(lb, loc, g, outOff, vl);
                    });
}

// 6) coral_intr_slidedown_i32(ptr in, i32 offset, ptr out, i32 n) -> vslidedown.vx
static void buildSlidedownI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vi32 = LLVM::getVectorType(i32, static_cast<unsigned>(2 * lmul), true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(2), ValueRange{i});
                      Value va = emitVle(lb, loc, vi32, inOff, vl);
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value s = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vslidedown",
                                              {poison, va, entry->getArgument(1), vl, cI32(lb, loc, 3)});
                      emitVse(lb, loc, s, outOff, vl);
                    });
}

// 7) coral_intr_compress_pos_i32(ptr in, ptr out, i32 n) -> vmsgt.vx + vcompress.vm
static void buildCompressPosI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type i1 = b.getI1Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Type vmask = LLVM::getVectorType(i1, nScale, true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(2), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(1), ValueRange{i});
                      Value va = emitVle(lb, loc, vi32, inOff, vl);
                      Value m = emitIntrinsic(lb, loc, vmask, "llvm.riscv.vmsgt",
                                              {va, cI32(lb, loc, 0), vl});
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value comp = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vcompress",
                                                 {poison, va, m, vl});
                      emitVse(lb, loc, comp, outOff, vl);
                    });
}

// 8) coral_intr_vid_iota_pos_i32(ptr in, ptr out, i32 n) -> vid.v + vmsgt.vx + viota.m + vadd.vv
static void buildVidIotaPosI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type i1 = b.getI1Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Type vmask = LLVM::getVectorType(i1, nScale, true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(2), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(1), ValueRange{i});
                      Value va = emitVle(lb, loc, vi32, inOff, vl);
                      Value m = emitIntrinsic(lb, loc, vmask, "llvm.riscv.vmsgt",
                                              {va, cI32(lb, loc, 0), vl});
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value id = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vid", {poison, vl});
                      Value iota = emitIntrinsic(lb, loc, vi32, "llvm.riscv.viota", {poison, m, vl});
                      Value sum = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vadd", {poison, id, iota, vl});
                      emitVse(lb, loc, sum, outOff, vl);
                    });
}

// 9) coral_intr_widen_int_i16_to_i32(ptr a, ptr b, ptr out, i32 n)
//    out = (a + b) + (a * b) + (a * b) via vwadd.vv + vwmul.vv + vwmacc.vv (i16 -> i32, Zve32f legal)
static void buildWidenIntI16ToI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i16 = b.getI16Type();
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi16 = LLVM::getVectorType(i16, nScale, true);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Block *entry = fn.addEntryBlock(b);
  // e16, m1/m2 -> widening e32, m2/m4
  int64_t e16Lmul = lmul >= 2 ? (lmul / 2) : 1;
  emitStripMineLoop(fn, entry->getArgument(3), /*e16=*/1, e16Lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value aOff = LLVM::GEPOp::create(lb, loc, ptr, i16, entry->getArgument(0), ValueRange{i});
                      Value bOff = LLVM::GEPOp::create(lb, loc, ptr, i16, entry->getArgument(1), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(2), ValueRange{i});
                      Value va = emitVle(lb, loc, vi16, aOff, vl);
                      Value vb = emitVle(lb, loc, vi16, bOff, vl);
                      Value p32 = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value wadd = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vwadd", {p32, va, vb, vl});
                      Value wmul = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vwmul", {p32, va, vb, vl});
                      Value wmacc = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vwmacc",
                                                  {wadd, va, vb, vl, cI32(lb, loc, 3)});
                      Value total = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vadd", {p32, wmacc, wmul, vl});
                      emitVse(lb, loc, total, outOff, vl);
                    });
}

// 10) coral_intr_sadd_i32(ptr a, ptr b, ptr out, i32 n) -> vsadd.vv
static void buildSaddI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vi32 = LLVM::getVectorType(i32, static_cast<unsigned>(2 * lmul), true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value aOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{i});
                      Value bOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(1), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(2), ValueRange{i});
                      Value va = emitVle(lb, loc, vi32, aOff, vl);
                      Value vb = emitVle(lb, loc, vi32, bOff, vl);
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value res = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vsadd", {poison, va, vb, vl});
                      emitVse(lb, loc, res, outOff, vl);
                    });
}

// 11) coral_intr_nclipu_u32_to_u16(ptr in, i32 shift, ptr out, i32 n) -> vnclipu.wx
static void buildNclipuU32ToU16(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type i16 = b.getI16Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  unsigned nScale = static_cast<unsigned>(2 * lmul);
  Type vi32 = LLVM::getVectorType(i32, nScale, true);
  Type vi16 = LLVM::getVectorType(i16, nScale, true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(0), ValueRange{i});
                      Value outOff = LLVM::GEPOp::create(lb, loc, ptr, i16, entry->getArgument(2), ValueRange{i});
                      Value v = emitVle(lb, loc, vi32, inOff, vl);
                      Value p16 = LLVM::PoisonOp::create(lb, loc, vi16);
                      Value c = emitIntrinsic(lb, loc, vi16, "llvm.riscv.vnclipu",
                                              {p16, v, entry->getArgument(1), cI32(lb, loc, 0), vl});
                      emitVse(lb, loc, c, outOff, vl);
                    });
}

// 12) coral_intr_frec7_rsqrt7_f32(ptr in, ptr outRec, ptr outRsqrt, i32 n)
static void buildFrec7Rsqrt7F32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type f32 = b.getF32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vf32 = LLVM::getVectorType(f32, static_cast<unsigned>(2 * lmul), true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value inOff = LLVM::GEPOp::create(lb, loc, ptr, f32, entry->getArgument(0), ValueRange{i});
                      Value r0Off = LLVM::GEPOp::create(lb, loc, ptr, f32, entry->getArgument(1), ValueRange{i});
                      Value r1Off = LLVM::GEPOp::create(lb, loc, ptr, f32, entry->getArgument(2), ValueRange{i});
                      Value vf = emitVle(lb, loc, vf32, inOff, vl);
                      Value poison = LLVM::PoisonOp::create(lb, loc, vf32);
                      Value rc = emitIntrinsic(lb, loc, vf32, "llvm.riscv.vfrec7",
                                               {poison, vf, cI32(lb, loc, 7), vl});
                      Value rs = emitIntrinsic(lb, loc, vf32, "llvm.riscv.vfrsqrt7",
                                               {poison, vf, vl});
                      emitVse(lb, loc, rc, r0Off, vl);
                      emitVse(lb, loc, rs, r1Off, vl);
                    });
}

// 13) coral_intr_indexed_copy_i32(ptr in, ptr byteIdx, ptr out, i32 n) -> vluxei32 + vsuxei32
static void buildIndexedCopyI32(LLVM::LLVMFuncOp fn, int64_t lmul) {
  OpBuilder b(fn.getContext());
  Type i32 = b.getI32Type();
  Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
  Type vi32 = LLVM::getVectorType(i32, static_cast<unsigned>(2 * lmul), true);
  Block *entry = fn.addEntryBlock(b);
  emitStripMineLoop(fn, entry->getArgument(3), /*e32=*/2, lmul,
                    [&](OpBuilder &lb, Location loc, Value i, Value vl) {
                      Value idxOff = LLVM::GEPOp::create(lb, loc, ptr, i32, entry->getArgument(1), ValueRange{i});
                      Value vidx = emitVle(lb, loc, vi32, idxOff, vl);
                      Value poison = LLVM::PoisonOp::create(lb, loc, vi32);
                      Value vals = emitIntrinsic(lb, loc, vi32, "llvm.riscv.vluxei",
                                                 {poison, entry->getArgument(0), vidx, vl});
                      (void)emitIntrinsic(lb, loc, Type(), "llvm.riscv.vsuxei",
                                          {vals, entry->getArgument(2), vidx, vl});
                    });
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
    return "Lower 13 RVV-specific stubs directly to scalable llvm.intr.riscv.* intrinsics";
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

    if (auto fn = resetFuncBody(mod, "coral_intr_cumsum_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildCumsumI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_find_eq_i32",
                                LLVM::LLVMFunctionType::get(i32, {ptr, i32, i32})))
      buildFindEqI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_select_eq_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32, ptr, i32})))
      buildSelectEqI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_nclip_i32_to_i16",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, i32, ptr, i32})))
      buildNclipI32ToI16(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_gather_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, ptr, i32})))
      buildGatherI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_slidedown_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, i32, ptr, i32})))
      buildSlidedownI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_compress_pos_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildCompressPosI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_vid_iota_pos_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, i32})))
      buildVidIotaPosI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_widen_int_i16_to_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, ptr, i32})))
      buildWidenIntI16ToI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_sadd_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, ptr, i32})))
      buildSaddI32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_nclipu_u32_to_u16",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, i32, ptr, i32})))
      buildNclipuU32ToU16(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_frec7_rsqrt7_f32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, ptr, i32})))
      buildFrec7Rsqrt7F32(fn, lmul);
    if (auto fn = resetFuncBody(mod, "coral_intr_indexed_copy_i32",
                                LLVM::LLVMFunctionType::get(voidTy, {ptr, ptr, ptr, i32})))
      buildIndexedCopyI32(fn, lmul);
  }
};

} // namespace

std::unique_ptr<Pass> createCoralRvvIntrinsicsPass(int64_t lmul = 1) {
  return std::make_unique<CoralRvvIntrinsicsPass>(lmul);
}

} // namespace mlir::coral
```

## 导航

- 上一节：[6.2 节：路线 A② — 1D/2D 归约与双累加器循环](02-reduce-loop.md)
- 下一节：[6.4 节：路线 C — `rvv_bf16_seg.c` 与 `collectives.c` 微内核](04-leaf-kernels.md)
- 返回：[全书总目录](../../README.md)
