# 7.3 节：两阶段 Zvt 降级、K-major 打包与汇编微内核 `[已验证]`

> **本节目标**：这是第 7 章的核心实现——完整打通 **`linalg.matmul → coral.tile_mma → func.call @coral_zvt_accumulate_i8 → K-major 打包 → 真实 Zvt 机器码`**。*(本节全部内嵌当前 `compiler-1` 主线通过 `5/5` 门禁的真实源码；早期历史原型 [matmul.c](../../examples/ch07/matmul.c) 仅作归档参考。)*

---

## 一、两阶段设计：为什么不直接从 MLIR 吐 Zvt 汇编？

很多读者会问：“第 6 章的 Route B 能直接发 `llvm.riscv.*` intrinsics，那 Zvt 为什么不直接发 LLVM intrinsic？”

原因非常务实：
1. **官方 `zvt.c` 时序约束极严**：`msetmtype` → `msettn` 必须紧挨着配置，中间不能插入 `vsetvli`，且 `vtmv.v.t` 写回时使用固定的行步长 `+64 B`（`LMUL=4` 占 `v4–v7`）；
2. **需要 K-major 打包**：直接把重排逻辑放在 `coral_zvt_host.c`、把严格对齐的指令序列放在 `coral_zvt.S`，不仅最容易与官方 `coralnpu` 的 `zvt.c` 逐条核对机器码，未来如果要绕开 C 打包直接内联到 IR，也只需替换 `CoralTileToDeviceCallPass` 这一条 rewrite pattern。

### `LowerCoralTile.cpp` 里的根缓冲别名分析
在把 `linalg.matmul` 提升为 `coral.tile_mma` 前，Pass 会穿透 `memref.subview` / `cast` / `reshape` 追查底层根缓冲：
- **允许 `A == B`**（自乘 `X × X` 是只读输入，完全安全）；
- **严格禁止 `C` 与 `A` 或 `B` 别名**（否则边算边写会污染尚未读完的输入）。

---

## 二、逐行读懂 `coral_zvt.S` 的 6 步指令状态机

无论 INT8（`vtmms.tvv`）还是 FP32（`vtfmm.tvv`），真实微内核都严格遵循同一个 6 步状态机：

1. **`msetmtype t0, t1` + `msettn zero, t1`**：设定元素位宽与矩阵 tile 形状（**注意两句之间绝不插 `vsetvli`**）；
2. **`vtzero mt0`**：清零二维硬件累加器 `mt0`；
3. **`vle8.v` / `vle32.v`**：从 DTCM 把已经 K-major 打包好的 `ap` / `bp` 条带连续载入 `v8` / `v16`；
4. **`vtmms.tvv mt0, v8, v16`（INT8）或 `vtfmm.tvv mt0, v8, v16`（FP32）**：硬件执行一次外积累加进 `mt0`；
5. **`vtmv.v.t v4, t2` + `vse32.v`（行步长 `+64 B`）**：把 `mt0` 按行搬回向量寄存器组 `v4–v7` 并写回 DTCM；
6. **`vtdiscard`**：显式丢弃/释放 Tile 状态，避免污染后续 RVV 或标量指令。

---

## 三、完整源码

### 1. `MatrixDescriptor.h`（宿主/设备 32-bit 描述符）

```c
#ifndef CORAL_TUTORIAL_MATRIX_DESCRIPTOR_H
#define CORAL_TUTORIAL_MATRIX_DESCRIPTOR_H
#include <stdint.h>

// Unpacked rank-2 descriptor for the standard index32 Func-to-LLVM C wrapper.
typedef struct {
  void *allocated;
  void *aligned;
  int32_t offset;
  int32_t sizes[2];
  int32_t strides[2];
} MatrixDescriptor;

#if defined(__riscv) && __riscv_xlen == 32
_Static_assert(sizeof(MatrixDescriptor) == 28, "RV32 ranked memref ABI");
#endif
#endif
```

### 2. `LowerCoralTile.h`

```cpp
#ifndef LOWER_CORAL_TILE_H
#define LOWER_CORAL_TILE_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::coral {

// 阶段 1（One-Shot Bufferize 之后）：将合法的 linalg.matmul 提升为 coral.tile_mma。
void populateLinalgToCoralTilePatterns(mlir::RewritePatternSet &patterns);

// 阶段 2（LLVM 降级前）：将已验证的 coral.tile_mma 降级为目标设备微内核调用。
void populateCoralTileToDeviceCallPatterns(mlir::RewritePatternSet &patterns);

std::unique_ptr<mlir::Pass> createLinalgToCoralTilePass();
std::unique_ptr<mlir::Pass> createCoralTileToDeviceCallPass();

} // namespace mlir::coral

#endif // LOWER_CORAL_TILE_H
```

### 3. `LowerCoralTile.cpp`（两阶段 Lowering + 别名校验）

```cpp
#include "LowerCoralTile.h"
#include "Coral.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace mlir::coral;

namespace {

// 穿透常见只读/视图包装（subview / cast / reinterpret_cast / shape reshape），
// 还原出底层根缓冲（alloc / alloca 或函数 BlockArgument），用于安全的别名判定。
Value unwrapMemRefOrigin(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (auto op = dyn_cast<memref::SubViewOp>(def)) {
      value = op.getSource();
    } else if (auto op = dyn_cast<memref::CastOp>(def)) {
      value = op.getSource();
    } else if (auto op = dyn_cast<memref::ReinterpretCastOp>(def)) {
      value = op.getSource();
    } else if (auto op = dyn_cast<memref::ExpandShapeOp>(def)) {
      value = op.getSrc();
    } else if (auto op = dyn_cast<memref::CollapseShapeOp>(def)) {
      value = op.getSrc();
    } else {
      break;
    }
  }
  return value;
}

// 判定根缓冲是否属于可明确区分的独立来源（局部 alloc/alloca 或独立函数形参）。
bool isKnownOrigin(Value root) {
  if (isa<BlockArgument>(root))
    return true;
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(root.getDefiningOp());
}

// 确认输出累加缓冲 C 的根来源不与 A 或 B 别名（允许 A==B 做自乘 A*A，但禁止 C 覆写输入）。
bool hasSafeNonAliasingAcc(Value a, Value b, Value c) {
  Value rootA = unwrapMemRefOrigin(a);
  Value rootB = unwrapMemRefOrigin(b);
  Value rootC = unwrapMemRefOrigin(c);
  if (!isKnownOrigin(rootA) || !isKnownOrigin(rootB) || !isKnownOrigin(rootC))
    return false;
  // 若任一输入与 C 共享底层缓冲（即便经过不同 subview/cast），一律拒绝进入 tile_mma。
  if (rootC == rootA || rootC == rootB)
    return false;
  return true;
}

// 校验二维静态形状 memref 是否为紧凑行主序布局（identity 或紧凑 strided 视图）。
bool matchesContiguousTile(Value v, ArrayRef<int64_t> shape, Type elem) {
  auto ty = dyn_cast<MemRefType>(v.getType());
  if (!ty || ty.getShape() != shape || ty.getMemorySpace() || ty.getElementType() != elem)
    return false;
  if (ty.getLayout().isIdentity())
    return true;
  int64_t offset = 0;
  SmallVector<int64_t, 2> strides;
  if (failed(ty.getStridesAndOffset(strides, offset)) || strides.size() != 2)
    return false;
  return strides[1] == 1 && strides[0] == shape[1];
}

// 阶段 1 Pattern：bufferized linalg.matmul -> coral.tile_mma。
// 优化后支持：
//   1) 独立 alloc/alloca、函数参数以及穿透 subview/cast/reshape 的紧凑行主序 tile；
//   2) 允许 A * A 自乘，但通过根缓冲别名分析严格禁止 C 与 A/B 共享底层缓冲。
struct LinalgMatmulToCoralTile : OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    auto inputs = op.getInputs();
    auto outputs = op.getOutputs();
    if (!op.hasPureBufferSemantics() || inputs.size() != 2 || outputs.size() != 1 ||
        !linalg::MatmulOp::isDefaultIndexingMaps(op.getIndexingMaps()) ||
        op.getCast() != linalg::TypeFn::cast_signed)
      return failure();

    Value a = inputs[0], b = inputs[1], c = outputs[0];
    auto i8 = rewriter.getIntegerType(8);
    auto i32 = rewriter.getI32Type();
    auto f16 = rewriter.getF16Type();
    auto f32 = rewriter.getF32Type();
    bool isZvtI8 = matchesContiguousTile(a, {16, 32}, i8) &&
                   matchesContiguousTile(b, {32, 16}, i8) &&
                   matchesContiguousTile(c, {16, 16}, i32);
    bool isHalfF16 = matchesContiguousTile(a, {16, 16}, f16) &&
                     matchesContiguousTile(b, {16, 16}, f16) &&
                     matchesContiguousTile(c, {16, 16}, f32);
    if (!isZvtI8 && !isHalfF16)
      return failure();

    if (!hasSafeNonAliasingAcc(a, b, c))
      return rewriter.notifyMatchFailure(
          op, "coral.tile_mma requires known non-aliasing accumulator origin");

    // 构造 coral.tile_mma，保留有符号乘法属性供下游校验与代码生成读取。
    rewriter.replaceOpWithNewOp<TileMmaOp>(
        op, a, b, c, rewriter.getBoolAttr(true), rewriter.getBoolAttr(true));
    return success();
  }
};

// 阶段 2 Pattern：coral.tile_mma -> func.call @coral_zvt_accumulate_i8 / @coral_accumulate_f16。
// 后续若需要跳过 C 微内核、直接生成内联 Zvt LLVM intrinsic，只需替换这一条 Pattern。
struct CoralTileToDeviceCall : OpRewritePattern<TileMmaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TileMmaOp op,
                                PatternRewriter &rewriter) const override {
    Value a = op.getLhs(), b = op.getRhs(), c = op.getAcc();
    auto aTy = cast<MemRefType>(a.getType());
    StringRef callee = aTy.getElementType().isSignlessInteger(8)
                           ? "coral_zvt_accumulate_i8"
                           : "coral_accumulate_f16";

    auto module = op->getParentOfType<ModuleOp>();
    Location loc = op.getLoc();
    auto fnType = rewriter.getFunctionType({a.getType(), b.getType(), c.getType()}, {});

    // 在模块顶层查找或插入私有外部函数声明，并加 llvm.emit_c_interface 生成 C 描述符包装。
    if (Operation *existing = module.lookupSymbol(callee)) {
      auto decl = dyn_cast<func::FuncOp>(existing);
      if (!decl || !decl.isExternal() || decl.getFunctionType() != fnType ||
          !decl->hasAttr("llvm.emit_c_interface"))
        return rewriter.notifyMatchFailure(op, "conflicting device matmul declaration");
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      auto decl = func::FuncOp::create(rewriter, loc, callee, fnType);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", rewriter.getUnitAttr());
    }

    rewriter.replaceOpWithNewOp<func::CallOp>(op, callee, TypeRange{}, ValueRange{a, b, c});
    return success();
  }
};

} // namespace

void mlir::coral::populateLinalgToCoralTilePatterns(RewritePatternSet &patterns) {
  patterns.add<LinalgMatmulToCoralTile>(patterns.getContext());
}

void mlir::coral::populateCoralTileToDeviceCallPatterns(RewritePatternSet &patterns) {
  patterns.add<CoralTileToDeviceCall>(patterns.getContext());
}

namespace {
struct LinalgToCoralTilePass
    : PassWrapper<LinalgToCoralTilePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToCoralTilePass)
  StringRef getArgument() const final { return "coral-linalg-to-tile"; }
  StringRef getDescription() const final {
    return "Lift validated bufferized linalg.matmul ops to coral.tile_mma";
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateLinalgToCoralTilePatterns(patterns);
    (void)applyPatternsGreedily(getOperation(), std::move(patterns));
  }
};

struct CoralTileToDeviceCallPass
    : PassWrapper<CoralTileToDeviceCallPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralTileToDeviceCallPass)
  StringRef getArgument() const final { return "coral-tile-to-device-call"; }
  StringRef getDescription() const final {
    return "Lower coral.tile_mma ops to Zvt/FP16 device microkernel calls";
  }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateCoralTileToDeviceCallPatterns(patterns);
    (void)applyPatternsGreedily(getOperation(), std::move(patterns));
  }
};
} // namespace

std::unique_ptr<Pass> mlir::coral::createLinalgToCoralTilePass() {
  return std::make_unique<LinalgToCoralTilePass>();
}

std::unique_ptr<Pass> mlir::coral::createCoralTileToDeviceCallPass() {
  return std::make_unique<CoralTileToDeviceCallPass>();
}
```

### 4. `coral_zvt_host.c`（K-major 打包与微内核入口）

```c
#include <stdint.h>

/* External real Zvt microkernels implemented in backend/runtime/coral_zvt.S.
 * Link-safe: never exports kernel_entry() so it links cleanly alongside entry.c.in.
 */
extern void coral_zvt_tile_i8_16x16x4(const int8_t *a_kmajor,
                                      const int8_t *b_kmajor,
                                      int32_t *c_16x16);

extern void coral_zvt_tile_f32_16x16x4(const float *a_kmajor,
                                       const float *b_kmajor,
                                       float *c_16x16);

enum { CORAL_ZVT_TM = 16, CORAL_ZVT_TN = 16, CORAL_ZVT_TK = 4 };

/* Pack A[16, 32] (row-major) & B[32, 16] (row-major) into K-major 4x16 strips
 * and accumulate C[16, 16] += A * B using hardware Zvt INT8->INT32 tile_mma.
 */
void coral_zvt_accumulate_i8(const int8_t *a, const int8_t *b, int32_t *c) {
  int8_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  int8_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  int32_t partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 32; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 32 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        int32_t sum = 0;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += (int32_t)ap[k * CORAL_ZVT_TM + m] *
                 (int32_t)bp[k * CORAL_ZVT_TN + n];
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_i8_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* Pack A[16, 16] & B[16, 16] into K-major 4x16 strips and accumulate C += A * B
 * using hardware Zvt FP32 tile_mma (vtfmm.tvv).
 */
void coral_zvt_accumulate_f32(const float *a, const float *b, float *c) {
  float ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  float bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
  float partial[CORAL_ZVT_TM * CORAL_ZVT_TN];

  for (unsigned k0 = 0; k0 < 16; k0 += CORAL_ZVT_TK) {
    for (unsigned k = 0; k < CORAL_ZVT_TK; ++k) {
      for (unsigned m = 0; m < CORAL_ZVT_TM; ++m)
        ap[k * CORAL_ZVT_TM + m] = a[m * 16 + k0 + k];
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n)
        bp[k * CORAL_ZVT_TN + n] = b[(k0 + k) * CORAL_ZVT_TN + n];
    }
#ifdef CORAL_ZVT_HOST_REF
    for (unsigned m = 0; m < CORAL_ZVT_TM; ++m) {
      for (unsigned n = 0; n < CORAL_ZVT_TN; ++n) {
        float sum = 0.0f;
        for (unsigned k = 0; k < CORAL_ZVT_TK; ++k)
          sum += ap[k * CORAL_ZVT_TM + m] * bp[k * CORAL_ZVT_TN + n];
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_f32_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

#ifdef CORAL_ZVT_HOST_REF
#include <stdio.h>
int main(void) {
  int8_t a[16 * 32], b[32 * 16];
  int32_t c[16 * 16] = {0};
  for (int i = 0; i < 16 * 32; ++i) a[i] = (int8_t)((i * 7 + 3) % 13 - 6);
  for (int i = 0; i < 32 * 16; ++i) b[i] = (int8_t)((i * 5 + 1) % 11 - 5);
  coral_zvt_accumulate_i8(a, b, c);
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      int32_t ref = 0;
      for (int k = 0; k < 32; ++k)
        ref += (int32_t)a[m * 32 + k] * (int32_t)b[k * 16 + n];
      if (c[m * 16 + n] != ref) {
        fprintf(stderr, "MISMATCH i8 (%d,%d): got=%d ref=%d\n", m, n, c[m * 16 + n], ref);
        return 1;
      }
    }
  }
  float fa[16 * 16], fb[16 * 16], fc[16 * 16] = {0};
  for (int i = 0; i < 16 * 16; ++i) {
    fa[i] = (float)((i * 3 + 1) % 9 - 4) * 0.25f;
    fb[i] = (float)((i * 5 + 2) % 7 - 3) * 0.5f;
  }
  coral_zvt_accumulate_f32(fa, fb, fc);
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      float ref = 0.0f;
      for (int k = 0; k < 16; ++k)
        ref += fa[m * 16 + k] * fb[k * 16 + n];
      if (fc[m * 16 + n] != ref) {
        fprintf(stderr, "MISMATCH f32 (%d,%d): got=%f ref=%f\n", m, n, fc[m * 16 + n], ref);
        return 1;
      }
    }
  }
  printf("PASS HOST REF: Zvt K-major pack i8(16x32x16) & f32(16x16x16) exact diff=0\n");
  return 0;
}
#endif
```

### 5. `coral_zvt.S`（锁定 `llvm-zvt` 汇编微内核）

```asm
/* Coral Zvt bare-metal matrix tile microkernels (locked LLVM 24 Zvtbase ISA).
 *
 * Verified against llvm-zvt:
 *   -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
 *
 * INT8 kernel follows official coralnpu `feat/ncoral-dma-events-zvt:experiments/multicore/device/zvt.c`
 * verbatim:
 *   - NO intervening vsetvli between msetmtype and tile ops (vsetvli resets mtype/altfmt).
 *   - e32 row view:    msetmtype (16417, 18), msettn (zero, 16) for vtzero / vtmv.v.t
 *   - e8->e32 widening: msetmtype (16419, 256), msettn (zero, 16) for vtmms.tvv
 *   - C row stride is 64 bytes (16 x int32 = 64 B, LMUL=4 on v4..v7).
 *
 * Hardware simulator note:
 *   Official coralnpu RTL DOES include full Zvt Verilog (hdl/verilog/rvv/design/Zvt/<module>.sv,
 *   built with --enableVme=True -DZVT_ON -DZVTBF16FMM_ON via VME_CORE_MINI_AXI_VOPTS).
 *   However, coralnpu/utils/coral_sim/build.py:142 builds `coral-rvv-sim` from
 *   `//tests/verilator_sim:rvv_core_mini_axi_sim` (without -DZVT_ON).
 *
 * Link-safety: does NOT export kernel_entry (safe for _RUNTIME_EXTRA_SRCS).
 */

.section .text.coral_zvt_tile_i8_16x16x4, "ax", @progbits
.global coral_zvt_tile_i8_16x16x4
.type coral_zvt_tile_i8_16x16x4, @function
/* void coral_zvt_tile_i8_16x16x4(const int8_t *a_kmajor,
 *                                const int8_t *b_kmajor,
 *                                int32_t *c_16x16);
 */
coral_zvt_tile_i8_16x16x4:
  /* 1. Enable Zvt (mstatus.MS = 0x60000000) */
  li        t0, 0x60000000
  csrs      mstatus, t0

  /* 2. Switch to e32 16x16 accumulator view & clear mt0 */
  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  /* 3. Switch to e8->e32 widening mode & stream K=0..3 rows */
  li        t0, 16419
  li        t1, 256
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle8.v    v8, (t3)
  vle8.v    v16, (t4)
  vtmms.tvv mt0, v8, v16
  addi      t3, t3, 16
  addi      t4, t4, 16
  addi      t5, t5, -1
  bnez      t5, 1b

  /* 4. Switch back to e32 row view, extract 16 rows (stride = 64 B) */
  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  /* 5. Release Zvt tile state */
  vtdiscard
  ret
.size coral_zvt_tile_i8_16x16x4, .-coral_zvt_tile_i8_16x16x4

.section .text.coral_zvt_tile_f32_16x16x4, "ax", @progbits
.global coral_zvt_tile_f32_16x16x4
.type coral_zvt_tile_f32_16x16x4, @function
/* void coral_zvt_tile_f32_16x16x4(const float *a_kmajor,
 *                                 const float *b_kmajor,
 *                                 float *c_16x16);
 */
coral_zvt_tile_f32_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle32.v   v8, (t3)
  vle32.v   v16, (t4)
  vtfmm.tvv mt0, v8, v16
  addi      t3, t3, 64
  addi      t4, t4, 64
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_f32_16x16x4, .-coral_zvt_tile_f32_16x16x4
```

---

## 四、历史原型说明
早期的 C 包装原型 [matmul.c](../../examples/ch07/matmul.c)、[matmul-link.mlir](../../examples/ch07/matmul-link.mlir) 与 [run.py](../../examples/ch07/run.py) 保留在 `examples/ch07/` 仅作对照，主线已统一使用上面 5 份文件。

## 导航

- 上一节：[7.2 节：`coral.tile_mma` 目标计算方言与别名安全检查](02-coral-dialect.md)
- 下一节：[7.4 节：Zvt 端到端验收与收尾缺口](04-zvt-acceptance.md)
- 返回：[全书总目录](../../README.md)
