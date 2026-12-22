# 8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm

## 1. 这节课做什么

在 [6.4 节官方 Vector Add（标量/RVV）](../ch06-vector-rvv/04-official-vector-add-rvv.md) 的浮点有掩码访存基础上，引入归约、数学函数和随机数。先用 RV32 设备叶函数核对语义，之后在 Linalg/Vector 保留归约结构，按目标能力做 fusion、分块和 RVV 降级。

| 官方源码 | 首版工作 |
| --- | --- |
| `02-fused-softmax.py` | 有效行 max、减最大值、exp、sum 和归一化。保留输入输出各自的行 stride。 |
| `04-low-memory-dropout.py` | 先接显式 mask 的 select，再接 Philox 的乘积高位和随机数转换。 |
| `05-layer-norm.py` | 先做前向，分别对照 Mean、Rstd 和 Y，再推进锁式反向。 |

## 先接通官方显式 mask Dropout

官方 `04-low-memory-dropout.py` 的 `_dropout` 从布尔缓冲读取 mask。Triton 将这次读取表示成 `tt.bitcast` 将 `!tt.ptr<i1>` 转为 `!tt.ptr<i8>`，读一个字节，再比较是否为零。Coral 按字节保存布尔缓冲，两个 TTIR 指针在 RV32 LLVM 方言中对应同一个全局 `!llvm.ptr`。

### 在 `BlockLowering.cpp` 保留逐 lane 指针转换

将 `tt::BitcastOp` 加入 `isSupported1DTensorOp` 的 Triton 白名单。在 `scalarizeFunc()` 中，将下方分支放在 `tt.addptr` 和 `tt.load` 的分支之间。

```cpp
    if (auto castOp = dyn_cast<tt::BitcastOp>(op)) {
      Value input = mapValue(castOp.getSrc());
      Type element = cast<RankedTensorType>(castOp.getType()).getElementType();
      auto scalar = tt::BitcastOp::create(builder, opLoc, element, input);
      laneMap[castOp.getResult()] = scalar.getResult();
      continue;
    }
```

### 在 `TritonCoralToLLVM.cpp` 增加标量转换

将下方 pattern 放在 `AddPtrLowering` 后，将 `BytePointerBitcastLowering` 加到 `patterns.add<FuncLowering, ReturnLowering, AddPtrLowering, LoadLowering, StoreLowering>()` 的模板参数列表。pattern 只接受这个布尔字节读取用到的同地址空间指针变化。

```cpp
struct BytePointerBitcastLowering : OpConversionPattern<tt::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto input = dyn_cast<tt::PointerType>(op.getSrc().getType());
    auto output = dyn_cast<tt::PointerType>(op.getType());
    if (!input || !output || !isGlobalScalarPointer(input) ||
        !isGlobalScalarPointer(output) ||
        !input.getPointeeType().isInteger(1) ||
        !output.getPointeeType().isInteger(8))
      return rewriter.notifyMatchFailure(op, "expected global i1-to-i8 byte pointer cast");

    rewriter.replaceOp(op, adaptor.getSrc());
    return success();
  }
};
```

用第 4.2 节的 `allocate_i1()`、`allocate_f32()` 和 FP32 参数打包，在 core0 跑官方 kernel。测试也检查对已经特化的 kernel 传错 mask dtype 时会在任何 launch 前失败。

```bash
cmake --build build/coral-llvm24 --target triton --parallel 4
export CORAL_LLVM_ROOT="$PWD/../coralnpu-compiler/out/llvm-zvt/install"
docs="$(dirname "${CORAL_TUTORIAL:?set CORAL_TUTORIAL to docs/codex/triton-coral/examples}")"
.venv/bin/python "$docs/examples/ch08/core0_gallery.py" --repo "$PWD" \
  --out "$(mktemp -d /tmp/coral-core0-gallery-XXXXXX)/report"
```

预期正例覆盖官方 FP32 向量加法（`--case vector.add.b64 --case vector.add.b128`，原 8.3 节合并至此）、显式 mask Dropout 和关闭 GDC 的 PDL，每个组合测试六种长度并保存 Coral ELF 与回读报告。 [完整测试](../../examples/ch08/core0_gallery.py)（早期隔离 FP32 原型已归档至 [`examples/_legacy/upstream_vector.py`](../../examples/_legacy/upstream_vector.py)，正式后端直接走主线即可。）

## 2. 把叶函数接到转换组件

将完整的 [PortableWorkloadLeaves.c](../../examples/ch08/PortableWorkloadLeaves.c) 放到 `third_party/coral/backend/runtime/`，并在 [6.1 节](../ch06-vector-rvv/01-vlen-vectorization.md) 预留的 `compiler.py` `_RUNTIME_EXTRA_SRCS` 中加入 `"PortableWorkloadLeaves.c"`（自动随 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 的 `make_elf()` 静态链接并纳入缓存哈希）。在现有转换组件分析实际 TTIR 的布局、有效区和 alias，给匹配路径声明设备函数并生成 LLVM 调用。第 5 章的 MemRef 内部描述符提供行偏移和 stride，传给叶函数的 `cols` 是逻辑有效列数。

`coral_softmax_row_f32` 使用减去最大值后的非正指数近似，首版接受有限输入。Y 可暂存分子，要求输出与输入相离或精确原地。任意带洞的 mask 要保留逐 lane 谓词。有限输入、非有限输入和指数下溢分别验收。

`coral_seeded_dropout_f32` 的最后一步如下。64 位 seed 的高低两字分别进入 Philox key。改变 block 或 RVV 的 `vl` 时，仍以全局逻辑 offset 取相同随机值。

```c
uint32_t bits = coral_philox_u32(seed, offset + i);
uint32_t folded = (bits & 0x80000000u) ? ~bits : bits;
float random = (float)folded * 4.6566127342e-10f;
y[i] = random > p ? x[i] / (1.0f - p) : 0.0f;
```

`coral_layer_norm_row_f32` 先求均值再求方差，然后应用 weight 和 bias。官方锁式反向需要 9 个指针，超出 v3 的 8 个槽，首版应诊断。后续通过版本化 ABI 或等价的 workspace 拆分解决，再验证两个反向 kernel、原子 CAS/exchange、barrier 和锁进展。

### 生成真正的 LLVM 调用

把 [PortableWorkloadCalls.h](../../examples/ch08/PortableWorkloadCalls.h) 和 [PortableWorkloadCalls.cpp](../../examples/ch08/PortableWorkloadCalls.cpp) 加入原转换组件。只有在上游分析已经得到连续有效区、正确元素类型及可用的设备指针后，才调用 `emitPortableWorkloadCall`。它用实际参数类型生成或复用 LLVM 函数声明，不按 kernel 名字选择。三条入口的参数按 C 签名排序：

| 叶函数 | 参数 |
| --- | --- |
| Softmax | `x, y, cols` |
| Dropout | `x, y, n, offset, seed, p`，`seed` 保留 i64 |
| LayerNorm | `x, weight, bias, y, stats, cols, eps` |

调用返回 i32。保留它作为错误分支的条件，只有状态为 0 才允许 wrapper 写完成字。编译设备对象时用现有 `rv32imf/ilp32`，加 `-fno-math-errno -ffp-contract=off`。前者让 freestanding 的 LayerNorm 使用 `fsqrt.s`，避免链接到宿主式 `sqrtf`。官方 TTIR 的融合图识别、layout/alias 证明以及设备端的整图测试仍各自实现。

## 3. 编译与测试

从教程仓库根目录执行。 [完整构建与测试代码](../../examples/ch08/check_workload_leaves.py)

```bash
cd "${CORAL_DOCS:-$PWD}"
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"
python3 -B docs/codex/triton-coral/examples/ch08/check_workload_leaves.py \
  --sdk "$sdk" --out /tmp/coral-workload-leaves
```

预期 `PASS 26 portable leaf checks`。本节包含 6 个 Softmax、4 个 Philox/Dropout、4 个 LayerNorm 检查，其余检查由 8.4 使用。RV32 对象无未解析符号，反汇编包含 `mulhu`、`fdiv.s`、`fsqrt.s`。数值在宿主上用同一 C 源码与独立参考核对，真实源 kernel 另跑 [官方测试](02-single-core-acceptance.md#运行新增的官方源码测试)。正式 backend 还要把实际 TTIR 的调用、ELF 与设备读回对应起来。

下一节补齐 FP16 点积与官方矩阵工作负载：[8.4 节：补齐 FP16 点积与官方矩阵工作负载](04-fp16-dot-and-attention.md)。

## 完整的设备叶函数与 LLVM 调用组件

C 文件放到 `backend/runtime/`，两个 C++ 文件放进现有转换组件。用上文的参考 runner 先核对设备叶函数；主线需要在布局、有效长度和数据类型分析完成之后调用这里的 builder，再运行相同工作负载。

### `PortableWorkloadCalls.h`

```cpp
#ifndef CORAL_TUTORIAL_PORTABLE_WORKLOAD_CALLS_H
#define CORAL_TUTORIAL_PORTABLE_WORKLOAD_CALLS_H
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::coral {
enum class WorkloadLeaf { Softmax, Dropout, LayerNorm };
FailureOr<Value> emitPortableWorkloadCall(Operation *source, WorkloadLeaf leaf,
                                          ValueRange args, RewriterBase &rewriter);
} // namespace mlir::triton::coral
#endif
```

### `PortableWorkloadCalls.cpp`

```cpp
// Call these helpers after proving the leaf's shape, alias and numeric contract.
#include "PortableWorkloadCalls.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::triton::coral {
FailureOr<Value> emitPortableWorkloadCall(Operation *source, WorkloadLeaf leaf,
                                          ValueRange args, RewriterBase &rewriter) {
  auto module = source->getParentOfType<ModuleOp>();
  if (!module)
    return failure();
  auto loc = source->getLoc();
  auto ptr = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto i32 = rewriter.getI32Type();
  auto i64 = rewriter.getI64Type();
  auto f32 = rewriter.getF32Type();
  StringRef name;
  SmallVector<Type> types;
  switch (leaf) {
  case WorkloadLeaf::Softmax:
    name = "coral_softmax_row_f32";
    types = {ptr, ptr, i32};
    break;
  case WorkloadLeaf::Dropout:
    name = "coral_seeded_dropout_f32";
    types = {ptr, ptr, i32, i32, i64, f32};
    break;
  case WorkloadLeaf::LayerNorm:
    name = "coral_layer_norm_row_f32";
    types = {ptr, ptr, ptr, ptr, ptr, i32, f32};
    break;
  }
  if (!llvm::equal(args.getTypes(), types))
    return failure();
  auto abi = LLVM::LLVMFunctionType::get(i32, types);
  Operation *symbol = module.lookupSymbol(name);
  if (symbol) {
    auto function = dyn_cast<LLVM::LLVMFuncOp>(symbol);
    if (!function || function.getFunctionType() != abi)
      return failure();
  } else {
    OpBuilder::InsertionGuard restore(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    LLVM::LLVMFuncOp::create(rewriter, loc, name, abi);
  }
  // Status 0 is success. The enclosing kernel must branch on this value
  // before its wrapper writes done=1.
  return LLVM::CallOp::create(rewriter, loc, TypeRange{i32}, name, args).getResult();
}
} // namespace mlir::triton::coral
```

### `PortableWorkloadLeaves.c`

```c
#include <stdint.h>

static float from_bits(uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}

static uint32_t to_bits(float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Contract: x <= 0 after subtracting the row maximum. Masked lanes are skipped.
static float exp_nonpositive(float x) {
  if (x <= -104.0f)
    return 0.0f;
  int32_t k = (int32_t)(x * 0x1.715476p+0f);
  float r = (x - k * 0x1.62e400p-1f) - k * 0x1.7f7d1cp-20f;
  float p = 1.0f / 40320.0f;
  p = 1.0f / 5040.0f + r * p;
  p = 1.0f / 720.0f + r * p;
  p = 1.0f / 120.0f + r * p;
  p = 1.0f / 24.0f + r * p;
  p = 1.0f / 6.0f + r * p;
  p = 0.5f + r * p;
  p = 1.0f + r * p;
  p = 1.0f + r * p;
  if (k >= -126)
    return p * from_bits((uint32_t)(k + 127) << 23);
  // Keep the first product normal. The final multiply rounds the subnormal once.
  return (p * from_bits((uint32_t)(k + 253) << 23)) * 0x1p-126f;
}

int coral_softmax_row_f32(const float *x, float *y, uint32_t cols) {
  if (cols == 0)
    return 0;
  float maximum = x[0];
  for (uint32_t c = 0; c < cols; ++c) {
    if ((to_bits(x[c]) & 0x7f800000u) == 0x7f800000u)
      return -1;  // This device leaf accepts finite input rows.
    if (x[c] > maximum)
      maximum = x[c];
  }
  float sum = 0.0f;
  for (uint32_t c = 0; c < cols; ++c) {
    float value = exp_nonpositive(x[c] - maximum);
    y[c] = value;
    sum += value;
  }
  for (uint32_t c = 0; c < cols; ++c)
    y[c] /= sum;
  return 0;
}

uint32_t coral_philox_u32(uint64_t seed, uint32_t offset) {
  uint32_t key0 = (uint32_t)seed, key1 = (uint32_t)(seed >> 32);
  uint32_t c0 = offset, c1 = 0, c2 = 0, c3 = 0;
  for (unsigned round = 0; round < 10; ++round) {
    // Preserve both halves. RV32M implements the high halves with mulhu.
    uint64_t a = (uint64_t)0xd2511f53u * c0;
    uint64_t b = (uint64_t)0xcd9e8d57u * c2;
    c0 = (uint32_t)(b >> 32) ^ c1 ^ key0;
    c2 = (uint32_t)(a >> 32) ^ c3 ^ key1;
    c1 = (uint32_t)b;
    c3 = (uint32_t)a;
    key0 += 0x9e3779b9u;
    key1 += 0xbb67ae85u;
  }
  return c0;
}

int coral_seeded_dropout_f32(const float *x, float *y, uint32_t n,
                             uint32_t offset, uint64_t seed, float p) {
  if (!(p >= 0.0f && p < 1.0f))
    return -1;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t bits = coral_philox_u32(seed, offset + i);
    uint32_t folded = (bits & 0x80000000u) ? ~bits : bits;
    float random = (float)folded * 4.6566127342e-10f;
    y[i] = random > p ? x[i] / (1.0f - p) : 0.0f;
  }
  return 0;
}

// One row of the forward kernel. The launcher owns the input/layout bounds.
int coral_layer_norm_row_f32(const float *x, const float *weight, const float *bias,
                              float *y, float *stats, uint32_t cols, float eps) {
  if (cols == 0 || !(eps > 0.0f) || (to_bits(eps) & 0x7f800000u) == 0x7f800000u)
    return -1;
  float sum = 0.0f;
  for (uint32_t c = 0; c < cols; ++c)
    sum += x[c];
  float mean = sum / (float)cols;
  float squares = 0.0f;
  for (uint32_t c = 0; c < cols; ++c) {
    float delta = x[c] - mean;
    squares += delta * delta;
  }
  float rstd = 1.0f / __builtin_sqrtf(squares / (float)cols + eps);
  for (uint32_t c = 0; c < cols; ++c)
    y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
  stats[0] = mean;
  stats[1] = rstd;
  return 0;
}

float coral_half_to_float(uint16_t bits) {
  uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
  unsigned exp = (bits >> 10) & 31u;
  uint32_t mantissa = bits & 0x3ffu;
  if (exp == 31)
    return from_bits(sign | 0x7f800000u | (mantissa << 13));
  if (exp != 0)
    return from_bits(sign | ((exp + 112u) << 23) | (mantissa << 13));
  if (mantissa == 0)
    return from_bits(sign);
  // Normalize the binary16 subnormal before constructing binary32 fields.
  int32_t exponent = 113;
  while ((mantissa & 0x400u) == 0) {
    mantissa <<= 1;
    --exponent;
  }
  return from_bits(sign | ((uint32_t)exponent << 23) | ((mantissa & 0x3ffu) << 13));
}

void coral_dot_f16_f32(const uint16_t *a, const uint16_t *b, float *c,
                       uint32_t m, uint32_t n, uint32_t k,
                       uint32_t sa, uint32_t sb, uint32_t sc) {
  // C contains the incoming accumulator. Call again with the next K slice.
  for (uint32_t row = 0; row < m; ++row) {
    for (uint32_t col = 0; col < n; ++col) {
      float acc = c[row * sc + col];
      for (uint32_t step = 0; step < k; ++step)
        acc += coral_half_to_float(a[row * sa + step]) *
               coral_half_to_float(b[step * sb + col]);
      c[row * sc + col] = acc;
    }
  }
}
```

---

## 导航

- 上一节：[8.2 节：单核累计验收、ABI v4 变长参数与 FlagGems 算子适配](02-single-core-acceptance.md)
- 下一节：[8.4 节：补齐 FP16 点积与官方矩阵工作负载](04-fp16-dot-and-attention.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
