# 6.4 节：路线 C — `rvv_bf16_seg.c` 与 `collectives.c` 微内核 `[已验证]`

> **本节主题**：既然已经有了 Route A 和 Route B，为什么还要保留 C 语言 `<riscv_vector.h>` 叶子库（Route C）？本节讲清 **哪些指令天然更适合放在 Route C**、**为什么不要把所有归约都甩给 `collectives.c`**，以及必须遵守的链接安全规则。

---

## 一、什么时候该用 Route C，什么时候别用？

### 适合放在 Route C 的两类场景（[rvv_bf16_seg.c](../../examples/ch06/rvv_bf16_seg.c)）
1. **分段访存 `vlseg2e32.v` / `vsseg2e32.v`**：
   - 在 AoS（Array of Structs，例如复数 `(re, im)` 或 2D 坐标 `(x, y)` 交错存放）中，`vlseg2e32.v` 可以**一条指令自动把偶/奇元素拆进两个向量寄存器 `v0` / `v1`**，`vsseg2e32.v` 再交错写回（实测输入 `[1,2,3,4,5,6,7,8]` 交换后精确输出 `[2,1,4,3,6,5,8,7]`）。
   - 之所以放 C 而不是 Route B：LLVM 24 对 `vlseg2` 使用了专用不透明类型 `target("riscv.vector.tuple", <vscale x 8 x i8>, 2)`，在 MLIR 里构造起来既繁琐又易随 LLVM 版本变动，直接用 `<riscv_vector.h>` 清晰稳固。
2. **BF16 转换与混精乘加（`zvfbfmin` + `zvfbfwma`）**：
   - 需要额外的编译扩展标志 `-march=rv32imf_zicsr_zve32f_zvl128b_zvfbfmin_zvfbfwma`（不污染默认 `Zve32f` 编译参数）。
   - 流程是：`FP32` → `vfncvtbf16.f.f.w` 窄化成 `BF16` → `vfwcvtbf16.f.f.v` 扩回 `FP32` 累加器 → **`vfwmaccbf16.vv`**（`BF16 × BF16 + FP32`）。注意这属于合法的 BF16 扩展指令，**不会**触发 `RvvDecode.scala` 的 FP32→FP64 `vfwmacc` 非法 trap！

### 不要滥用 Route C 的实测教训（[collectives.c](../../examples/ch06/collectives.c)）
早期我们把 `BlockLowering::lowerReduceOp()` 直接接到 `collectives.c`（内部是 `LMUL=1`、每 4 个元素做 1 次水平 `vfred*.vs`），结果数值虽然全对，但在小行宽算子上比循环内纵向累加**慢了 1.5%–5.8%**：
- `02-fused-softmax`：`4688 → 4856c`（`+3.6%`）
- `05-layer-norm-fwd`：`4873 → 4947c`（`+1.5%`）
- FlagGems `rms_norm` / `layernorm` / `softmax`：`+3.5%` / `+5.8%` / `+5.3%`

原因很简单：C 叶函数调用无法和周围的 Triton 算子融合，而且每 4 元素做一次水平归约浪费了向量并行度。所以 **Route C 的定位很克制**：只负责 **`vlseg2/vsseg2`、`BF16` 混精扩展、`u32` 位归约（`vred{maxu,minu,and,or,xor}.vs`）** 与兜底兼容。

### 链接安全硬约束（`_RUNTIME_EXTRA_SRCS`）
所有加进 `backend/runtime/` 的 C 文件（`collectives.c`、`rvv_bf16_seg.c`）**绝不能默认导出 `kernel_entry()`**，否则会与 `entry.c.in` 生成的入口符号多重定义冲突。需要独立测试入口时，必须包在 `#ifdef CORAL_STANDALONE_FIXTURE` 里。

---

## 二、完整源码 1：`rvv_bf16_seg.c`

```c
// rvv_bf16_seg.c — Ch06 路线 C 扩展叶函数库：
//   1) 分段跨步访存 `vlseg2e32.v` / `vsseg2e32.v`（AoS 2-tuple 交错读写，LLVM 用 target tuple 类型）；
//   2) BF16 向量转换与乘加 `vfncvtbf16` / `vfwcvtbf16` / `vfwmaccbf16`
//      （需要 `-march=rv32imf_zicsr_zve32f_zvl128b_zvfbfmin_zvfbfwma`）。
//
// 遵守 _RUNTIME_EXTRA_SRCS 链接安全约束：不默认导出 kernel_entry()。
#include <riscv_vector.h>
#include <stdint.h>

// 1) 2 路交错拷贝 / 分离：in[2*i + 0], in[2*i + 1] -> out[2*i + 0], out[2*i + 1]
void coral_rvv_seg2_swap_i32(const int32_t *in, int32_t *out, uint32_t pairs) {
  uint32_t i = 0;
  while (i < pairs) {
    size_t vl = __riscv_vsetvl_e32m1(pairs - i);
    vint32m1x2_t seg = __riscv_vlseg2e32_v_i32m1x2(in + 2 * i, vl);
    vint32m1_t v0 = __riscv_vget_v_i32m1x2_i32m1(seg, 0);
    vint32m1_t v1 = __riscv_vget_v_i32m1x2_i32m1(seg, 1);
    vint32m1x2_t swapped = __riscv_vcreate_v_i32m1x2(v1, v0);
    __riscv_vsseg2e32_v_i32m1x2(out + 2 * i, swapped, vl);
    i += (uint32_t)vl;
  }
}

#if defined(__riscv_zvfbfmin) && defined(__riscv_zvfbfwma)
// 2) FP32 -> BF16 压缩 -> BF16 扩回 FP32 -> vfwmaccbf16(acc + x*y)
void coral_rvv_bf16_cvt_fma(const float *a, const float *b, float *out, uint32_t n) {
  uint32_t i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1(n - i);
    vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
    vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
    vbfloat16mf2_t ba = __riscv_vfncvtbf16_f_f_w_bf16mf2(va, vl);
    vbfloat16mf2_t bb = __riscv_vfncvtbf16_f_f_w_bf16mf2(vb, vl);
    vfloat32m1_t acc = __riscv_vfwcvtbf16_f_f_v_f32m1(ba, vl);
    acc = __riscv_vfwmaccbf16_vv_f32m1(acc, ba, bb, vl);
    __riscv_vse32_v_f32m1(out + i, acc, vl);
    i += (uint32_t)vl;
  }
}
#endif

#ifdef CORAL_STANDALONE_FIXTURE
void kernel_entry(void) {}
#endif
```

---

## 三、完整源码 2：`collectives.c`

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

## 导航

- 上一节：[6.3 节：路线 B — 13 个 `llvm.intr.riscv.*` 可伸缩原语](03-rvv-intrinsics.md)
- 下一节：[6.5 节：实战 — 官方 Triton `01-vector-add.py`（标量 vs RVV）](05-official-vector-add.md)
- 返回：[全书总目录](../../README.md)
