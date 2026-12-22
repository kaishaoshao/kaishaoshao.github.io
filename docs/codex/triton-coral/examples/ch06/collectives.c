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
