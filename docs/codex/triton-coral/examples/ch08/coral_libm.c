/* Freestanding RV32F math leaves for Coral NPU (zero libc/libm dependencies).
 *
 * 两种构建方式（均使用锁定 LLVM 24 SDK）：
 * 1) 静态归档路线（make_elf + ld.lld --gc-sections，推荐，省 8 KiB ITCM）：
 *      clang --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax  *        -O2 -ffreestanding -fno-stack-protector -ffunction-sections -c coral_libm.c -o coral_libm.o
 *      llvm-ar rcs libcoral_math.a coral_libm.o
 * 2) LLVM Bitcode 路线（make_llir + llvm.link_extern_libs）：
 *      clang --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax  *        -O2 -ffreestanding -fno-stack-protector -emit-llvm -c coral_libm.c -o coral_libm.bc
 */
#include <stdint.h>

static inline uint32_t f32_to_bits(float x) {
  uint32_t b;
  __builtin_memcpy(&b, &x, sizeof(b));
  return b;
}

static inline float bits_to_f32(uint32_t b) {
  float x;
  __builtin_memcpy(&x, &b, sizeof(x));
  return x;
}

static inline float coral_fabsf(float x) {
  return bits_to_f32(f32_to_bits(x) & 0x7fffffffu);
}

static inline float coral_sqrtf(float x) {
  /* RV32F 硬件平方根指令 fsqrt.s */
  return __builtin_sqrtf(x);
}

float __coral_floor_f32(float x) {
  uint32_t bits = f32_to_bits(x);
  int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127;
  if (exp >= 23)
    return x;
  if (exp < 0) {
    if ((bits & 0x7fffffffu) == 0u)
      return x;
    return (bits >> 31) ? -1.0f : 0.0f;
  }
  uint32_t frac_mask = 0x007fffffu >> exp;
  if ((bits & frac_mask) == 0u)
    return x;
  uint32_t truncated = bits & ~frac_mask;
  float res = bits_to_f32(truncated);
  return (bits >> 31) ? (res - 1.0f) : res;
}

float __coral_ceil_f32(float x) {
  return -__coral_floor_f32(-x);
}

float __coral_rsqrt_f32(float x) {
  return 1.0f / coral_sqrtf(x);
}

/* 范围归约 + 5 阶多项式逼近 exp(x) = 2^k * exp(r)，|r| <= ln(2)/2。 */
float __coral_exp_f32(float x) {
  if (x <= -88.0f)
    return 0.0f;
  if (x >= 88.0f)
    return bits_to_f32(0x7f800000u); /* +inf */

  const float inv_ln2 = 1.4426950408889634f;
  const float ln2 = 0.6931471805599453f;
  float kf = __coral_floor_f32(x * inv_ln2 + 0.5f);
  int32_t k = (int32_t)kf;
  float r = x - kf * ln2;

  /* Horner 多项式计算 exp(r) */
  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
            r * (0.04166667f + r * 0.00833333f))));
  uint32_t scale_bits = (uint32_t)(k + 127) << 23;
  return p * bits_to_f32(scale_bits);
}

float __coral_exp2_f32(float x) {
  return __coral_exp_f32(x * 0.6931471805599453f);
}

/* 范围归约 x = 2^e * m (m in [0.7071, 1.4142]) + 有理/多项式逼近 ln(m)。 */
float __coral_log_f32(float x) {
  uint32_t bits = f32_to_bits(x);
  if (x <= 0.0f)
    return (x == 0.0f) ? bits_to_f32(0xff800000u) : bits_to_f32(0x7fc00000u);

  int32_t e = (int32_t)((bits >> 23) & 0xffu) - 127;
  float m = bits_to_f32((bits & 0x007fffffu) | 0x3f800000u);
  if (m > 1.41421356f) {
    m *= 0.5f;
    e += 1;
  }
  float t = (m - 1.0f) / (m + 1.0f);
  float t2 = t * t;
  float ln_m = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)));
  return (float)e * 0.6931471805599453f + ln_m;
}

float __coral_tanh_f32(float x) {
  if (x > 9.0f)
    return 1.0f;
  if (x < -9.0f)
    return -1.0f;
  float e2x = __coral_exp_f32(2.0f * x);
  return (e2x - 1.0f) / (e2x + 1.0f);
}

/* 对应官方 07-extern-functions.py 的 asin(x)（|x| <= 1）。 */
float __coral_asin_f32(float x) {
  float ax = coral_fabsf(x);
  if (ax > 1.0f)
    return bits_to_f32(0x7fc00000u); /* NaN */
  const float half_pi = 1.5707963267948966f;
  /* 使用 Abramowitz-Stegun 4.4.45 有理逼近（最大绝对误差 < 6e-5，可按需换高阶） */
  float s = coral_sqrtf(1.0f - ax);
  float poly = 1.5707288f + ax * (-0.2121144f + ax * (0.0742610f - ax * 0.0187293f));
  float res = half_pi - s * poly;
  return (x < 0.0f) ? -res : res;
}
