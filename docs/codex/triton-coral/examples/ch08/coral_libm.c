/* Freestanding RV32F math library for Coral NPU (zero libc/libm dependencies).
 *
 * 统一服务两条路径：
 * 1) 标准 `tl.exp/log/erf/sin/cos/tanh` -> MLIR `ConvertMathToLibmPass` -> `expf/logf/erff/sinf/cosf/tanhf`
 * 2) 扩展 `tl.extra.libdevice.*` -> `tt.extern_elementwise` -> 同名 C99 符号 + `__coral_rsqrt_f32`
 *
 * 两种构建方式（均使用锁定 LLVM 24 SDK；务必加 -fno-builtin 防止编译器把实现本身优化回自身调用）：
 * 1) 静态归档路线（make_elf + ld.lld --gc-sections，推荐，省 8 KiB ITCM）：
 *      clang --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax  *        -O2 -ffreestanding -fno-builtin -fno-stack-protector -ffunction-sections  *        -c coral_libm.c -o coral_libm.o
 *      llvm-ar rcs libcoral_math.a coral_libm.o
 * 2) LLVM Bitcode 路线（make_llir + llvm.link_extern_libs）：
 *      clang --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax  *        -O2 -ffreestanding -fno-builtin -fno-stack-protector -emit-llvm  *        -c coral_libm.c -o coral_libm.bc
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
  /* 直接发 RV32F 硬件平方根指令 fsqrt.s（不依赖 libm sqrtf）。 */
  float out;
  __asm__("fsqrt.s %0, %1" : "=f"(out) : "f"(x));
  return out;
}

float floorf(float x) {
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

float ceilf(float x) {
  return -floorf(-x);
}

/* Export C99 sqrtf so bare-metal callers without -fno-math-errno link cleanly. */
float sqrtf(float x) {
  return coral_sqrtf(x);
}

float __coral_rsqrt_f32(float x) {
  return 1.0f / coral_sqrtf(x);
}

/* 范围归约 + 5 阶多项式逼近 exp(x) = 2^k * exp(r)，|r| <= ln(2)/2。 */
float expf(float x) {
  if (x <= -88.0f)
    return 0.0f;
  if (x >= 88.0f)
    return bits_to_f32(0x7f800000u); /* +inf */

  const float inv_ln2 = 1.4426950408889634f;
  const float ln2 = 0.6931471805599453f;
  float kf = floorf(x * inv_ln2 + 0.5f);
  int32_t k = (int32_t)kf;
  float r = x - kf * ln2;

  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
            r * (0.04166667f + r * 0.00833333f))));
  uint32_t scale_bits = (uint32_t)(k + 127) << 23;
  return p * bits_to_f32(scale_bits);
}

float exp2f(float x) {
  return expf(x * 0.6931471805599453f);
}

/* 范围归约 x = 2^e * m (m in [0.7071, 1.4142]) + 奇数次多项式逼近 ln(m)。 */
float logf(float x) {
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

float log2f(float x) {
  return logf(x) * 1.4426950408889634f;
}

float tanhf(float x) {
  if (x > 9.0f)
    return 1.0f;
  if (x < -9.0f)
    return -1.0f;
  float e2x = expf(2.0f * x);
  return (e2x - 1.0f) / (e2x + 1.0f);
}

/* Abramowitz-Stegun 7.1.26 有理逼近 erf(x)（最大绝对误差 < 1.5e-7，满足 GELU 需求）。 */
float erff(float x) {
  float ax = coral_fabsf(x);
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
               t * (-1.453152027f + t * 1.061405429f))));
  float res = 1.0f - poly * expf(-ax * ax);
  return (x < 0.0f) ? -res : res;
}

/* 归约到 [-pi/2, pi/2] + 7 阶泰勒多项式计算 sinf / cosf（满足 RoPE 需求）。 */
float sinf(float x) {
  const float inv_two_pi = 0.15915494309189535f;
  const float two_pi = 6.283185307179586f;
  const float pi = 3.141592653589793f;
  const float half_pi = 1.5707963267948966f;

  float k = floorf(x * inv_two_pi + 0.5f);
  float r = x - k * two_pi;
  if (r > half_pi)
    r = pi - r;
  else if (r < -half_pi)
    r = -pi - r;

  float r2 = r * r;
  return r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333338f - r2 * 0.0001984127f)));
}

float cosf(float x) {
  return sinf(x + 1.5707963267948966f);
}

/* 对应官方 07-extern-functions.py 的 asin(x)（|x| <= 1）。 */
float asinf(float x) {
  float ax = coral_fabsf(x);
  if (ax > 1.0f)
    return bits_to_f32(0x7fc00000u); /* NaN */
  const float half_pi = 1.5707963267948966f;
  float s = coral_sqrtf(1.0f - ax);
  float poly = 1.5707288f + ax * (-0.2121144f + ax * (0.0742610f - ax * 0.0187293f));
  float res = half_pi - s * poly;
  return (x < 0.0f) ? -res : res;
}

/* Software IEEE-754 binary32 <-> binary16 conversion for 03-matrix-multiplication.py */
uint16_t coral_f32_to_f16(float x) {
  uint32_t u;
  __builtin_memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant = (mant | 0x800000u) >> (1 - exp);
    return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);
    return (uint16_t)(sign | 0x7C00u);
  }
  uint32_t round_bit = mant & 0x1FFFu;
  mant >>= 13;
  if (round_bit > 0x1000u || (round_bit == 0x1000u && (mant & 1u))) {
    if (++mant == 0x400u) { mant = 0; if (++exp >= 31) return (uint16_t)(sign | 0x7C00u); }
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

float coral_f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) { u = sign; }
    else {
      exp = 1;
      while (!(mant & 0x400u)) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
