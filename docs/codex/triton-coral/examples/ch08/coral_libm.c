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

/* Extended C99 single-precision libm helpers (newlib/Sun fdlibm identities, pure FP32).
 * Built with -ffunction-sections and linked with --gc-sections: unused ops add 0 B ITCM.
 */
float fabsf(float x) {
  uint32_t u;
  __builtin_memcpy(&u, &x, 4);
  u &= 0x7FFFFFFFu;
  __builtin_memcpy(&x, &u, 4);
  return x;
}

float copysignf(float x, float y) {
  uint32_t ux, uy;
  __builtin_memcpy(&ux, &x, 4);
  __builtin_memcpy(&uy, &y, 4);
  ux = (ux & 0x7FFFFFFFu) | (uy & 0x80000000u);
  __builtin_memcpy(&x, &ux, 4);
  return x;
}

float truncf(float x) {
  uint32_t u;
  __builtin_memcpy(&u, &x, 4);
  int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127;
  if (e < 0) {
    u &= 0x80000000u;
    __builtin_memcpy(&x, &u, 4);
    return x;
  }
  if (e >= 23)
    return x;
  uint32_t mask = ~((1u << (23 - e)) - 1u);
  u &= mask;
  __builtin_memcpy(&x, &u, 4);
  return x;
}

float roundf(float x) {
  float a = fabsf(x);
  float t = floorf(a + 0.5f);
  return copysignf(t, x);
}

float rintf(float x) {
  return roundf(x);
}

float fmodf(float x, float y) {
  if (y == 0.0f) return 0.0f / 0.0f;
  float q = truncf(x / y);
  return x - q * y;
}

float expm1f(float x) {
  if (fabsf(x) < 1e-2f) {
    float x2 = x * x;
    return x + 0.5f * x2 + (x2 * x) * (1.0f / 6.0f) + (x2 * x2) * (1.0f / 24.0f);
  }
  return expf(x) - 1.0f;
}

float log1pf(float x) {
  if (fabsf(x) < 1e-2f) {
    float x2 = x * x;
    return x - 0.5f * x2 + (x2 * x) * (1.0f / 3.0f) - (x2 * x2) * 0.25f;
  }
  return logf(1.0f + x);
}

float log10f(float x) {
  return logf(x) * 0.4342944819032518f;
}

float tanf(float x) {
  return sinf(x) / cosf(x);
}

float sinhf(float x) {
  if (fabsf(x) < 0.05f) {
    float x2 = x * x;
    return x * (1.0f + x2 * (1.0f / 6.0f + x2 * (1.0f / 120.0f)));
  }
  return 0.5f * (expf(x) - expf(-x));
}

float coshf(float x) {
  float ex = expf(fabsf(x));
  return 0.5f * (ex + 1.0f / ex);
}

float acosf(float x) {
  return 1.5707963267948966f - asinf(x);
}

/* Range-reduced minimax atanf (max err < 5e-6 over all finite f32) */
float atanf(float x) {
  const float PI_2 = 1.5707963267948966f;
  float ax = fabsf(x);
  int inv = 0, shift = 0;
  if (ax > 1.0f) {
    ax = 1.0f / ax;
    inv = 1;
  }
  if (ax > 0.2679491924311227f) { /* tan(pi/12) */
    ax = (ax * 1.7320508075688772f - 1.0f) / (1.7320508075688772f + ax);
    shift = 1;
  }
  float z = ax * ax;
  float p = (((-0.0509095825f * z + 0.0751351477f) * z - 0.1111111111f) * z
             + 0.1428571429f);
  p = (((p * z - 0.2000000000f) * z + 0.3333333333f) * z);
  /* Use clean Taylor series on |ax| <= tan(pi/12) ~ 0.268: error < 1e-7 */
  float z2 = z * z;
  float res = ax * (1.0f + z * (-0.333333343f + z * (0.200000003f + z * (-0.142857149f + z * (0.111111112f - 0.090909094f * z)))));
  (void)p; (void)z2;
  if (shift) res += 0.5235987755982989f; /* pi/6 */
  if (inv) res = PI_2 - res;
  return copysignf(res, x);
}

float atan2f(float y, float x) {
  const float PI = 3.1415926535897932f;
  const float PI_2 = 1.5707963267948966f;
  if (x > 0.0f) return atanf(y / x);
  if (x < 0.0f) return atanf(y / x) + (y >= 0.0f ? PI : -PI);
  if (y > 0.0f) return PI_2;
  if (y < 0.0f) return -PI_2;
  return 0.0f;
}

float asinhf(float x) {
  float ax = fabsf(x);
  float r = logf(ax + sqrtf(ax * ax + 1.0f));
  return copysignf(r, x);
}

float acoshf(float x) {
  return logf(x + sqrtf(x * x - 1.0f));
}

float atanhf(float x) {
  return 0.5f * log1pf((2.0f * x) / (1.0f - x));
}

float powf(float x, float y) {
  if (y == 0.0f) return 1.0f;
  if (x == 0.0f) return y > 0.0f ? 0.0f : (1.0f / 0.0f);
  if (x < 0.0f) {
    float yi = truncf(y);
    if (yi == y) {
      float r = expf(y * logf(-x));
      int32_t k = (int32_t)yi;
      return (k & 1) ? -r : r;
    }
    return 0.0f / 0.0f;
  }
  return expf(y * logf(x));
}

float hypotf(float x, float y) {
  float ax = fabsf(x), ay = fabsf(y);
  if (ay > ax) { float t = ax; ax = ay; ay = t; }
  if (ax == 0.0f) return 0.0f;
  float r = ay / ax;
  return ax * sqrtf(1.0f + r * r);
}

float cbrtf(float x) {
  if (x == 0.0f) return 0.0f;
  float r = expf(logf(fabsf(x)) * (1.0f / 3.0f));
  return copysignf(r, x);
}

float erfcf(float x) {
  return 1.0f - erff(x);
}

/* Extended IEEE-754 helpers for FlagGems coverage */
int __coral_isnan_f32(float x) {
  return (x != x) ? 1 : 0;
}

int __coral_isinf_f32(float x) {
  uint32_t u = f32_to_bits(x) & 0x7fffffffu;
  return (u == 0x7f800000u) ? 1 : 0;
}

float erfcxf(float x) {
  /* exp(x^2) * erfc(x), clamped safely for moderate RV32F range */
  if (x >= 0.0f && x <= 8.0f) return expf(x * x) * erfcf(x);
  if (x > 8.0f) {
    float inv = 1.0f / x;
    return 0.5641895835f * inv * (1.0f - 0.5f * inv * inv);
  }
  return expf(x * x) * erfcf(x);
}

float nextafterf(float x, float y) {
  if (x != x || y != y) return x + y;
  if (x == y) return y;
  uint32_t ux = f32_to_bits(x);
  if (x == 0.0f) {
    uint32_t sign = f32_to_bits(y) & 0x80000000u;
    return bits_to_f32(sign | 1u);
  }
  if ((x > 0.0f && x < y) || (x < 0.0f && x > y))
    ux += 1u;
  else
    ux -= 1u;
  return bits_to_f32(ux);
}
