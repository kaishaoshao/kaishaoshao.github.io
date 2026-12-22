/* Freestanding RV32IMF soft-fp builtins for u64 <-> f32 conversions.
 *
 * Algorithms follow LLVM compiler-rt (Apache-2.0 WITH LLVM-exception):
 *   compiler-rt/lib/builtins/fixunssfdi.c (fp_fixuint_impl.inc)
 *   compiler-rt/lib/builtins/floatundisf.c (int_to_fp_impl.inc)
 * Implemented purely in integer RV32 arithmetic so zero FP64 instructions are emitted.
 */
#include <stdint.h>

uint64_t __fixunssfdi(float a) {
  uint32_t rep;
  __builtin_memcpy(&rep, &a, 4);
  if (rep & 0x80000000u)
    return 0ull; /* negative or -0.0 */
  int32_t exponent = (int32_t)((rep >> 23) & 0xFFu) - 127;
  uint32_t sig = (rep & 0x7FFFFFu) | 0x800000u;
  if (exponent < 0)
    return 0ull;
  if (exponent >= 64)
    return 0xFFFFFFFFFFFFFFFFull; /* overflow / inf / nan */
  if (exponent < 23)
    return (uint64_t)(sig >> (23 - exponent));
  return ((uint64_t)sig) << (exponent - 23);
}

float __floatundisf(uint64_t a) {
  if (a == 0ull)
    return 0.0f;
  int32_t sd = 64 - __builtin_clzll(a); /* number of significant bits (1..64) */
  int32_t e = sd - 1;
  uint32_t sig;
  if (sd > 24) {
    /* Round-to-nearest-even from sd bits down to 24 bits (implicit leading 1). */
    int32_t shift = sd - 24;
    uint64_t mant = a >> shift;
    uint64_t rem = a & ((1ull << shift) - 1ull);
    uint64_t half = 1ull << (shift - 1);
    if (rem > half || (rem == half && (mant & 1ull)))
      ++mant;
    if (mant >= (1ull << 24)) {
      mant >>= 1;
      ++e;
    }
    sig = (uint32_t)(mant & 0x7FFFFFu);
  } else {
    sig = (uint32_t)((a << (24 - sd)) & 0x7FFFFFu);
  }
  uint32_t rep = ((uint32_t)(e + 127) << 23) | sig;
  float out;
  __builtin_memcpy(&out, &rep, 4);
  return out;
}
