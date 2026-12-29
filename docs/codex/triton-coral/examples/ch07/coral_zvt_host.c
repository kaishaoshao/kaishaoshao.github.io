#include <stdint.h>

/* External real Zvt microkernels implemented in backend/runtime/coral_zvt.S.
 * Link-safe: never exports kernel_entry() so it links cleanly alongside entry.c.in.
 */
extern void coral_zvt_tile_i8_16x16x4(const int8_t *a_kmajor,
                                      const int8_t *b_kmajor,
                                      int32_t *c_16x16);

extern void coral_zvt_tile_u8_16x16x4(const uint8_t *a_kmajor,
                                      const uint8_t *b_kmajor,
                                      int32_t *c_16x16);

extern void coral_zvt_tile_f32_16x16x4(const float *a_kmajor,
                                       const float *b_kmajor,
                                       float *c_16x16);

extern void coral_zvt_tile_f16_16x16x4(const uint16_t *a_kmajor,
                                       const uint16_t *b_kmajor,
                                       float *c_16x16);

extern void coral_zvt_tile_bf16_16x16x4(const uint16_t *a_kmajor,
                                        const uint16_t *b_kmajor,
                                        float *c_16x16);

enum { CORAL_ZVT_TM = 16, CORAL_ZVT_TN = 16, CORAL_ZVT_TK = 4 };

static float coral_bf16_to_f32(uint16_t x) {
  union { uint32_t u; float f; } v;
  v.u = ((uint32_t)x) << 16;
  return v.f;
}

static uint16_t coral_f32_to_bf16(float f) {
  union { uint32_t u; float f; } v;
  v.f = f;
  return (uint16_t)(v.u >> 16);
}

static float coral_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t frac = h & 0x03ffu;
  uint32_t bits;
  if (exp == 0) {
    bits = sign;
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  union { uint32_t u; float f; } v;
  v.u = bits;
  return v.f;
}

static uint16_t coral_f32_to_f16(float f) {
  union { uint32_t u; float f; } v;
  v.f = f;
  uint32_t sign = (v.u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
  uint32_t frac = (v.u >> 13) & 0x03ffu;
  if (exp <= 0)
    return (uint16_t)sign;
  if (exp >= 31)
    return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
}

/* 1) Signed INT8: A[16,32] x B[32,16] -> C[16,16] (i32, vtmms.tvv) */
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
          sum += (int32_t)ap[k * CORAL_ZVT_TM + m] * (int32_t)bp[k * CORAL_ZVT_TN + n];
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

/* 2) Unsigned UINT8: A[16,32] x B[32,16] -> C[16,16] (i32, vtmmu.tvv) */
void coral_zvt_accumulate_u8(const uint8_t *a, const uint8_t *b, int32_t *c) {
  uint8_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  uint8_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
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
          sum += (int32_t)ap[k * CORAL_ZVT_TM + m] * (int32_t)bp[k * CORAL_ZVT_TN + n];
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_u8_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* 3) FP32: A[16,16] x B[16,16] -> C[16,16] (f32, vtfmm.tvv) */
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

/* 4) FP16: A[16,16] x B[16,16] -> C[16,16] (f32, vtfmm.alt.tvv) */
void coral_zvt_accumulate_f16(const uint16_t *a, const uint16_t *b, float *c) {
  uint16_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  uint16_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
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
          sum += coral_f16_to_f32(ap[k * CORAL_ZVT_TM + m]) *
                 coral_f16_to_f32(bp[k * CORAL_ZVT_TN + n]);
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_f16_16x16x4(ap, bp, partial);
#endif
    for (unsigned i = 0; i < CORAL_ZVT_TM * CORAL_ZVT_TN; ++i)
      c[i] += partial[i];
  }
}

/* 5) BF16: A[16,16] x B[16,16] -> C[16,16] (f32, vtfmm.alt.tvv) */
void coral_zvt_accumulate_bf16(const uint16_t *a, const uint16_t *b, float *c) {
  uint16_t ap[CORAL_ZVT_TK * CORAL_ZVT_TM];
  uint16_t bp[CORAL_ZVT_TK * CORAL_ZVT_TN];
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
          sum += coral_bf16_to_f32(ap[k * CORAL_ZVT_TM + m]) *
                 coral_bf16_to_f32(bp[k * CORAL_ZVT_TN + n]);
        partial[m * CORAL_ZVT_TN + n] = sum;
      }
    }
#else
    coral_zvt_tile_bf16_16x16x4(ap, bp, partial);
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
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 16; ++n) {
      int32_t ref = 0;
      for (int k = 0; k < 32; ++k) ref += (int32_t)a[m * 32 + k] * (int32_t)b[k * 16 + n];
      if (c[m * 16 + n] != ref) { fprintf(stderr, "MISMATCH i8\n"); return 1; }
    }

  uint8_t ua[16 * 32], ub[32 * 16];
  int32_t uc[16 * 16] = {0};
  for (int i = 0; i < 16 * 32; ++i) ua[i] = (uint8_t)((i * 11 + 5) % 200);
  for (int i = 0; i < 32 * 16; ++i) ub[i] = (uint8_t)((i * 9 + 7) % 200);
  coral_zvt_accumulate_u8(ua, ub, uc);
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 16; ++n) {
      int32_t ref = 0;
      for (int k = 0; k < 32; ++k) ref += (int32_t)ua[m * 32 + k] * (int32_t)ub[k * 16 + n];
      if (uc[m * 16 + n] != ref) { fprintf(stderr, "MISMATCH u8\n"); return 1; }
    }

  float fa[16 * 16], fb[16 * 16], fc[16 * 16] = {0};
  uint16_t ha[16 * 16], hb[16 * 16], ba[16 * 16], bb[16 * 16];
  float hc[16 * 16] = {0}, bc[16 * 16] = {0};
  for (int i = 0; i < 16 * 16; ++i) {
    fa[i] = (float)((i * 3 + 1) % 9 - 4) * 0.25f;
    fb[i] = (float)((i * 5 + 2) % 7 - 3) * 0.5f;
    ha[i] = coral_f32_to_f16(fa[i]);
    hb[i] = coral_f32_to_f16(fb[i]);
    ba[i] = coral_f32_to_bf16(fa[i]);
    bb[i] = coral_f32_to_bf16(fb[i]);
  }
  coral_zvt_accumulate_f32(fa, fb, fc);
  coral_zvt_accumulate_f16(ha, hb, hc);
  coral_zvt_accumulate_bf16(ba, bb, bc);
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 16; ++n) {
      float ref = 0.0f;
      for (int k = 0; k < 16; ++k) ref += fa[m * 16 + k] * fb[k * 16 + n];
      if (fc[m * 16 + n] != ref || hc[m * 16 + n] != ref || bc[m * 16 + n] != ref) {
        fprintf(stderr, "MISMATCH float/f16/bf16 (%d,%d)\n", m, n);
        return 1;
      }
    }
  printf("PASS HOST REF: Zvt K-major pack i8/u8(16x32x16) & f32/f16/bf16(16x16x16) exact diff=0\n");
  return 0;
}
#endif
