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
