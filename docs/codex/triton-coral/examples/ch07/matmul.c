#include <stdint.h>
#include "task_abi.h"
#include "MatrixDescriptor.h"

enum { TM = 16, TN = 16, TK = 4 };
typedef int (*Tile)(const int8_t *, const int8_t *, int32_t *);

static int multiply_program(const int8_t *a, const int8_t *b, uint32_t *c,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t sa,
                            uint32_t sb, uint32_t sc, uint32_t px, uint32_t py,
                            Tile tile) {
  uint32_t r0 = px * TM, c0 = py * TN;
  if (r0 >= m || c0 >= n)
    return 0;
  uint32_t acc[TM * TN];
  int32_t partial[TM * TN];
  int8_t ap[TK * TM], bp[TK * TN];
  for (unsigned i = 0; i < TM * TN; ++i)
    acc[i] = 0;
  uint32_t valid_m = m - r0 < TM ? m - r0 : TM;
  uint32_t valid_n = n - c0 < TN ? n - c0 : TN;
  for (uint32_t t0 = 0; t0 < k; t0 += TK) {
    for (unsigned t = 0; t < TK; ++t) {
      // Hardware reads four K-major rows. Padding is introduced before the tile.
      for (unsigned r = 0; r < TM; ++r)
        ap[t * TM + r] = r < valid_m && t0 + t < k ? a[(r0 + r) * sa + t0 + t] : 0;
      for (unsigned col = 0; col < TN; ++col)
        bp[t * TN + col] = col < valid_n && t0 + t < k ? b[(t0 + t) * sb + c0 + col] : 0;
    }
    if (tile(ap, bp, partial))
      return 1;
    for (unsigned i = 0; i < TM * TN; ++i)
      acc[i] += (uint32_t)partial[i];
  }
  // Never write the padding of C, including the last physical row.
  for (unsigned r = 0; r < valid_m; ++r)
    for (unsigned col = 0; col < valid_n; ++col)
      c[(r0 + r) * sc + c0 + col] = acc[r * TN + col];
  return 0;
}

#ifdef CORAL_HOST_TEST
static int reference_tile(const int8_t *a, const int8_t *b, int32_t *out) {
  for (unsigned r = 0; r < TM; ++r) {
    for (unsigned col = 0; col < TN; ++col) {
      int32_t sum = 0;
      for (unsigned k = 0; k < TK; ++k)
        sum += (int32_t)a[k * TM + r] * (int32_t)b[k * TN + col];
      out[r * TN + col] = sum;
    }
  }
  return 0;
}

int host_program(const int8_t *a, const int8_t *b, uint32_t *c,
                 uint32_t m, uint32_t n, uint32_t k, uint32_t sa, uint32_t sb,
                 uint32_t sc, uint32_t px, uint32_t py) {
  return multiply_program(a, b, c, m, n, k, sa, sb, sc, px, py, reference_tile);
}
#else
extern void coral_zvt_tile_entry(volatile NcKernelArgs *tile);

static int zvt_tile(const int8_t *a, const int8_t *b, int32_t *c) {
  volatile uint32_t done = 0;
  NcKernelArgs tile;
  // Only these fields are read by the pinned leaf microkernel.
  tile.abi = 2;
  tile.size = sizeof(tile);
  tile.bindings[0] = (uint32_t)(uintptr_t)a;
  tile.bindings[1] = (uint32_t)(uintptr_t)b;
  tile.bindings[2] = (uint32_t)(uintptr_t)c;
  tile.done = (uint32_t)(uintptr_t)&done;
  coral_zvt_tile_entry(&tile);
  return done != 1;
}


void _mlir_ciface_coral_zvt_accumulate_i8(const MatrixDescriptor *a_desc,
                                        const MatrixDescriptor *b_desc,
                                        const MatrixDescriptor *c_desc) {
  const int8_t *a = (const int8_t *)a_desc->aligned + a_desc->offset;
  const int8_t *b = (const int8_t *)b_desc->aligned + b_desc->offset;
  uint32_t *c = (uint32_t *)c_desc->aligned + c_desc->offset;
  int8_t ap[TK * TM], bp[TK * TN];
  int32_t partial[TM * TN];
  for (unsigned k0 = 0; k0 < 32; k0 += TK) {
    for (unsigned k = 0; k < TK; ++k) {
      for (unsigned r = 0; r < TM; ++r)
        ap[k * TM + r] = a[r * 32 + k0 + k];
      for (unsigned col = 0; col < TN; ++col)
        bp[k * TN + col] = b[(k0 + k) * TN + col];
    }
    if (zvt_tile(ap, bp, partial))
      __builtin_trap();
    for (unsigned i = 0; i < TM * TN; ++i)
      c[i] += (uint32_t)partial[i];
  }
}

#ifdef CORAL_STANDALONE_FIXTURE
/* 仅在独立测试夹具（examples/ch07/run.py）下定义 kernel_entry；
 * 放进 triton-coral 的 _RUNTIME_EXTRA_SRCS 时不要定义该宏，
 * 以免与 entry.c 冲突（_mlir_ciface_coral_zvt_accumulate_i8 始终导出）。 */
void kernel_entry(const void *frame) {
  const NcKernelArgsV3 *args = frame;
  if (args->abi != 3 || args->size != sizeof(*args) ||
      args->binding_count != 3 || args->scalar_count != 6)
    return;
  const uint32_t *s = args->scalars;
  if (multiply_program((const int8_t *)(uintptr_t)args->bindings[0],
                       (const int8_t *)(uintptr_t)args->bindings[1],
                       (uint32_t *)(uintptr_t)args->bindings[2],
                       s[0], s[1], s[2], s[3], s[4], s[5],
                       args->program_id[0], args->program_id[1], zvt_tile))
    return;
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
#endif
#endif
