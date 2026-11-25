#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "expected RV32 addresses");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected Coral ABI v2");

// These are the flattened MemRef-to-LLVM arguments, in descriptor order.
extern void strided_bias(const int32_t *x_alloc, const int32_t *x_data,
                         int32_t x_offset, int32_t x_rows, int32_t x_cols,
                         int32_t x_row_stride, int32_t x_col_stride,
                         const int32_t *b_alloc, const int32_t *b_data,
                         int32_t b_offset, int32_t b_cols, int32_t b_stride,
                         int32_t *y_alloc, int32_t *y_data, int32_t y_offset,
                         int32_t y_rows, int32_t y_cols, int32_t y_row_stride,
                         int32_t y_col_stride, int32_t m, int32_t n, int32_t pid);

void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2u || args->size != sizeof(*args) || args->core_id != 0u)
    return;

  const uint32_t m = args->scalars[0], n = args->scalars[1];
  const uint32_t sx = args->scalars[2], sy = args->scalars[3];
  const uint32_t pid = args->program_id[0];
  if (!m || !n || sx < n || sy < n || m > INT32_MAX / sx || m > INT32_MAX / sy
      || pid > INT32_MAX / 4u || !args->done
      || ((args->bindings[0] | args->bindings[1] | args->bindings[2] | args->done) & 3u))
    return;

  // The host verifies allocations, disjoint ranges and buffer lifetimes before launch.
  const int32_t *x = (const int32_t *)(uintptr_t)args->bindings[0];
  const int32_t *bias = (const int32_t *)(uintptr_t)args->bindings[1];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[2];
  strided_bias(x, x, 0, m, n, sx, 1, bias, bias, 0, n, 1,
               y, y, 0, m, n, sy, 1, m, n, pid);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
