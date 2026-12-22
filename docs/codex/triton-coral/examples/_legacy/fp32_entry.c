#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "RV32 only");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected ABI v2");
extern void add_kernel(const float *x, const float *y, float *out, int32_t n,
                       const NcKernelArgs *context);

static int compatible(uint32_t input, uint32_t output, uint64_t bytes) {
  // Disjoint views and exact base alias are safe for this pointwise program.
  return input == output || input + bytes <= output || output + bytes <= input;
}

void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2u || args->size != sizeof(*args) || args->core_id != 0u ||
      args->grid[1] != 1u || args->grid[2] != 1u || args->program_id[1] || args->program_id[2] ||
      args->program_id[0] >= args->grid[0] || !args->done)
    return;

  uint32_t n = args->scalars[0];
  uint32_t x = args->bindings[0], y = args->bindings[1], out = args->bindings[2];
  uint64_t bytes = (uint64_t)n * sizeof(float);
  // Up to 128 lanes are emitted. The last logical lane must fit signed i32.
  if ((n > INT32_MAX) || args->program_id[0] >= (1u << 24) ||
      ((x | y | out | args->done) & 3u) ||
      x + bytes > (UINT64_C(1) << 32) || y + bytes > (UINT64_C(1) << 32) ||
      out + bytes > (UINT64_C(1) << 32) ||
      !compatible(x, out, bytes) || !compatible(y, out, bytes))
    return;

  add_kernel((const float *)(uintptr_t)x, (const float *)(uintptr_t)y,
             (float *)(uintptr_t)out, n, args);
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
