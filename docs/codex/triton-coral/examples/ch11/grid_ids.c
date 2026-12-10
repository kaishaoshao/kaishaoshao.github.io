#include "task_abi.h"

// Device reference for s6_grid.grid_ids. Only bindings[0] is used.
void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2 || args->size != sizeof(*args) || !args->grid[0] || !args->grid[1] ||
      args->program_id[0] >= args->grid[0] || args->program_id[1] >= args->grid[1] ||
      args->grid[2] != 1 || args->program_id[2])
    return;
  uint32_t x = args->program_id[0], y = args->program_id[1];
  uint32_t nx = args->grid[0], ny = args->grid[1];
  uint32_t *out = (uint32_t *)(uintptr_t)args->bindings[0];
  out[x + nx * y] = x + 100u * y + 10000u * nx + 1000000u * ny;
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
