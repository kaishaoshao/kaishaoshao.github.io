#include "task_abi.h"

// Device leaf for the scratchpad-local views of this exercise.
void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  uint32_t active = args->scalars[0];
  if (args->abi != 2 || args->size != sizeof(*args) || active == 0 || active > 512)
    return;
  const uint32_t *input = (const uint32_t *)(uintptr_t)args->bindings[0];
  uint32_t *output = (uint32_t *)(uintptr_t)args->bindings[1];
  for (uint32_t i = 0; i < active; ++i)
    output[i] = input[i] + 7u;
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
