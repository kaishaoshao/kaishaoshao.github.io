#ifndef CORAL_GUIDE_TASK_ABI_H
#define CORAL_GUIDE_TASK_ABI_H
#include <stdint.h>

typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t bindings[3], scalars[4], done;
} NcKernelArgs;

#define NC_KERNEL_ABI_V3 3u
typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t binding_count, scalar_count, done;
  uint32_t bindings[8], scalars[12];
} NcKernelArgsV3;

#endif
