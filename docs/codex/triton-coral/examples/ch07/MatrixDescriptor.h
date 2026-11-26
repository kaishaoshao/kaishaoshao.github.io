#ifndef CORAL_TUTORIAL_MATRIX_DESCRIPTOR_H
#define CORAL_TUTORIAL_MATRIX_DESCRIPTOR_H
#include <stdint.h>

// Unpacked rank-2 descriptor for the standard index32 Func-to-LLVM C wrapper.
typedef struct {
  void *allocated;
  void *aligned;
  int32_t offset;
  int32_t sizes[2];
  int32_t strides[2];
} MatrixDescriptor;

#if defined(__riscv) && __riscv_xlen == 32
_Static_assert(sizeof(MatrixDescriptor) == 28, "RV32 ranked memref ABI");
#endif
#endif
