#include "../ch07/MatrixDescriptor.h"

void coral_dot_f16_f32(const uint16_t *a, const uint16_t *b, float *c,
                       uint32_t m, uint32_t n, uint32_t k,
                       uint32_t sa, uint32_t sb, uint32_t sc);

// Selection checks static layouts and types. Read f16 storage as raw bits.
// Only f32 values reach arithmetic, so no target f16 instructions are required.
void _mlir_ciface_coral_accumulate_f16(const MatrixDescriptor *a_desc,
                                     const MatrixDescriptor *b_desc,
                                     const MatrixDescriptor *c_desc) {
  const uint16_t *a = (const uint16_t *)a_desc->aligned + a_desc->offset;
  const uint16_t *b = (const uint16_t *)b_desc->aligned + b_desc->offset;
  float *c = (float *)c_desc->aligned + c_desc->offset;
  coral_dot_f16_f32(a, b, c, 16, 16, 16, 16, 16, 16);
}
