#include <stdint.h>
#include <riscv_zvt.h>

// End-to-end INT8->INT32 Zvt GEMM K-loop written in C using the official
// Clang builtin header <riscv_zvt.h> (which includes <riscv_vector.h>).
// Compile with zero manual -march flags:
//   clang --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c examples/gemm_zvt.c -o /tmp/gemm_zvt.o
void coral_gemm_i8_kloop(const int8_t *A, const int8_t *B, int32_t *C,
                         size_t k_steps, size_t mtype, size_t vtype) {
  __riscv_zvt_msetmtype(mtype, vtype);
  __riscv_zvt_msettm(4);
  __riscv_zvt_msettn(4);
  __riscv_zvt_msettk(4);
  __riscv_zvt_vtzero(0);

  for (size_t k = 0; k < k_steps; ++k) {
    size_t vl = __riscv_vsetvl_e8m1(16);
    vint8m1_t va = __riscv_vle8_v_i8m1(A + k * 16, vl);
    vint8m1_t vb = __riscv_vle8_v_i8m1(B + k * 16, vl);
    __riscv_zvt_vtmms_tvv(0, va, vb);
  }

  __riscv_zvt_vtse32(0, C);
  __riscv_zvt_vtdiscard();
}
