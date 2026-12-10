/* Freestanding RV32V (rv32imf_zve32x_zvl128b) 归约代码生成对比基准。
 *
 * 对比三种写法在锁定 LLVM 24 下的真实 RV32V 汇编与动态指令数：
 * 1) sum_naive_m1   : LMUL=1，每轮循环都执行横向归约 vredsum.vs + vmv.s.x/vmv.x.s；
 * 2) sum_vec_acc_m2 : LMUL=2，循环内仅用纵向 vadd.vv（tu 尾保留）累加到向量寄存器，
 *                     出循环后仅做唯一 1 次 vredsum.vs；
 * 3) sum_vec_acc_m4 : LMUL=4（每次处理 16 个 i32），进一步将循环轮数再减半；
 * 4) max_vec_acc_m2 : Softmax/LayerNorm 场景的向量常驻最大值归约（循环内 vmax.vv，
 *                     出循环后仅做唯一 1 次 vredmax.vs）。
 */
#include <stdint.h>
#include <riscv_vector.h>

int32_t sum_naive_m1(const int32_t *x, uint32_t n) {
  int32_t acc = 0;
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1(n - i);
    vint32m1_t v = __riscv_vle32_v_i32m1(x + i, vl);
    vint32m1_t s = __riscv_vmv_s_x_i32m1(acc, 1);
    acc = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(v, s, vl));
    i += (uint32_t)vl;
  }
  return acc;
}

int32_t sum_vec_acc_m2(const int32_t *x, uint32_t n) {
  size_t vlmax = __riscv_vsetvlmax_e32m2();
  vint32m2_t vacc = __riscv_vmv_v_x_i32m2(0, vlmax);
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m2(n - i);
    vint32m2_t v = __riscv_vle32_v_i32m2(x + i, vl);
    /* tu（tail undisturbed）保证尾块不足 vlmax 时，未活跃的高位 lane 保持原累加值不变。 */
    vacc = __riscv_vadd_vv_i32m2_tu(vacc, vacc, v, vl);
    i += (uint32_t)vl;
  }
  vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m2_i32m1(vacc, zero, vlmax));
}

int32_t sum_vec_acc_m4(const int32_t *x, uint32_t n) {
  size_t vlmax = __riscv_vsetvlmax_e32m4();
  vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m4(n - i);
    vint32m4_t v = __riscv_vle32_v_i32m4(x + i, vl);
    vacc = __riscv_vadd_vv_i32m4_tu(vacc, vacc, v, vl);
    i += (uint32_t)vl;
  }
  vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(vacc, zero, vlmax));
}

int32_t max_vec_acc_m2(const int32_t *x, uint32_t n) {
  if (n == 0)
    return INT32_MIN;
  size_t vlmax = __riscv_vsetvlmax_e32m2();
  vint32m2_t vmax = __riscv_vmv_v_x_i32m2(INT32_MIN, vlmax);
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m2(n - i);
    vint32m2_t v = __riscv_vle32_v_i32m2(x + i, vl);
    vmax = __riscv_vmax_vv_i32m2_tu(vmax, vmax, v, vl);
    i += (uint32_t)vl;
  }
  vint32m1_t init = __riscv_vmv_s_x_i32m1(INT32_MIN, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m2_i32m1(vmax, init, vlmax));
}
