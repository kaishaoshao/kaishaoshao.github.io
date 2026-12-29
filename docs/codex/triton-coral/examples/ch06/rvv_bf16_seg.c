// rvv_bf16_seg.c — Ch06 路线 C 扩展叶函数库：
//   1) 分段跨步访存 `vlseg2e32.v` / `vsseg2e32.v`（AoS 2-tuple 交错读写，LLVM 用 target tuple 类型）；
//   2) BF16 向量转换与乘加 `vfncvtbf16` / `vfwcvtbf16` / `vfwmaccbf16`
//      （需要 `-march=rv32imf_zicsr_zve32f_zvl128b_zvfbfmin_zvfbfwma`）。
//
// 遵守 _RUNTIME_EXTRA_SRCS 链接安全约束：不默认导出 kernel_entry()。
#include <riscv_vector.h>
#include <stdint.h>

// 1) 2 路交错拷贝 / 分离：in[2*i + 0], in[2*i + 1] -> out[2*i + 0], out[2*i + 1]
void coral_rvv_seg2_swap_i32(const int32_t *in, int32_t *out, uint32_t pairs) {
  uint32_t i = 0;
  while (i < pairs) {
    size_t vl = __riscv_vsetvl_e32m1(pairs - i);
    vint32m1x2_t seg = __riscv_vlseg2e32_v_i32m1x2(in + 2 * i, vl);
    vint32m1_t v0 = __riscv_vget_v_i32m1x2_i32m1(seg, 0);
    vint32m1_t v1 = __riscv_vget_v_i32m1x2_i32m1(seg, 1);
    vint32m1x2_t swapped = __riscv_vcreate_v_i32m1x2(v1, v0);
    __riscv_vsseg2e32_v_i32m1x2(out + 2 * i, swapped, vl);
    i += (uint32_t)vl;
  }
}

#if defined(__riscv_zvfbfmin) && defined(__riscv_zvfbfwma)
// 2) FP32 -> BF16 压缩 -> BF16 扩回 FP32 -> vfwmaccbf16(acc + x*y)
void coral_rvv_bf16_cvt_fma(const float *a, const float *b, float *out, uint32_t n) {
  uint32_t i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1(n - i);
    vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
    vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
    vbfloat16mf2_t ba = __riscv_vfncvtbf16_f_f_w_bf16mf2(va, vl);
    vbfloat16mf2_t bb = __riscv_vfncvtbf16_f_f_w_bf16mf2(vb, vl);
    vfloat32m1_t acc = __riscv_vfwcvtbf16_f_f_v_f32m1(ba, vl);
    acc = __riscv_vfwmaccbf16_vv_f32m1(acc, ba, bb, vl);
    __riscv_vse32_v_f32m1(out + i, acc, vl);
    i += (uint32_t)vl;
  }
}
#endif

#ifdef CORAL_STANDALONE_FIXTURE
void kernel_entry(void) {}
#endif
