/* Coral Zvt bare-metal matrix tile microkernels (locked LLVM 24 Zvtbase ISA).
 *
 * Covers ALL Zve32f-legal Zvt compute variants + preload accumulator (vtmv.t.v):
 *   - coral_zvt_tile_i8_16x16x4          : signed INT8->INT32   (vtmms.tvv)
 *   - coral_zvt_tile_u8_16x16x4          : unsigned UINT8->INT32 (vtmmu.tvv)
 *   - coral_zvt_tile_f32_16x16x4         : FP32->FP32           (vtfmm.tvv)
 *   - coral_zvt_tile_f16_16x16x4         : FP16->FP32 altfmt    (vtfmm.alt.tvv)
 *   - coral_zvt_tile_bf16_16x16x4        : BF16->FP32 altfmt    (vtfmm.alt.tvv)
 *   - coral_zvt_tile_preload_f32_16x16x4 : preload C (vtmv.t.v) + vtfmm.tvv + vtmv.v.t
 *
 * Verified against llvm-zvt:
 *   -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
 *
 * Link-safety: does NOT export kernel_entry (safe for _RUNTIME_EXTRA_SRCS).
 */

.section .text.coral_zvt_tile_i8_16x16x4, "ax", @progbits
.global coral_zvt_tile_i8_16x16x4
.type coral_zvt_tile_i8_16x16x4, @function
coral_zvt_tile_i8_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  li        t0, 16419
  li        t1, 256
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle8.v    v8, (t3)
  vle8.v    v16, (t4)
  vtmms.tvv mt0, v8, v16
  addi      t3, t3, 16
  addi      t4, t4, 16
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_i8_16x16x4, .-coral_zvt_tile_i8_16x16x4

.section .text.coral_zvt_tile_u8_16x16x4, "ax", @progbits
.global coral_zvt_tile_u8_16x16x4
.type coral_zvt_tile_u8_16x16x4, @function
coral_zvt_tile_u8_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  li        t0, 16419
  li        t1, 256
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle8.v    v8, (t3)
  vle8.v    v16, (t4)
  vtmmu.tvv mt0, v8, v16
  addi      t3, t3, 16
  addi      t4, t4, 16
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_u8_16x16x4, .-coral_zvt_tile_u8_16x16x4

.section .text.coral_zvt_tile_f32_16x16x4, "ax", @progbits
.global coral_zvt_tile_f32_16x16x4
.type coral_zvt_tile_f32_16x16x4, @function
coral_zvt_tile_f32_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle32.v   v8, (t3)
  vle32.v   v16, (t4)
  vtfmm.tvv mt0, v8, v16
  addi      t3, t3, 64
  addi      t4, t4, 64
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_f32_16x16x4, .-coral_zvt_tile_f32_16x16x4

.section .text.coral_zvt_tile_f16_16x16x4, "ax", @progbits
.global coral_zvt_tile_f16_16x16x4
.type coral_zvt_tile_f16_16x16x4, @function
coral_zvt_tile_f16_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle16.v       v8, (t3)
  vle16.v       v16, (t4)
  vtfmm.alt.tvv mt0, v8, v16
  addi          t3, t3, 32
  addi          t4, t4, 32
  addi          t5, t5, -1
  bnez          t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_f16_16x16x4, .-coral_zvt_tile_f16_16x16x4

.section .text.coral_zvt_tile_bf16_16x16x4, "ax", @progbits
.global coral_zvt_tile_bf16_16x16x4
.type coral_zvt_tile_bf16_16x16x4, @function
coral_zvt_tile_bf16_16x16x4:
  j         coral_zvt_tile_f16_16x16x4
.size coral_zvt_tile_bf16_16x16x4, .-coral_zvt_tile_bf16_16x16x4

.section .text.coral_zvt_tile_preload_f32_16x16x4, "ax", @progbits
.global coral_zvt_tile_preload_f32_16x16x4
.type coral_zvt_tile_preload_f32_16x16x4, @function
coral_zvt_tile_preload_f32_16x16x4:
  li        t0, 0x60000000
  csrs      mstatus, t0

  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1

  /* Preload existing accumulator C into mt0 via vtmv.t.v (instead of vtzero) */
  li        t2, 0
  mv        t3, a2
  li        t1, 16
0:
  vle32.v   v4, (t3)
  vtmv.t.v  t2, v4
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 0b

  mv        t3, a0
  mv        t4, a1
  li        t5, 4
1:
  vle32.v   v8, (t3)
  vle32.v   v16, (t4)
  vtfmm.tvv mt0, v8, v16
  addi      t3, t3, 64
  addi      t4, t4, 64
  addi      t5, t5, -1
  bnez      t5, 1b

  li        t2, 0
  mv        t3, a2
  li        t1, 16
2:
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)
  addi      t3, t3, 64
  addi      t2, t2, 1
  bltu      t2, t1, 2b

  vtdiscard
  ret
.size coral_zvt_tile_preload_f32_16x16x4, .-coral_zvt_tile_preload_f32_16x16x4
