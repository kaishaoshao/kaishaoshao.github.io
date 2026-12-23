/* Coral Zvt bare-metal matrix tile microkernels (locked LLVM 24 Zvtbase ISA).
 *
 * Verified against llvm-zvt:
 *   -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
 *
 * INT8 kernel follows official coralnpu `feat/ncoral-dma-events-zvt:experiments/multicore/device/zvt.c`
 * verbatim:
 *   - NO intervening vsetvli between msetmtype and tile ops (vsetvli resets mtype/altfmt).
 *   - e32 row view:    msetmtype (16417, 18), msettn (zero, 16) for vtzero / vtmv.v.t
 *   - e8->e32 widening: msetmtype (16419, 256), msettn (zero, 16) for vtmms.tvv
 *   - C row stride is 64 bytes (16 x int32 = 64 B, LMUL=4 on v4..v7).
 *
 * Hardware simulator note:
 *   Official coralnpu RTL DOES include full Zvt Verilog (hdl/verilog/rvv/design/Zvt/<module>.sv,
 *   built with --enableVme=True -DZVT_ON -DZVTBF16FMM_ON via VME_CORE_MINI_AXI_VOPTS).
 *   However, coralnpu/utils/coral_sim/build.py:142 builds `coral-rvv-sim` from
 *   `//tests/verilator_sim:rvv_core_mini_axi_sim` (without -DZVT_ON).
 *
 * Link-safety: does NOT export kernel_entry (safe for _RUNTIME_EXTRA_SRCS).
 */

.section .text.coral_zvt_tile_i8_16x16x4, "ax", @progbits
.global coral_zvt_tile_i8_16x16x4
.type coral_zvt_tile_i8_16x16x4, @function
/* void coral_zvt_tile_i8_16x16x4(const int8_t *a_kmajor,
 *                                const int8_t *b_kmajor,
 *                                int32_t *c_16x16);
 */
coral_zvt_tile_i8_16x16x4:
  /* 1. Enable Zvt (mstatus.MS = 0x60000000) */
  li        t0, 0x60000000
  csrs      mstatus, t0

  /* 2. Switch to e32 16x16 accumulator view & clear mt0 */
  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  /* 3. Switch to e8->e32 widening mode & stream K=0..3 rows */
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

  /* 4. Switch back to e32 row view, extract 16 rows (stride = 64 B) */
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

  /* 5. Release Zvt tile state */
  vtdiscard
  ret
.size coral_zvt_tile_i8_16x16x4, .-coral_zvt_tile_i8_16x16x4

.section .text.coral_zvt_tile_f32_16x16x4, "ax", @progbits
.global coral_zvt_tile_f32_16x16x4
.type coral_zvt_tile_f32_16x16x4, @function
/* void coral_zvt_tile_f32_16x16x4(const float *a_kmajor,
 *                                 const float *b_kmajor,
 *                                 float *c_16x16);
 */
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
