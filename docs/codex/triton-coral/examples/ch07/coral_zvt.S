/* Coral Zvt bare-metal matrix tile microkernels (locked LLVM 24 Zvtbase ISA).
 *
 * Verified against llvm-zvt:
 *   -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
 *
 * Note: official single-core coral-rvv-sim does NOT decode Zvt opcodes;
 * these kernels generate real Zvt machine code ELF for Zvt-enabled Coral RTL / hardware,
 * while Block2DDotLowering.cpp provides the executable RVV vfmacc.vf fallback on coral-rvv-sim.
 *
 * Link-safety: does NOT export kernel_entry (safe for _RUNTIME_EXTRA_SRCS).
 */

.section .text.coral_zvt_tile_i8_16x16x4, "ax", @progbits
.global coral_zvt_tile_i8_16x16x4
.type coral_zvt_tile_i8_16x16x4, @function
/* void coral_zvt_tile_i8_16x16x4(const int8_t *a_kmajor,
 *                                const int8_t *b_kmajor,
 *                                int32_t *c_16x16);
 *   a0 = A[4][16] (int8, K-major packed, 64 bytes)
 *   a1 = B[4][16] (int8, K-major packed, 64 bytes)
 *   a2 = C[16][16] (int32, row-major, 1024 bytes)
 */
coral_zvt_tile_i8_16x16x4:
  /* 1. Enable Zvt (mstatus[30:29] = 0x60000000) and RVV (mstatus[10:9] = 0x600) */
  lui   t0, 0x60000
  addi  t0, t0, 0x600
  csrs  mstatus, t0

  /* 2. Configure matrix tile state (SEW=8, TK=4, TN=16) and clear tile acc mt0 */
  li        t1, 0
  msetmtype zero, t1
  msettn    t1, zero
  vtzero    mt0

  /* 3. Set RVV vector length for 16 int8 elements (LMUL=1 on VLEN=128) */
  li      t2, 16
  vsetvli zero, t2, e8, m1, ta, ma

  /* 4. Stream K=0..3 rows of packed A & B and accumulate via Zvt vtmms.tvv */
  li    t3, 4
1:
  vle8.v    v0, (a0)
  vle8.v    v4, (a1)
  vtmms.tvv mt0, v0, v4
  addi      a0, a0, 16
  addi      a1, a1, 16
  addi      t3, t3, -1
  bnez      t3, 1b

  /* 5. Extract tile rows from mt0 (int32) and store 16x16 result matrix */
  li      t2, 4
  vsetvli zero, t2, e32, m1, ta, ma
  li      t3, 0
  li      t4, 16
2:
  vtmv.v.t v8, t3
  vse32.v  v8, (a2)
  addi     a2, a2, 16
  addi     t3, t3, 1
  blt      t3, t4, 2b

  /* 6. Release Zvt tile state cleanly before returning to RVV/scalar code */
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
  lui   t0, 0x60000
  addi  t0, t0, 0x600
  csrs  mstatus, t0

  li        t1, 0
  msetmtype zero, t1
  msettn    t1, zero
  vtzero    mt0

  li      t2, 4
  vsetvli zero, t2, e32, m1, ta, ma
  li      t3, 4
1:
  vle32.v   v0, (a0)
  vle32.v   v4, (a1)
  vtfmm.tvv mt0, v0, v4
  addi      a0, a0, 16
  addi      a1, a1, 16
  addi      t3, t3, -1
  bnez      t3, 1b

  li      t3, 0
  li      t4, 16
2:
  vtmv.v.t v8, t3
  vse32.v  v8, (a2)
  addi     a2, a2, 16
  addi     t3, t3, 1
  blt      t3, t4, 2b

  vtdiscard
  ret
.size coral_zvt_tile_f32_16x16x4, .-coral_zvt_tile_f32_16x16x4
