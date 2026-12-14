#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-${CORAL_BUILD:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/build}/bin}"
EX_DIR="$(cd "$(dirname "$0")" && pwd)"
TMPD="$(mktemp -d /tmp/zvt_verify_XXXXXX)"
trap 'rm -rf "$TMPD"' EXIT

echo "Using LLVM tools from: $BIN"
echo "Using examples from:   $EX_DIR"

# 1. CPU identity (-mcpu=help writes to stderr; save to file to avoid SIGPIPE with pipefail)
"$BIN/llc" -mtriple=riscv32 -mcpu=help >"$TMPD/help.txt" 2>&1
grep -q "coral-rv32" "$TMPD/help.txt"
echo "PASS [1/17]: llc -mcpu=help recognizes coral-rv32"

# 2. MC encoding + disassembler roundtrip
"$BIN/llvm-mc" -triple=riscv32 -mcpu=coral-rv32 -show-encoding "$EX_DIR/zvt.s" >"$TMPD/zvt.enc"
"$BIN/llvm-mc" -triple=riscv32 -mcpu=coral-rv32 -filetype=obj "$EX_DIR/zvt.s" -o "$TMPD/zvt.o"
"$BIN/llvm-objdump" -d --mcpu=coral-rv32 "$TMPD/zvt.o" >"$TMPD/zvt.dis"
grep -q "vtmms.tvv" "$TMPD/zvt.dis"
echo "PASS [2/17]: zvt.s MC encoding + llvm-objdump roundtrip"

# 3. MC negative check (-mattr=-zvtbase)
if "$BIN/llvm-mc" -triple=riscv32 -mcpu=coral-rv32 -mattr=-zvtbase "$EX_DIR/zvt.s" > /dev/null 2>&1; then
  echo "FAIL [3/17]: expected -mattr=-zvtbase to reject Zvt instructions" >&2
  exit 1
fi
echo "PASS [3/17]: -mattr=-zvtbase correctly rejects Zvt instructions"

# 4. llvm-mca on mixed scalar + vsetvli + Zvt
"$BIN/llvm-mca" -mtriple=riscv32 -mcpu=coral-rv32 -iterations=100 "$EX_DIR/zvt-mixed.s" >"$TMPD/mca_mixed.txt"
grep -q "CoralUnitTileMMA" "$TMPD/mca_mixed.txt"
echo "PASS [4/17]: zvt-mixed.s llvm-mca scheduling report"

# 5. llvm-mca on full GEMM + RVV + FP32 epilogue
"$BIN/llvm-mca" -mtriple=riscv32 -mcpu=coral-rv32 -iterations=50 "$EX_DIR/gemm_epilogue.s" >"$TMPD/mca_epi.txt"
grep -q "CoralUnitFPALU" "$TMPD/mca_epi.txt"
grep -q "CoralUnitVMem" "$TMPD/mca_epi.txt"
grep -q "CoralUnitVALU" "$TMPD/mca_epi.txt"
echo "PASS [5/17]: gemm_epilogue.s llvm-mca (RV32IMF + Zve32x + Zvt)"

# 6. llvm-mca -timeline on double-buffered tile loop
"$BIN/llvm-mca" -mtriple=riscv32 -mcpu=coral-rv32 -iterations=10   -timeline -timeline-max-iterations=2 "$EX_DIR/gemm_tile_loop.s" >"$TMPD/mca_tl.txt"
grep -q "Block RThroughput: 32.0" "$TMPD/mca_tl.txt"
echo "PASS [6/17]: gemm_tile_loop.s llvm-mca -timeline"

# 7. CodeGen + MachineVerifier on demo.ll & gemm_int8_16x16.ll
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs   -filetype=asm "$EX_DIR/demo.ll" -o "$TMPD/demo.s"
grep -q "vtmms.tvv" "$TMPD/demo.s"
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs   -filetype=asm "$EX_DIR/gemm_int8_16x16.ll" -o "$TMPD/gemm.s"
grep -q "vtdiscard" "$TMPD/gemm.s"
grep -q "zve32x1p0" "$TMPD/gemm.s"
if grep -q "zve32f" "$TMPD/gemm.s"; then
  echo "FAIL [7/17]: coral-rv32 unexpectedly pulled in zve32f" >&2
  exit 1
fi
echo "PASS [7/17]: demo.ll & gemm_int8_16x16.ll CodeGen + MachineVerifier + zve32x check"

# 8. GVN safety on vtmv_gvn_bug.ll (must preserve both vtmv.v.t calls after fix)
"$BIN/opt" -passes=gvn -S "$EX_DIR/vtmv_gvn_bug.ll" >"$TMPD/gvn_out.ll"
if grep -q "ret <vscale x 8 x i8> zeroinitializer" "$TMPD/gvn_out.ll"; then
  echo "FAIL [8/17]: GVN bug still present (second vtmv.v.t folded to zeroinitializer)" >&2
  exit 1
fi
grep -q "sub <vscale x 8 x i8>" "$TMPD/gvn_out.ll"
echo "PASS [8/17]: vtmv_gvn_bug.ll preserved by opt -passes=gvn (GVN bug fixed)"

# 9. Zvt Hazard Verifier catches mixed_vadd_zvt.ll
if "$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -riscv-verify-zvt-hazards      -filetype=asm "$EX_DIR/mixed_vadd_zvt.ll" -o /dev/null 2>"$TMPD/hazard.err"; then
  echo "FAIL [9/17]: expected RISCVZvtHazardVerifier to diagnose mixed_vadd_zvt.ll" >&2
  exit 1
fi
grep -q "Zvt hazard: vsetvli clobbered active Zvt region" "$TMPD/hazard.err"
echo "PASS [9/17]: RISCVZvtHazardVerifier caught mixed_vadd_zvt.ll clobbering vsetvli"

# 10. Pure-Zvt VSETVLI insertion (including isZvtZero & computeVLVTYPEChanges fix) + MachineScheduler
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs   -run-pass=riscv-insert-vsetvli "$EX_DIR/zvt-vsetvli.mir" -o "$TMPD/vsetvli.mir"
grep -q "PseudoSF_VSETTNTX0 killed \$x0, 528" "$TMPD/vsetvli.mir"
grep -q "PseudoVSETIVLI 4, 192" "$TMPD/vsetvli.mir"
grep -q "PseudoSF_VSETTNTX0 killed \$x0, 1536" "$TMPD/vsetvli.mir"
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs   -run-pass=machine-scheduler "$EX_DIR/zvt-sched.mir" -o /dev/null
echo "PASS [10/17]: zvt-vsetvli.mir (pure-Zvt VSETVLI + isZvtZero) & zvt-sched.mir MachineScheduler"

# 11. ELF .riscv.attributes inspection
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -filetype=obj   "$EX_DIR/gemm_int8_16x16.ll" -o "$TMPD/gemm.o"
"$BIN/llvm-readelf" -A "$TMPD/gemm.o" >"$TMPD/readelf.txt"
grep -q "zvtbase0p3" "$TMPD/readelf.txt"
echo "PASS [11/17]: llvm-readelf -A confirms zvtbase0p3 in ELF .riscv.attributes"

# 12. Clang Driver auto-derives Zvt features from -mcpu=coral-rv32 (no manual -march)
"$BIN/clang" --target=riscv32 -mcpu=coral-rv32 -c -x c /dev/null -### >"$TMPD/driver.txt" 2>&1
grep -q '"+zvtbase"' "$TMPD/driver.txt"
grep -q '"+zvt8e"' "$TMPD/driver.txt"
grep -q '"+zvti8i32mm"' "$TMPD/driver.txt"
echo "PASS [12/17]: clang --target=riscv32 -mcpu=coral-rv32 auto-enables Zvt extensions"

# 13. End-to-end C (<riscv_zvt.h>) -> ELF -> llvm-objdump -> llvm-readelf
"$BIN/clang" --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c   "$EX_DIR/gemm_zvt.c" -o "$TMPD/gemm_zvt.o"
"$BIN/llvm-objdump" -d --mcpu=coral-rv32 "$TMPD/gemm_zvt.o" >"$TMPD/gemm_zvt.dis"
grep -q "msetmtype" "$TMPD/gemm_zvt.dis"
grep -q "vtzero" "$TMPD/gemm_zvt.dis"
grep -q "vtmms.tvv" "$TMPD/gemm_zvt.dis"
grep -q "vtse32" "$TMPD/gemm_zvt.dis"
grep -q "vtdiscard" "$TMPD/gemm_zvt.dis"
"$BIN/llvm-readelf" -A "$TMPD/gemm_zvt.o" >"$TMPD/gemm_zvt.attr"
grep -q "zvtbase0p3" "$TMPD/gemm_zvt.attr"
echo "PASS [13/17]: examples/gemm_zvt.c (<riscv_zvt.h>) end-to-end C -> ELF -> objdump -> readelf"

# 14. Clang Sema rejects out-of-range tile immediate [0, 15], non-RVV arg, and mismatched vector types
cat << 'EOF' > "$TMPD/bad_zvt.c"
#include <riscv_zvt.h>
void bad(vint8m1_t a, vint8m1_t b, vint32m1_t wide, int x) {
  __riscv_zvt_vtzero(16);
  __riscv_zvt_vtmms_tvv(0, x, b);
  __riscv_zvt_vtmms_tvv(0, a, wide);
}
EOF
if "$BIN/clang" --target=riscv32 -mcpu=coral-rv32 -ffreestanding -fsyntax-only      "$TMPD/bad_zvt.c" > /dev/null 2>"$TMPD/sema.err"; then
  echo "FAIL [14/17]: expected Clang Sema to reject bad Zvt calls" >&2
  exit 1
fi
grep -q "outside the valid range \[0, 15\]" "$TMPD/sema.err"
grep -q "2nd argument must be a vector type" "$TMPD/sema.err"
grep -q "arguments are of different types" "$TMPD/sema.err"
echo "PASS [14/17]: Clang Sema catches out-of-range tile imm, scalar arg, and mismatched RVV types"

# 15. PseudoVTFMM_ALT_F8_TVV (SEW=8, TWiden=4 -> 1536) vs _F16_TVV (SEW=16, TWiden=2 -> 1032)
"$BIN/llc" -mtriple=riscv32 -mattr=+zve32f,+zvfh,+zvtbase,+zvtf8f32mm,+zvtf16f32mm   "$EX_DIR/vtfmm_alt.ll" -o "$TMPD/vtfmm_alt.s"
grep -q "vsetvli.*, 1536" "$TMPD/vtfmm_alt.s"
grep -q "vsetvli.*, 1032" "$TMPD/vtfmm_alt.s"
echo "PASS [15/17]: vtfmm_alt.ll distinguishes FP8 (1536) vs FP16 (1032) VSETVLI configs"

# 16. Predefined Clang Zvt macros (__riscv_zvt* == 3000) and installed <riscv_zvt.h>
"$BIN/clang" --target=riscv32 -mcpu=coral-rv32 -dM -E -x c /dev/null >"$TMPD/macros.txt"
grep -q "#define __riscv_zvtbase 3000" "$TMPD/macros.txt"
grep -q "#define __riscv_zvt8e 3000" "$TMPD/macros.txt"
grep -q "#define __riscv_zvti8i32mm 3000" "$TMPD/macros.txt"
RES="$("$BIN/clang" -print-resource-dir)"
test -f "$RES/include/riscv_zvt.h"
echo "PASS [16/17]: predefined __riscv_zvt* macros (3000) & installed <riscv_zvt.h> verified"

# 17. Clang target-feature gating rejects zvt64e builtin on coral-rv32
cat << 'EOF' > "$TMPD/bad_feat.c"
void bad_feat(const void *p) { __builtin_riscv_zvt_vtle64(0, p); }
EOF
if "$BIN/clang" --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -S      "$TMPD/bad_feat.c" -o /dev/null 2>"$TMPD/feat.err"; then
  echo "FAIL [17/17]: expected Clang CodeGen to reject zvt64e builtin on coral-rv32" >&2
  exit 1
fi
grep -q "needs target feature zvt64e" "$TMPD/feat.err"
echo "PASS [17/17]: Clang target-feature gating rejects zvt64e on coral-rv32"

echo "ALL 17/17 VERIFICATION CHECKS PASSED!"
