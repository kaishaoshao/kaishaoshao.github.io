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
echo "PASS [1/11]: llc -mcpu=help recognizes coral-rv32"

# 2. MC encoding + disassembler roundtrip
"$BIN/llvm-mc" -triple=riscv32 -mcpu=coral-rv32 -show-encoding "$EX_DIR/zvt.s" >"$TMPD/zvt.enc"
"$BIN/llvm-mc" -triple=riscv32 -mcpu=coral-rv32 -filetype=obj "$EX_DIR/zvt.s" -o "$TMPD/zvt.o"
"$BIN/llvm-objdump" -d --mcpu=coral-rv32 "$TMPD/zvt.o" >"$TMPD/zvt.dis"
grep -q "vtmms.tvv" "$TMPD/zvt.dis"
echo "PASS [2/11]: zvt.s MC encoding + llvm-objdump roundtrip"

# 3. MC negative check (-mattr=-zvtbase)
if "$BIN/llvm-mc" -triple=riscv32 -mcpu=coral-rv32 -mattr=-zvtbase "$EX_DIR/zvt.s" > /dev/null 2>&1; then
  echo "FAIL [3/11]: expected -mattr=-zvtbase to reject Zvt instructions" >&2
  exit 1
fi
echo "PASS [3/11]: -mattr=-zvtbase correctly rejects Zvt instructions"

# 4. llvm-mca on mixed scalar + vsetvli + Zvt
"$BIN/llvm-mca" -mtriple=riscv32 -mcpu=coral-rv32 -iterations=100 "$EX_DIR/zvt-mixed.s" >"$TMPD/mca_mixed.txt"
grep -q "CoralUnitTileMMA" "$TMPD/mca_mixed.txt"
echo "PASS [4/11]: zvt-mixed.s llvm-mca scheduling report"

# 5. llvm-mca on full GEMM + RVV + FP32 epilogue
"$BIN/llvm-mca" -mtriple=riscv32 -mcpu=coral-rv32 -iterations=50 "$EX_DIR/gemm_epilogue.s" >"$TMPD/mca_epi.txt"
grep -q "CoralUnitFPALU" "$TMPD/mca_epi.txt"
grep -q "CoralUnitVMem" "$TMPD/mca_epi.txt"
grep -q "CoralUnitVALU" "$TMPD/mca_epi.txt"
echo "PASS [5/11]: gemm_epilogue.s llvm-mca (RV32IMF + Zve32x + Zvt)"

# 6. llvm-mca -timeline on double-buffered tile loop
"$BIN/llvm-mca" -mtriple=riscv32 -mcpu=coral-rv32 -iterations=10 \
  -timeline -timeline-max-iterations=2 "$EX_DIR/gemm_tile_loop.s" >"$TMPD/mca_tl.txt"
grep -q "Block RThroughput: 32.0" "$TMPD/mca_tl.txt"
echo "PASS [6/11]: gemm_tile_loop.s llvm-mca -timeline"

# 7. CodeGen + MachineVerifier on demo.ll & gemm_int8_16x16.ll
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -filetype=asm "$EX_DIR/demo.ll" -o "$TMPD/demo.s"
grep -q "vtmms.tvv" "$TMPD/demo.s"
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -filetype=asm "$EX_DIR/gemm_int8_16x16.ll" -o "$TMPD/gemm.s"
grep -q "vtdiscard" "$TMPD/gemm.s"
grep -q "zve32x1p0" "$TMPD/gemm.s"
if grep -q "zve32f" "$TMPD/gemm.s"; then
  echo "FAIL [7/11]: coral-rv32 unexpectedly pulled in zve32f" >&2
  exit 1
fi
echo "PASS [7/11]: demo.ll & gemm_int8_16x16.ll CodeGen + MachineVerifier + zve32x check"

# 8. GVN safety on vtmv_gvn_bug.ll (must preserve both vtmv.v.t calls after fix)
"$BIN/opt" -passes=gvn -S "$EX_DIR/vtmv_gvn_bug.ll" >"$TMPD/gvn_out.ll"
if grep -q "ret <vscale x 8 x i8> zeroinitializer" "$TMPD/gvn_out.ll"; then
  echo "FAIL [8/11]: GVN bug still present (second vtmv.v.t folded to zeroinitializer)" >&2
  exit 1
fi
grep -q "sub <vscale x 8 x i8>" "$TMPD/gvn_out.ll"
echo "PASS [8/11]: vtmv_gvn_bug.ll preserved by opt -passes=gvn (GVN bug fixed)"

# 9. Zvt Hazard Verifier catches mixed_vadd_zvt.ll
if "$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -riscv-verify-zvt-hazards \
     -filetype=asm "$EX_DIR/mixed_vadd_zvt.ll" -o /dev/null 2>"$TMPD/hazard.err"; then
  echo "FAIL [9/11]: expected RISCVZvtHazardVerifier to diagnose mixed_vadd_zvt.ll" >&2
  exit 1
fi
grep -q "Zvt hazard: vsetvli clobbered active Zvt region" "$TMPD/hazard.err"
echo "PASS [9/11]: RISCVZvtHazardVerifier caught mixed_vadd_zvt.ll clobbering vsetvli"

# 10. Clean MIR VSETVLI + HazardVerifier + MachineScheduler
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -riscv-verify-zvt-hazards -run-pass=riscv-insert-vsetvli,riscv-zvt-hazard \
  "$EX_DIR/zvt-vsetvli.mir" -o /dev/null
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -run-pass=machine-scheduler "$EX_DIR/zvt-sched.mir" -o /dev/null
echo "PASS [10/11]: zvt-vsetvli.mir & zvt-sched.mir pass VSETVLI, HazardVerifier, and MachineScheduler"

# 11. ELF .riscv.attributes inspection
"$BIN/llc" -mtriple=riscv32 -mcpu=coral-rv32 -filetype=obj \
  "$EX_DIR/gemm_int8_16x16.ll" -o "$TMPD/gemm.o"
"$BIN/llvm-readelf" -A "$TMPD/gemm.o" >"$TMPD/readelf.txt"
grep -q "zvtbase0p3" "$TMPD/readelf.txt"
echo "PASS [11/11]: llvm-readelf -A confirms zvtbase0p3 in ELF .riscv.attributes"

echo "ALL 11/11 VERIFICATION CHECKS PASSED!"
