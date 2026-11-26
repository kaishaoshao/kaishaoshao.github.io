#!/usr/bin/env bash
# Helper for Chapter 8 (L08.1): dump LLVM IR/MIR diffs, stop-before MIR repros, or opt-bisect.
set -euo pipefail

LLVM_BIN="${LLVM_BIN:-/home/kaikai/vortex-word/build/llvm/bin}"
LLC="$LLVM_BIN/llc"

usage() {
  cat <<'EOF'
Usage:
  debug_pipeline.sh diff       <input.ll> <func_name> [out.diff]
  debug_pipeline.sh mir        <input.ll> <pass_name> <out.mir>
  debug_pipeline.sh run-pass   <input.mir> <pass_list>
  debug_pipeline.sh bisect-cnt <input.ll>
EOF
  exit 2
}

[[ $# -ge 2 ]] || usage
MODE="$1"
shift

case "$MODE" in
  diff)
    [[ $# -ge 2 ]] || usage
    IN_LL="$1"
    FUNC="$2"
    OUT_DIFF="${3:-pipeline.diff}"
    "$LLC" -mtriple=riscv64 -mcpu=vortex -O2 \
      -print-changed=diff \
      -filter-print-funcs="$FUNC" \
      -verify-machineinstrs \
      "$IN_LL" -o /dev/null 2> "$OUT_DIFF"
    echo "Wrote pass diff for '$FUNC' to $OUT_DIFF"
    ;;
  mir)
    [[ $# -ge 3 ]] || usage
    IN_LL="$1"
    PASS="$2"
    OUT_MIR="$3"
    "$LLC" -mtriple=riscv64 -mcpu=vortex -O2 \
      -stop-before="$PASS" \
      -verify-machineinstrs \
      "$IN_LL" -o "$OUT_MIR"
    echo "Extracted MIR before '$PASS' to $OUT_MIR"
    ;;
  run-pass)
    [[ $# -ge 2 ]] || usage
    IN_MIR="$1"
    PASSES="$2"
    "$LLC" -mtriple=riscv64 -mcpu=vortex \
      -run-pass="$PASSES" \
      -verify-machineinstrs \
      "$IN_MIR" -o -
    ;;
  bisect-cnt)
    IN_LL="$1"
    "$LLC" -mtriple=riscv64 -mcpu=vortex -O2 \
      -opt-bisect-limit=-1 "$IN_LL" -o /dev/null 2>&1 | tail -n 25
    ;;
  *)
    usage
    ;;
esac
