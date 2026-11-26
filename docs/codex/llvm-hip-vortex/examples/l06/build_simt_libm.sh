#!/usr/bin/env bash
# Companion script for L06.4: cross-compile a SIMT-safe device libm_vortex.a
# using our -mcpu=vortex (+xvortex) Clang 23 toolchain so internal branches in
# expf/sinf/cosf/logf/tanhf receive vx_split/vx_join (or branchless Zicond).
set -euo pipefail

LLVM_BIN="${LLVM_BIN:-/home/kaikai/vortex-word/build/llvm/bin}"
CLANG="$LLVM_BIN/clang"
LLVM_AR="$LLVM_BIN/llvm-ar"
LLVM_READELF="$LLVM_BIN/llvm-readelf"
LLVM_OBJDUMP="$LLVM_BIN/llvm-objdump"

if [[ $# -lt 2 ]]; then
  cat <<'EOF'
Usage: build_simt_libm.sh <math_src_dir> <out_dir>

Example (<math_src_dir> containing musl/newlib C math sources & include/):
  ./build_simt_libm.sh /path/to/musl/src/math /tmp/libm-vortex
EOF
  exit 2
fi

MATH_SRC="$1"
OUT_DIR="$2"
OBJ_DIR="$OUT_DIR/objs"
mkdir -p "$OBJ_DIR"

COMMON_FLAGS=(
  --target=riscv64-unknown-elf
  -mcpu=vortex
  -mabi=lp64d
  -mcmodel=medany
  -O2
  -fno-math-errno
  -fno-trapping-math
  -ffunction-sections
  -fdata-sections
  -mllvm -disable-loop-idiom-all
)

if [[ -d "$MATH_SRC/include" ]]; then
  COMMON_FLAGS+=(-I"$MATH_SRC/include")
fi

# Compile single-precision core transcendentals commonly needed by HIP kernels
CORE_SRCS=(
  expf.c exp2f.c logf.c log2f.c powf.c
  sinf.c cosf.c tanhf.c fabsf.c floorf.c ceilf.c rintf.c
)

built=0
for name in "${CORE_SRCS[@]}"; do
  src="$MATH_SRC/$name"
  if [[ -f "$src" ]]; then
    "$CLANG" "${COMMON_FLAGS[@]}" -c "$src" -o "$OBJ_DIR/${name%.c}.o"
    built=$((built + 1))
  fi
done

if [[ "$built" -eq 0 ]]; then
  echo "ERROR: none of the expected math .c files found in $MATH_SRC" >&2
  exit 1
fi

ARCHIVE="$OUT_DIR/libm_vortex.a"
rm -f "$ARCHIVE"
"$LLVM_AR" rcs "$ARCHIVE" "$OBJ_DIR"/*.o
echo "Built $ARCHIVE ($built translation units)"

echo "=== Verify RV64 + xvortex1p0 attributes ==="
"$LLVM_READELF" -A "$ARCHIVE" | head -n 25

echo "=== Verify SIMT branch protection inside expf (if present) ==="
"$LLVM_OBJDUMP" -d "$ARCHIVE" | grep -E '<expf>:|vx_split|vx_join|czero' | head -n 30 || true
