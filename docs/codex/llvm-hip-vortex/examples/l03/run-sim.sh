#!/usr/bin/env bash
set -euo pipefail

ROOT=${VORTEX_WORD_ROOT:-/home/kaikai/vortex-word}
BASELINE="$ROOT/vortex/build64"
RT_LIB="$BASELINE/sw/runtime"
SIMX_LIB="$BASELINE/sw/runtime/simx"
VORTEX_INC="$ROOT/vortex/sw/runtime/include"

bash ./build-00.sh

g++ -O2 -I"$VORTEX_INC" -I"$BASELINE/sw" host_store42.cpp \
  -L"$RT_LIB" -L"$SIMX_LIB" -lvortex -Wl,-rpath,"$RT_LIB:$SIMX_LIB" \
  -o ./host_store42

VORTEX_DRIVER=simx ./host_store42
