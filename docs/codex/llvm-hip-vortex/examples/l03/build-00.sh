#!/usr/bin/env bash
set -euo pipefail

ROOT=${VORTEX_WORD_ROOT:-/home/kaikai/vortex-word}
OPT_LEVEL=${L03_OPT:--O2}
LLVM_BIN="$ROOT/build/llvm/bin"
VORTEX_HOME="$ROOT/vortex"
REF_TOOLS="$ROOT/tools/llvm-vortex/bin"
BASELINE="$ROOT/vortex/build64"
TOOLS="$ROOT/tools"

# 1. 新 Clang 编译 store42.hip 为 LLVM IR
"$LLVM_BIN/clang" -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-feature +zicsr -target-feature +zifencei -target-feature +zicond -target-feature +xvortex \
  -target-abi lp64d -x hip -fcuda-is-device -emit-llvm "$OPT_LEVEL" \
  store42.hip -o ./store42.ll

# 2. 新 LLVM 将 store42.ll 编译为对象文件
"$LLVM_BIN/llc" -mtriple=riscv64 -mcpu=vortex -target-abi=lp64d \
  -filetype=obj ./store42.ll -o ./store42.o

# 3. 编译 Native Wrapper
"$LLVM_BIN/clang++" --target=riscv64-unknown-elf -mcpu=vortex -mabi=lp64d \
  "$OPT_LEVEL" -c kernel_wrapper.cpp -o ./kernel_wrapper.o

# 4. 链接为 Vortex 可执行 ELF（复用参考 startup 与设备库；注：参考链接行含 A）
"$REF_TOOLS/clang++" --target=riscv64-unknown-elf -march=rv64imafd -mabi=lp64d \
  -mcmodel=medany -nostartfiles -nostdlib \
  -Wl,-Bstatic,--gc-sections,-T,"$VORTEX_HOME/sw/kernel/scripts/link64.ld",--defsym=STARTUP_ADDR=0x180000000 \
  "$BASELINE/sw/kernel/vx_start.S.2.o" ./kernel_wrapper.o ./store42.o \
  -L "$BASELINE/sw/kernel" -lvortex2 \
  -L "$TOOLS/libc64/lib" -lm -lc \
  "$TOOLS/libcrt64/lib/baremetal/libclang_rt.builtins-riscv64.a" \
  -o ./kernel.elf

# 5. 提取入口表并打包为 .vxbin
OBJCOPY="$REF_TOOLS/llvm-objcopy" python3 "$VORTEX_HOME/sw/kernel/scripts/vxbin.py" \
  ./kernel.elf ./kernel.vxbin

python3 "$ROOT/scripts/inspect-kernel.py" ./kernel.vxbin
