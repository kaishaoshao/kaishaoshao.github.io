#!/usr/bin/env python3
"""Live bare-metal RV32 ABI v2 ELF smoke test on Coral single-core Verilator RTL (coral-rvv-sim)."""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rtl_transport

START_S = r"""
.section .text.start, "ax"
.global _start
_start:
  la sp, __stack_top
  li t0, 0x6000
  csrs mstatus, t0
  call coral_entry
  .word 0x08000073
1:
  j 1b
"""

LINK_LD = r"""
MEMORY {
  ITCM (rx)  : ORIGIN = 0x00000000, LENGTH = 8K
  DTCM (rwx) : ORIGIN = 0x00010000, LENGTH = 32K
}
SECTIONS {
  .text : {
    KEEP(*(.text.start))
    *(.text .text.*)
    . = ALIGN(256);
  } > ITCM
  .rodata : { *(.rodata .rodata.*) } > DTCM
  .data : AT(ADDR(.data)) { *(.data .data.*) } > DTCM
  .bss (NOLOAD) : { *(.bss .bss.* COMMON) } > DTCM
  __stack_top = ORIGIN(DTCM) + LENGTH(DTCM);
}
"""

KERNEL_C = r"""
#include <stdint.h>

#include <stddef.h>

typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t bindings[3], scalars[4], done;
} NcKernelArgs;

_Static_assert(sizeof(NcKernelArgs) == 68, "expected v2 frame size");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "unexpected bindings offset");
_Static_assert(offsetof(NcKernelArgs, scalars) == 48, "unexpected scalars offset");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "unexpected done offset");

void coral_entry(void) {
  const volatile NcKernelArgs *args = (const volatile NcKernelArgs *)0x00010000u;
  const int32_t *a = (const int32_t *)(uintptr_t)args->bindings[0];
  const int32_t *b = (const int32_t *)(uintptr_t)args->bindings[1];
  int32_t *out = (int32_t *)(uintptr_t)args->bindings[2];
  uint32_t n = args->scalars[0];
  for (uint32_t i = 0; i < n; ++i) {
    out[i] = a[i] + b[i];
  }
  __asm__ volatile("fence rw, rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdk",
        default=os.environ.get("CORAL_LLVM_ROOT")
        or str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
    )
    parser.add_argument(
        "--rtl-sim",
        default=os.environ.get("CORAL_RTL_SIM")
        or str(Path.home() / "work/coral/coralnpu/out/coral-sim/bin/coral-rvv-sim"),
    )
    args = parser.parse_args()
    sdk = Path(args.sdk).resolve()
    sim = Path(args.rtl_sim).resolve()
    if not sim.is_file():
        raise SystemExit(f"coral-rvv-sim not found at {sim}")

    with TemporaryDirectory(prefix="coral-rtl-smoke-") as tmp:
        work = Path(tmp)
        (work / "start.S").write_text(START_S, encoding="utf-8")
        (work / "link.ld").write_text(LINK_LD, encoding="utf-8")
        (work / "kernel.c").write_text(KERNEL_C, encoding="utf-8")

        clang = str(sdk / "bin/clang")
        lld = str(sdk / "bin/ld.lld")
        cflags = ["--target=riscv32-unknown-elf", "-march=rv32imf_zicsr", "-mabi=ilp32",
                  "-O2", "-ffreestanding", "-fno-builtin", "-fno-stack-protector", "-mno-relax"]
        subprocess.run([clang, *cflags, "-c", str(work / "start.S"), "-o", str(work / "start.o")], check=True)
        subprocess.run([clang, *cflags, "-c", str(work / "kernel.c"), "-o", str(work / "kernel.o")], check=True)
        subprocess.run([
            lld, "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
            "-T", str(work / "link.ld"),
            str(work / "start.o"), str(work / "kernel.o"),
            "-o", str(work / "base.elf"),
        ], check=True)

        a_vals = [17, 100, -5, 0]
        b_vals = [25, 23, 9, 7]
        expected = [x + y for x, y in zip(a_vals, b_vals)]

        base = rtl_transport.DTCM_IO_BASE
        a_addr = base
        b_addr = base + 16
        out_addr = base + 32
        payload = struct.pack("<4i4i4i", *a_vals, *b_vals, 0, 0, 0, 0)

        res = rtl_transport.run_abi_v2_elf(
            (work / "base.elf").read_bytes(),
            bindings=[a_addr, b_addr, out_addr],
            scalars=[4],
            io_payload=payload,
            io_base=base,
            sim=sim,
        )
        got = list(res.read_struct(out_addr, "<4i"))
        assert res.done == 1, f"Expected DONE=1, got {res.done}"
        assert got == expected, f"Expected {expected}, got {got}"
        assert res.core_cycles > 0 and res.retired_instructions > 0

        print(
            f"PASS ch04 live RTL smoke (coral-rvv-sim): out={got}, done={res.done}, "
            f"core_cycles={res.core_cycles}, retired={res.retired_instructions}"
        )


if __name__ == "__main__":
    main()
