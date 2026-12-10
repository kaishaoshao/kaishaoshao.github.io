#!/usr/bin/env python3
"""Verify Ch09 RVV vector-accumulator & LMUL optimization assembly with locked LLVM 24."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split_functions(asm: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    cur = None
    for line in asm.splitlines():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
        elif cur is not None:
            s = line.strip()
            if s and not s.startswith(".") and not s.startswith("#"):
                funcs[cur].append(s)
    return funcs


def hot_loop_insns(asm: str, fn_name: str) -> list[str]:
    lines = asm.splitlines()
    in_fn = False
    loop_lines: list[str] = []
    in_loop = False
    for line in lines:
        if re.match(rf"^{re.escape(fn_name)}:", line):
            in_fn = True
            continue
        if in_fn and re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", line):
            break
        if not in_fn:
            continue
        if "# %for.body" in line:
            in_loop = True
            continue
        if in_loop:
            if line.strip().startswith(".LBB"):
                break
            s = line.strip()
            if s and not s.startswith(".") and not s.startswith("#"):
                loop_lines.append(s)
                if s.startswith("bltu"):
                    break
    return loop_lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdk",
        default=os.environ.get("CORAL_LLVM_ROOT")
        or os.environ.get("LLVM_SYSPATH")
        or str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
    )
    args = parser.parse_args()
    clang = str(Path(args.sdk).resolve() / "bin/clang")

    res = subprocess.run(
        [clang, "--target=riscv32-unknown-elf", "-march=rv32imf_zve32x_zvl128b",
         "-mabi=ilp32", "-O2", "-ffreestanding", "-S",
         str(HERE / "rvv_vec_acc_bench.c"), "-o", "-"],
        capture_output=True, text=True, check=True,
    )
    asm = res.stdout

    naive_loop = hot_loop_insns(asm, "sum_naive_m1")
    m2_loop = hot_loop_insns(asm, "sum_vec_acc_m2")
    m4_loop = hot_loop_insns(asm, "sum_vec_acc_m4")
    max_loop = hot_loop_insns(asm, "max_vec_acc_m2")

    assert any("vredsum.vs" in l for l in naive_loop), naive_loop
    assert not any("vredsum.vs" in l for l in m2_loop) and any("vadd.vv" in l for l in m2_loop), m2_loop
    assert not any("vredsum.vs" in l for l in m4_loop) and any("vadd.vv" in l for l in m4_loop), m4_loop
    assert not any("vredmax.vs" in l for l in max_loop) and any("vmax.vv" in l for l in max_loop), max_loop

    # Dynamic loop instructions for N=1024 (VLEN=128 -> m1: 4/iter=256, m2: 8/iter=128, m4: 16/iter=64)
    dyn_m1 = len(naive_loop) * 256
    dyn_m2 = len(m2_loop) * 128
    dyn_m4 = len(m4_loop) * 64
    assert dyn_m2 < dyn_m1 and dyn_m4 < dyn_m2

    print(
        f"PASS ch09 RVV opt (N=1024, VLEN=128): "
        f"m1_naive={len(naive_loop)}x256={dyn_m1} insns (256 vredsum) -> "
        f"m2_acc={len(m2_loop)}x128={dyn_m2} insns (1 vredsum, {(dyn_m2 - dyn_m1)/dyn_m1*100:.1f}%) -> "
        f"m4_acc={len(m4_loop)}x64={dyn_m4} insns (1 vredsum, {(dyn_m4 - dyn_m1)/dyn_m1*100:.1f}%); "
        f"max_m2_loop={len(max_loop)} insns (vmax.vv)"
    )


if __name__ == "__main__":
    main()
