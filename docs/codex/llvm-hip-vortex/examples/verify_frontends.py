#!/usr/bin/env python3
"""Verify real Clang 23 host + device HIP frontend parsing on examples/l07 & examples/l09.

Checks that every .hip example parses cleanly with our minimal examples/include/ headers
under both host mode (x86_64) and device mode (riscv64-unknown-elf, -fcuda-is-device),
catching MSVC __declspec leaks or __host__-only math calls immediately.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_device_sysroot_includes() -> list[str]:
    """Locate RV64 baremetal C/C++ headers (or fallback to system headers for syntax-only)."""
    flags: list[str] = []
    gcc_inc = Path("/home/kaikai/vortex-word/tools/riscv64-gnu-toolchain/riscv64-unknown-elf/include")
    libc64_inc = Path("/home/kaikai/vortex-word/tools/libc64/include")
    if (gcc_inc / "c++").is_dir():
        vers = sorted((gcc_inc / "c++").iterdir())
        if vers:
            v = vers[-1]
            flags += ["-isystem", str(v), "-isystem", str(v / "riscv64-unknown-elf")]
    if libc64_inc.is_dir():
        flags += ["-isystem", str(libc64_inc)]
    if gcc_inc.is_dir():
        flags += ["-isystem", str(gcc_inc)]
    return flags


def run_check(cmd: list[str], label: str) -> bool:
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        print(f"FAIL [{label}]:\n{res.stderr}", file=sys.stderr)
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clang", default="/home/kaikai/vortex-word/build/llvm/bin/clang++")
    args = ap.parse_args()

    hip_files = [
        ROOT / "examples/l07/vecadd_e2e.hip",
        *sorted((ROOT / "examples/l09").glob("*.hip")),
    ]
    inc_dir = str(ROOT / "examples/include")
    dev_sys_inc = find_device_sysroot_includes()
    clang_builtin_inc = str(Path(args.clang).resolve().parent.parent / "lib/clang")
    resource_inc: list[str] = []
    if Path(clang_builtin_inc).is_dir():
        vers = sorted(Path(clang_builtin_inc).iterdir())
        if vers:
            resource_inc = ["-internal-isystem", str(vers[-1] / "include")]

    ok_all = True
    for hip in hip_files:
        rel = hip.relative_to(ROOT)
        # 1) Host-side HIP Sema (x86_64)
        host_cmd = [
            args.clang,
            "-x", "hip",
            "--cuda-host-only",
            "-std=c++17",
            "-nogpuinc",
            "-nogpulib",
            "-Wall", "-Wextra",
            f"-I{inc_dir}",
            "-fsyntax-only",
            str(hip),
        ]
        if not run_check(host_cmd, f"host {rel}"):
            ok_all = False
            continue

        # 2) Device-side HIP Sema (riscv64-unknown-elf, -fcuda-is-device, NO -fdeclspec!)
        dev_cmd = [
            args.clang,
            "-cc1",
            "-triple", "riscv64-unknown-elf",
            "-target-cpu", "vortex",
            "-target-feature", "+m",
            "-target-feature", "+f",
            "-target-feature", "+d",
            "-target-feature", "+zicsr",
            "-target-feature", "+zifencei",
            "-target-feature", "+zicond",
            "-target-feature", "+xvortex",
            "-target-abi", "lp64d",
            "-x", "hip",
            "-fcuda-is-device",
            "-fhip-new-launch-api",
            "-std=c++17",
            "-Wall", "-Wextra", "-Werror",
            f"-I{inc_dir}",
            *resource_inc,
            *dev_sys_inc,
            "-fsyntax-only",
            str(hip),
        ]
        if not run_check(dev_cmd, f"device {rel}"):
            ok_all = False
            continue

        print(f"PASS host+device Clang 23 Sema: {rel}")

    if not ok_all:
        return 1
    print(f"PASS: all {len(hip_files)} HIP examples passed host + RV64 device Clang 23 Sema checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
