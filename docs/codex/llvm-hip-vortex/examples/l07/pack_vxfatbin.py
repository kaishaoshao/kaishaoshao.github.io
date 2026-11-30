#!/usr/bin/env python3
"""Pack a device ELF (or prebuilt .vxbin + .vortex_kargs) into a VXFATBIN container (L07.1).

Pipeline for VortexHIPToolChain::buildLinker():
  1) Extract .vortex_kargs from kernel.elf via llvm-objcopy --dump-section (if present).
  2) Strip .vortex_kargs from a temporary stripped ELF so metadata never bloats device RAM.
  3) Invoke vortex/sw/kernel/scripts/vxbin.py on the stripped ELF -> kernel.vxbin.
  4) Emit VXFATBIN binary container matching examples/include/vortex_fatbin_format.h,
     ready to be fed into host Clang via `-fcuda-include-gpubinary`.
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FATBIN_MAGIC = b"VXFATBIN"
CONTAINER_VERSION = 1
HEADER_FMT = "<8sIIQQQQ"  # magic[8], version, flags, vxbin_off, vxbin_sz, kargs_off, kargs_sz
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def build_container(vxbin_bytes: bytes, kargs_bytes: bytes) -> bytes:
    vxbin_off = HEADER_SIZE
    vxbin_sz = len(vxbin_bytes)
    # 8-byte align kargs section
    pad = (8 - ((vxbin_off + vxbin_sz) % 8)) % 8
    kargs_off = vxbin_off + vxbin_sz + pad
    kargs_sz = len(kargs_bytes)
    header = struct.pack(
        HEADER_FMT,
        FATBIN_MAGIC,
        CONTAINER_VERSION,
        0,
        vxbin_off,
        vxbin_sz,
        kargs_off,
        kargs_sz,
    )
    return header + vxbin_bytes + (b"\x00" * pad) + kargs_bytes


def pack_from_elf(
    elf_path: Path,
    vxbin_py: Path,
    objcopy: Path,
    out_path: Path,
) -> None:
    with tempfile.TemporaryDirectory(prefix="vxfatbin-") as tmp:
        tmp_dir = Path(tmp)
        kargs_file = tmp_dir / "kargs.bin"
        stripped_elf = tmp_dir / "stripped.elf"
        vxbin_file = tmp_dir / "kernel.vxbin"

        # 1) Try dumping .vortex_kargs (kernels without metadata still pack cleanly with kargs_sz=0)
        dump = subprocess.run(
            [str(objcopy), f"--dump-section=.vortex_kargs={kargs_file}", str(elf_path)],
            capture_output=True,
            text=True,
        )
        kargs_bytes = kargs_file.read_bytes() if (dump.returncode == 0 and kargs_file.is_file()) else b""

        # 2) Strip .vortex_kargs so vxbin.py never maps host-only metadata into device VMA
        subprocess.run(
            [str(objcopy), "--remove-section=.vortex_kargs", str(elf_path), str(stripped_elf)],
            check=True,
        )

        # 3) Run Vortex official vxbin.py packager
        env = dict(os.environ)
        env["OBJCOPY"] = str(objcopy)
        subprocess.run(
            [sys.executable, str(vxbin_py), str(stripped_elf), str(vxbin_file)],
            env=env,
            check=True,
        )

        # 4) Write VXFATBIN container
        out_path.write_bytes(build_container(vxbin_file.read_bytes(), kargs_bytes))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .vxfatbin file")
    ap.add_argument("--elf", type=Path, help="Input device kernel.elf")
    ap.add_argument(
        "--vxbin-py",
        type=Path,
        default=Path("/home/kaikai/vortex-word/vortex/sw/kernel/scripts/vxbin.py"),
    )
    ap.add_argument(
        "--objcopy",
        type=Path,
        default=Path("/home/kaikai/vortex-word/build/llvm/bin/llvm-objcopy"),
    )
    ap.add_argument("--vxbin", type=Path, help="Direct mode: prebuilt .vxbin file")
    ap.add_argument("--kargs", type=Path, help="Direct mode: prebuilt VXKARGS blob")
    args = ap.parse_args()

    if args.elf:
        pack_from_elf(args.elf, args.vxbin_py, args.objcopy, args.output)
    elif args.vxbin:
        vx_bytes = args.vxbin.read_bytes()
        ka_bytes = args.kargs.read_bytes() if args.kargs else b""
        args.output.write_bytes(build_container(vx_bytes, ka_bytes))
    else:
        ap.error("provide either --elf or --vxbin")

    print(f"OK: wrote VXFATBIN container {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
