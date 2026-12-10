#!/usr/bin/env python3
"""Verify the complete 6-Op TTS dialect, PtrAnalysis/MaskAnalysis, and StructuredToMemref
against the pinned LLVM 24 SDK (TableGen + C++20 -Wall -Wextra -Werror object compile)."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdk",
        default=os.environ.get("CORAL_LLVM_ROOT")
        or os.environ.get("LLVM_SYSPATH")
        or str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    sdk = Path(args.sdk).resolve()
    tblgen = str(sdk / "bin/mlir-tblgen")
    clangxx = str(sdk / "bin/clang++")
    inc = str(sdk / "include")

    ctx = TemporaryDirectory(prefix="coral-ch05-tts-") if not args.out else None
    work = Path(args.out).resolve() if args.out else Path(ctx.name)
    work.mkdir(parents=True, exist_ok=True)
    try:
        td = str(HERE / "TritonStructured.td")
        for flag, out_name in (
            ("-gen-dialect-decls", "TritonStructuredDialect.h.inc"),
            ("-gen-dialect-defs", "TritonStructuredDialect.cpp.inc"),
            ("-gen-op-decls", "TritonStructuredOps.h.inc"),
            ("-gen-op-defs", "TritonStructuredOps.cpp.inc"),
        ):
            run([tblgen, flag, "-dialect=tts", "-I", inc, "-I", str(HERE), td, "-o", str(work / out_name)])

        sources = (
            "TritonStructured.cpp",
            "PtrAnalysis.cpp",
            "StructuredToMemref.cpp",
            "StructuredBuilders.cpp",
            "StandardPipeline.cpp",
        )
        sizes = []
        for src in sources:
            obj = work / f"{Path(src).stem}.o"
            run([
                clangxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-c",
                "-I", str(HERE), "-isystem", str(work), "-isystem", inc,
                str(HERE / src), "-o", str(obj),
            ])
            sizes.append(f"{src}={obj.stat().st_size}B")

        print("PASS ch05 full 6-Op TTS dialect + PtrAnalysis + StructuredToMemref (-Werror): "
              + ", ".join(sizes))
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    main()
