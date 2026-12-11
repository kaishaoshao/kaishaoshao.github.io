#!/usr/bin/env python3
"""Compile-check standalone LLVM 24 C++ tutorial files across Ch05, Ch06, and Ch08."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent

STANDALONE_CPPS = [
    ("ch05/StandardPipeline.cpp", []),
    ("ch05/StructuredBuilders.cpp", []),
    ("ch06/CoralReduceToRvvPass.cpp", []),
    ("ch06/RVVVectorizePipeline.cpp", []),
    ("ch08/PortableWorkloadCalls.cpp", []),
    ("ch08/passes/CoralOptPasses.h", ["-x", "c++"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdk",
        default=os.environ.get("CORAL_LLVM_ROOT")
        or os.environ.get("LLVM_SYSPATH")
        or str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
    )
    args = parser.parse_args()
    sdk = Path(args.sdk).resolve()
    clangxx = sdk / "bin/clang++"
    if not clangxx.is_file():
        raise SystemExit(f"clang++ not found under {sdk}")

    checked = []
    for rel, extra_flags in STANDALONE_CPPS:
        src = EXAMPLES / rel
        cmd = [
            str(clangxx),
            *extra_flags,
            "-std=c++20",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-isystem",
            str(sdk / "include"),
            "-I",
            str(src.parent),
            str(src),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"FAIL {rel}:\n{res.stderr}")
        checked.append(rel)

    print(
        f"PASS extra standalone C++ (-Wall -Wextra -Werror): {len(checked)} files "
        f"({', '.join(Path(r).name for r in checked)})"
    )


if __name__ == "__main__":
    main()
