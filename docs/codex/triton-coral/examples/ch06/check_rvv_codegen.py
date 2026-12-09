#!/usr/bin/env python3
"""Standalone RVV 1.0 codegen & MLIR RVVVectorizePipeline C++ verification.

Zero dependency on triton-coral repo state or RVV-capable QEMU:
1. Cross-compiles examples/ch06/collectives.c for rv32imf_zve32x_zvl128b and verifies
   real RVV 1.0 opcodes via llvm-objdump (vsetvli, vle32.v, vse32.v, vredsum.vs,
   vredmax.vs, vslideup.vx, vslidedown.vx).
2. Compiles examples/ch06/RVVVectorizePipeline.cpp against the locked LLVM 24 MLIR
   headers into a real object file (.o) to guarantee zero C++ bitrot.
3. Lowers a bounded Linalg add kernel through mlir-opt -> mlir-translate -> llc
   for rv32imf_zve32x_zvl128b and verifies RV32V assembly emission.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def run(cmd: list[str], *, input_text: str | None = None) -> str:
    res = subprocess.run(cmd, input=input_text, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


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
    clang = str(sdk / "bin/clang")
    clangxx = str(sdk / "bin/clang++")
    objdump = str(sdk / "bin/llvm-objdump")
    mlir_opt = str(sdk / "bin/mlir-opt")
    mlir_translate = str(sdk / "bin/mlir-translate")
    llc = str(sdk / "bin/llc")

    ctx = TemporaryDirectory(prefix="coral-ch06-rvv-") if not args.out else None
    work = Path(args.out).resolve() if args.out else Path(ctx.name)
    work.mkdir(parents=True, exist_ok=True)
    try:
        # 1. Cross-compile collectives.c for RV32IMF_Zve32x_Zvl128b and verify RVV opcodes
        coll_o = work / "collectives.o"
        run([
            clang, "--target=riscv32-unknown-elf",
            "-march=rv32imf_zve32x_zvl128b", "-mabi=ilp32", "-mno-relax",
            "-O2", "-ffreestanding", "-fno-stack-protector", "-I", str(HERE.parent / "ch04/device"),
            "-c", str(HERE / "collectives.c"), "-o", str(coll_o),
        ])
        dis = run([
            objdump, "-d", "--mattr=+m,+f,+zve32x,+zvl128b", str(coll_o),
        ])
        (work / "collectives.dis").write_text(dis, encoding="utf-8")
        required = ("vsetvli", "vle32.v", "vse32.v", "vredsum.vs",
                    "vredmax.vs", "vslideup.vx", "vslidedown.vx")
        counts = {op: len(re.findall(r"\b" + re.escape(op) + r"\b", dis)) for op in required}
        missing = [op for op, cnt in counts.items() if cnt == 0]
        if missing:
            raise AssertionError(f"Missing RVV opcodes in collectives.o: {missing}")

        # 2. Compile RVVVectorizePipeline.cpp against locked LLVM 24 MLIR headers
        pipe_o = work / "RVVVectorizePipeline.o"
        run([
            clangxx, "-std=c++17", "-O1", "-c",
            "-isystem", str(sdk / "include"),
            str(HERE / "RVVVectorizePipeline.cpp"),
            "-o", str(pipe_o),
        ])
        if pipe_o.stat().st_size == 0:
            raise AssertionError("RVVVectorizePipeline.o is empty")

        # 3. End-to-end MLIR vector -> LLVM IR -> RV32V assembly smoke check
        vec_mlir = """module attributes {
  llvm.target_triple = "riscv32-unknown-unknown-elf",
  llvm.data_layout = "e-m:e-p:32:32-i64:64-n32-S128",
  dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32 : i32>>
} {
  func.func @rvv_vec_add(%a: memref<16xf32>, %b: memref<16xf32>, %out: memref<16xf32>) {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    scf.for %i = %c0 to %c16 step %c4 {
      %va = vector.load %a[%i] : memref<16xf32>, vector<4xf32>
      %vb = vector.load %b[%i] : memref<16xf32>, vector<4xf32>
      %vc = arith.addf %va, %vb : vector<4xf32>
      vector.store %vc, %out[%i] : memref<16xf32>, vector<4xf32>
    }
    return
  }
}
"""
        lowered = run([
            mlir_opt,
            "--convert-scf-to-cf",
            "--expand-strided-metadata",
            "--convert-to-llvm",
            "--reconcile-unrealized-casts",
        ], input_text=vec_mlir)
        llir = run([mlir_translate, "--mlir-to-llvmir"], input_text=lowered)
        asm = run([
            llc, "-mtriple=riscv32-unknown-elf",
            "-mattr=+m,+f,+zve32f,+zvl128b", "-target-abi=ilp32", "-O2",
        ], input_text=llir)
        (work / "rvv_vec_add.s").write_text(asm, encoding="utf-8")
        for tok in ("vsetivli", "vle32.v", "vfadd.vv", "vse32.v"):
            if tok not in asm:
                raise AssertionError(f"Expected {tok!r} in RV32V vector add asm:\n{asm}")

        summary = ", ".join(f"{k}={v}" for k, v in counts.items())
        print(f"PASS ch06 RVV codegen: {summary}; RVVVectorizePipeline.o={pipe_o.stat().st_size}B; "
              f"MLIR->RV32V(vfadd.vv)=OK")
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    main()
