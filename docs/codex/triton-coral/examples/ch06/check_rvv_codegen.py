#!/usr/bin/env python3
"""Standalone RVV 1.0 (Zve32f) codegen & MLIR pipeline verification for Ch06.

Zero dependency on triton-coral repo state or RVV-capable QEMU:
1. Cross-compiles examples/ch06/collectives.c for rv32imf_zicsr_zve32f_zvl128b
   (without CORAL_STANDALONE_FIXTURE), verifies it links cleanly alongside a stub
   entry.o defining kernel_entry() (no duplicate symbol conflict!), and asserts
   all 18 real RVV 1.0 opcodes via llvm-objdump.
2. Compiles BOTH examples/ch06/RVVVectorizePipeline.cpp and
   examples/ch06/CoralReduceToRvvPass.cpp against locked LLVM 24 MLIR headers
   with -std=c++20 -Wall -Wextra -Werror into real object files (.o).
3. Lowers a 16-element vector<4xf32> add and a 1D vector.reduction (matching
   CoralReduceToRvvPass output) via unified 32-bit index lowering -> LLVM IR ->
   RV32V assembly (zve32f) and checks for ZERO unrealized_conversion_cast ops.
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
    lld = str(sdk / "bin/ld.lld")
    objdump = str(sdk / "bin/llvm-objdump")
    mlir_opt = str(sdk / "bin/mlir-opt")
    mlir_translate = str(sdk / "bin/mlir-translate")
    llc = str(sdk / "bin/llc")

    ctx = TemporaryDirectory(prefix="coral-ch06-rvv-") if not args.out else None
    work = Path(args.out).resolve() if args.out else Path(ctx.name)
    work.mkdir(parents=True, exist_ok=True)
    try:
        # 1. Cross-compile collectives.c as a link-safe leaf library for Zve32f
        coll_o = work / "collectives.o"
        run([
            clang, "--target=riscv32-unknown-elf",
            "-march=rv32imf_zicsr_zve32f_zvl128b", "-mabi=ilp32", "-mno-relax",
            "-O2", "-ffreestanding", "-fno-stack-protector",
            "-c", str(HERE / "collectives.c"), "-o", str(coll_o),
        ])

        # Verify no duplicate symbol when linked with entry.o defining kernel_entry()
        entry_c = work / "entry_stub.c"
        entry_c.write_text(
            "#include <stdint.h>\n"
            "extern int32_t coral_rvv_reduce_sum_i32(const int32_t *, uint32_t);\n"
            "void kernel_entry(const void *p) { (void)coral_rvv_reduce_sum_i32(p, 4); }\n",
            encoding="utf-8",
        )
        entry_o = work / "entry_stub.o"
        run([
            clang, "--target=riscv32-unknown-elf",
            "-march=rv32imf_zicsr_zve32f_zvl128b", "-mabi=ilp32", "-mno-relax",
            "-O2", "-ffreestanding", "-c", str(entry_c), "-o", str(entry_o),
        ])
        run([
            lld, "-m", "elf32lriscv", "-static", "--no-relax", "-e", "kernel_entry",
            str(entry_o), str(coll_o), "-o", str(work / "link_check.elf"),
        ])

        dis = run([
            objdump, "-d", "--mattr=+m,+f,+zve32f,+zvl128b", str(coll_o),
        ])
        (work / "collectives.dis").write_text(dis, encoding="utf-8")
        required = (
            "vsetvli", "vle32.v", "vse32.v",
            "vredsum.vs", "vredmax.vs", "vredmin.vs", "vredmaxu.vs", "vredminu.vs",
            "vredand.vs", "vredor.vs", "vredxor.vs",
            "vfredosum.vs", "vfredmax.vs", "vfredmin.vs",
            "vmseq.vx", "vfirst.m",
            "vslideup.vx", "vslidedown.vx",
        )
        counts = {op: len(re.findall(r"\b" + re.escape(op) + r"\b", dis)) for op in required}
        missing = [op for op, cnt in counts.items() if cnt == 0]
        if missing:
            raise AssertionError(f"Missing RVV opcodes in collectives.o: {missing}")

        # 2. Compile BOTH C++ pass files against locked LLVM 24 MLIR headers
        obj_sizes = {}
        for cpp_name in ("RVVVectorizePipeline.cpp", "CoralReduceToRvvPass.cpp"):
            obj = work / f"{Path(cpp_name).stem}.o"
            run([
                clangxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-c",
                "-isystem", str(sdk / "include"),
                str(HERE / cpp_name),
                "-o", str(obj),
            ])
            if obj.stat().st_size == 0:
                raise AssertionError(f"{obj.name} is empty")
            obj_sizes[obj.name] = obj.stat().st_size

        # 3a. End-to-end MLIR vector<4xf32> add -> LLVM IR -> RV32V (zve32f)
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
        if "unrealized_conversion_cast" in lowered:
            raise AssertionError(f"Leftover unrealized_conversion_cast in vec_add:\n{lowered}")
        llir = run([mlir_translate, "--mlir-to-llvmir"], input_text=lowered)
        asm = run([
            llc, "-mtriple=riscv32-unknown-elf",
            "-mattr=+m,+f,+zve32f,+zvl128b", "-target-abi=ilp32", "-O2",
        ], input_text=llir)
        (work / "rvv_vec_add.s").write_text(asm, encoding="utf-8")
        for tok in ("vsetivli", "vle32.v", "vfadd.vv", "vse32.v"):
            if tok not in asm:
                raise AssertionError(f"Expected {tok!r} in RV32V vector add asm:\n{asm}")

        # 3b. End-to-end vector.reduction (i32 sum & f32 ordered sum) -> RV32V (zve32f)
        red_mlir = """module attributes {
  llvm.target_triple = "riscv32-unknown-unknown-elf",
  llvm.data_layout = "e-m:e-p:32:32-i64:64-n32-S128",
  dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32 : i32>>
} {
  func.func @red_sum_i32(%v: vector<8xi32>) -> i32 {
    %r = vector.reduction <add>, %v : vector<8xi32> into i32
    return %r : i32
  }
  func.func @red_sum_f32(%v: vector<8xf32>) -> f32 {
    %r = vector.reduction <add>, %v : vector<8xf32> into f32
    return %r : f32
  }
}
"""
        red_lowered = run([
            mlir_opt,
            "--convert-vector-to-llvm=reassociate-fp-reductions=false force-32bit-vector-indices=true",
            "--convert-func-to-llvm=index-bitwidth=32",
            "--reconcile-unrealized-casts",
        ], input_text=red_mlir)
        if "unrealized_conversion_cast" in red_lowered:
            raise AssertionError(f"Leftover unrealized_conversion_cast in red_mlir:\n{red_lowered}")
        red_llir = run([mlir_translate, "--mlir-to-llvmir"], input_text=red_lowered)
        red_asm = run([
            llc, "-mtriple=riscv32-unknown-elf",
            "-mattr=+m,+f,+zve32f,+zvl128b", "-target-abi=ilp32", "-O2",
        ], input_text=red_llir)
        (work / "rvv_reduce.s").write_text(red_asm, encoding="utf-8")
        for tok in ("vredsum.vs", "vfredosum.vs"):
            if tok not in red_asm:
                raise AssertionError(f"Expected {tok!r} in RV32V reduce asm:\n{red_asm}")

        summary = ", ".join(f"{k}={v}" for k, v in counts.items())
        objs = ", ".join(f"{k}={v}B" for k, v in obj_sizes.items())
        print(
            f"PASS ch06 RVV codegen ({len(required)} opcodes, entry.o link OK): "
            f"{summary}; {objs}; MLIR->RV32V(vfadd.vv,vredsum.vs,vfredosum.vs)=OK"
        )
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    main()
