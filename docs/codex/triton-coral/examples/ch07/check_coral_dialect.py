"""Generate and compile the Coral compute dialect (coral.tile_mma) against the pinned SDK.

Verifies:
1. mlir-tblgen generates Coral{Dialect,Ops}.{h,cpp}.inc from Coral.td.
2. Coral.cpp and optimized LowerCoralTile.cpp compile cleanly with
   -std=c++20 -Wall -Wextra -Werror -isystem <sdk>/include.
3. matmul.c compiles cleanly in default library mode (no kernel_entry symbol conflict)
   and exports _mlir_ciface_coral_zvt_accumulate_i8; MatrixDescriptor.h passes RV32 _Static_assert.
"""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = args.sdk / "bin"

    # 1. 调用 mlir-tblgen 从 Coral.td 生成方言和 Op 的声明/实现头文件。
    for suffix, *command in (
        ("Dialect.h", "-gen-dialect-decls", "-dialect=coral"),
        ("Dialect.cpp", "-gen-dialect-defs", "-dialect=coral"),
        ("Ops.h", "-gen-op-decls", r"-op-include-regex=coral\..*"),
        ("Ops.cpp", "-gen-op-defs", r"-op-include-regex=coral\..*"),
    ):
        subprocess.run(
            [tools / "mlir-tblgen", *command, "-I", args.sdk / "include", "-I", HERE,
             HERE / "Coral.td", "-o", out / f"Coral{suffix}.inc"],
            check=True,
        )

    # 2. 用锁定 LLVM 24 SDK 的 clang++ 严格编译 Coral 方言 Verifier 与优化版 Lowering。
    for src in ("Coral.cpp", "LowerCoralTile.cpp"):
        subprocess.run(
            [tools / "clang++", "-std=c++20", "-O1", "-fno-rtti",
             "-Wall", "-Wextra", "-Werror",
             "-isystem", args.sdk / "include", "-isystem", out, "-I", HERE,
             "-c", HERE / src, "-o", out / f"{Path(src).stem}.o"],
            check=True,
        )

    # 3. 校验 matmul.c 默认库模式（不含 kernel_entry 冲突）与 MatrixDescriptor.h RV32 对齐。
    matmul_o = out / "matmul_lib.o"
    subprocess.run(
        [tools / "clang", "--target=riscv32-unknown-elf",
         "-march=rv32imf_zicsr_zve32f_zvl128b", "-mabi=ilp32", "-mno-relax",
         "-O2", "-ffreestanding", "-fno-stack-protector",
         "-I", HERE.parent / "ch04/device", "-I", HERE,
         "-c", HERE / "matmul.c", "-o", matmul_o],
        check=True,
    )
    syms = subprocess.check_output([tools / "llvm-nm", "--defined-only", matmul_o], text=True)
    assert "_mlir_ciface_coral_zvt_accumulate_i8" in syms, syms
    assert " kernel_entry\n" not in syms, f"unexpected kernel_entry in default matmul.c:\n{syms}"

    print("PASS coral compute dialect and tile_mma lowering (TableGen + C++ -Werror + matmul leaf)")


if __name__ == "__main__":
    main()
