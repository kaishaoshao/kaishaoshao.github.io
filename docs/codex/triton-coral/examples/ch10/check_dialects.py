"""Generate and compile both control dialects against the pinned SDK."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
MEM = HERE.parent / "ch09"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-opt", type=Path, help="triton-opt with both dialects registered")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = args.sdk / "bin"

    for base, directory, dialect in (("CoralRT", HERE, "coral_rt"), ("CoralMem", MEM, "coral_mem")):
        flags = [
            ("Dialect.h", "-gen-dialect-decls", "-dialect=" + dialect),
            ("Dialect.cpp", "-gen-dialect-defs", "-dialect=" + dialect),
            ("Ops.h", "-gen-op-decls", "-op-include-regex=" + dialect + r"\..*"),
            ("Ops.cpp", "-gen-op-defs", "-op-include-regex=" + dialect + r"\..*"),
        ]
        if base == "CoralRT":
            flags += [("Types.h", "-gen-typedef-decls", "-typedefs-dialect=coral_rt"),
                      ("Types.cpp", "-gen-typedef-defs", "-typedefs-dialect=coral_rt")]
        for suffix, *command in flags:
            subprocess.run([tools / "mlir-tblgen", *command, "-I", args.sdk / "include", "-I", HERE,
                            directory / (base + ".td"), "-o", out / (base + suffix + ".inc")],
                           check=True)
        subprocess.run([tools / "clang++", "-std=c++20", "-O1", "-fno-rtti", "-I", args.sdk / "include",
                        "-I", out, "-I", HERE, "-c", directory / (base + ".cpp"),
                        "-o", out / (base + ".o")], check=True)
    for cpp_path in (HERE / "LowerControlPlan.cpp", MEM / "EmitTieredDmaPlan.cpp", HERE / "LowerMulticorePlan.cpp"):
        subprocess.run([tools / "clang++", "-std=c++20", "-O1", "-fno-rtti", "-Wall", "-Wextra", "-Werror",
                        "-isystem", args.sdk / "include", "-isystem", out, "-I", MEM, "-I", HERE,
                        "-c", cpp_path, "-o", out / (cpp_path.stem + ".o")], check=True)
    print("PASS control dialects, tiered DMA emitter, and serial/multicore lowering (TableGen and C++ objects)", flush=True)
    if args.verify_opt:
        subprocess.run([args.verify_opt, HERE / "control-plan.mlir",
                        "--verify-diagnostics", "--split-input-file", "-o", "/dev/null"], check=True)
        print("PASS control-plan.mlir verifier cases")


if __name__ == "__main__":
    main()
