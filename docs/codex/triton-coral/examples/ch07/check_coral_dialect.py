"""Generate and compile the Coral compute dialect (coral.tile_mma) against the pinned SDK."""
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
        ("Ops.h", "-gen-op-decls", "-op-include-regex=coral\..*"),
        ("Ops.cpp", "-gen-op-defs", "-op-include-regex=coral\..*"),
    ):
        subprocess.run(
            [tools / "mlir-tblgen", *command, "-I", args.sdk / "include", "-I", HERE,
             HERE / "Coral.td", "-o", out / f"Coral{suffix}.inc"],
            check=True,
        )

    # 2. 用锁定 LLVM 24 SDK 的 clang++ 编译 Coral 方言 Verifier 与两阶段 Lowering。
    for src in ("Coral.cpp", "LowerCoralTile.cpp"):
        subprocess.run(
            [tools / "clang++", "-std=c++20", "-O1", "-fno-rtti",
             "-I", args.sdk / "include", "-I", out, "-I", HERE,
             "-c", HERE / src, "-o", out / f"{Path(src).stem}.o"],
            check=True,
        )
    print("PASS coral compute dialect and tile_mma lowering (TableGen + C++ objects)", flush=True)


if __name__ == "__main__":
    main()
