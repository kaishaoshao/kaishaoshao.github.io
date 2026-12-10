#!/usr/bin/env python3
"""One-command standalone verifier for the entire Triton-Coral tutorial (Ch01-Ch11).

Does NOT modify or depend on the user's hands-on `triton-coral` repository!
- `--host-only`: CI-safe host checks (docs links, 44 host unit tests, ABI v2 pack,
  FlagGems adapter, PyTorch 1-core/4-core backend, Ch09 DMA model, Ch11 overlap).
- Full mode (with `--sdk`, optional `--coralnpu` and `--qemu`): additionally runs
  Ch06 RVV codegen + RVVVectorizePipeline C++, Ch07 Coral dialect TableGen/C++,
  Ch08 libcoral_math.a ITCM + LIVE QEMU-RISCV32 Softmax/GELU/LayerNorm/RoPE,
  Ch08 26 portable leaves, Ch08 all 8 MLIR C++ optimization passes + FileCheck,
  Ch10 CoralMem/CoralRT TableGen/C++, and Ch11 firmware/queue verification.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

EXAMPLES = Path(__file__).resolve().parent


def run_step(name: str, cmd: list[str], cwd: Path, env: dict[str, str]) -> tuple[bool, str]:
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    lines = [l.strip() for l in (res.stdout + "\n" + res.stderr).splitlines() if l.strip()]
    tail = lines[-1] if lines else "(no output)"
    if res.returncode != 0:
        detail = "\n".join(lines[-20:])
        return False, f"{tail}\n{detail}"
    return True, tail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-only", action="store_true", help="Run only host checks (no LLVM SDK needed)")
    parser.add_argument(
        "--sdk",
        default=os.environ.get("CORAL_LLVM_ROOT")
        or os.environ.get("LLVM_SYSPATH")
        or str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
    )
    parser.add_argument(
        "--coralnpu",
        default=os.environ.get("CORALNPU_ROOT") or str(Path.home() / "work/coral/coralnpu"),
    )
    parser.add_argument("--qemu", default="/usr/bin/qemu-riscv32")
    args = parser.parse_args()

    py = sys.executable
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    steps: list[tuple[str, list[str], Path]] = [
        ("docs-check", [py, "-B", str(EXAMPLES / "check_docs.py")], EXAMPLES.parent),
        ("host-unittest", [py, "-B", "-m", "unittest", "discover", "-s", str(EXAMPLES), "-p", "test_suite.py"], EXAMPLES),
        ("ch02-pack", [py, "-B", str(EXAMPLES / "ch02/check_pack.py")], EXAMPLES / "ch02"),
        ("ch08-flaggems", [py, "-B", str(EXAMPLES / "ch08/flaggems_adapter.py")], EXAMPLES / "ch08"),
        ("ch08-costmodel", [py, "-B", str(EXAMPLES / "ch08/coral_costmodel.py")], EXAMPLES / "ch08"),
        ("ch08-torch", [py, "-B", str(EXAMPLES / "ch08/torch_coral_backend.py")], EXAMPLES / "ch08"),
        ("ch09-dma-model", [py, "-B", str(EXAMPLES / "ch09/check_dma_model.py")], EXAMPLES / "ch09"),
        ("ch11-overlap", [py, "-B", str(EXAMPLES / "ch11/analyze_overlap.py")], EXAMPLES / "ch11"),
    ]

    with TemporaryDirectory(prefix="coral-tutorial-verify-") as tmp:
        out = Path(tmp)
        if not args.host_only:
            sdk = Path(args.sdk).resolve()
            if not (sdk / "bin/clang").is_file():
                raise SystemExit(f"Locked LLVM SDK not found at {sdk} (pass --sdk or use --host-only)")
            env["CORAL_LLVM_ROOT"] = str(sdk)
            env["LLVM_SYSPATH"] = str(sdk)

            steps.extend([
                ("ch05-tts-dialect", [py, "-B", str(EXAMPLES / "ch05/check_tts_dialect.py"),
                              "--sdk", str(sdk), "--out", str(out / "ch05")], EXAMPLES / "ch05"),
                ("ch06-rvv", [py, "-B", str(EXAMPLES / "ch06/check_rvv_codegen.py"),
                              "--sdk", str(sdk), "--out", str(out / "ch06")], EXAMPLES / "ch06"),
                ("ch07-dialect", [py, "-B", str(EXAMPLES / "ch07/check_coral_dialect.py"),
                                  "--sdk", str(sdk), "--out", str(out / "ch07")], EXAMPLES / "ch07"),
                ("ch08-libm-qemu", [py, "-B", str(EXAMPLES / "ch08/check_coral_libm.py"),
                                    "--sdk", str(sdk), "--qemu", args.qemu, "--out", str(out / "ch08_libm")], EXAMPLES / "ch08"),
                ("ch08-leaves", [py, "-B", str(EXAMPLES / "ch08/check_workload_leaves.py"),
                                 "--sdk", str(sdk), "--out", str(out / "ch08_leaves")], EXAMPLES / "ch08"),
                ("ch08-8opts-lit", [py, "-B", str(EXAMPLES / "ch08/check_optimizations.py")], EXAMPLES / "ch08"),
                ("ch12-rvv-opt", [py, "-B", str(EXAMPLES / "ch12/check_ch12_rvv.py"),
                                   "--sdk", str(sdk)], EXAMPLES / "ch12"),
                ("ch10-dialects", [py, "-B", str(EXAMPLES / "ch10/check_dialects.py"),
                                   "--sdk", str(sdk), "--out", str(out / "ch10")], EXAMPLES / "ch10"),
            ])
            coralnpu = Path(args.coralnpu).resolve()
            if (coralnpu / "experiments/multicore/die/firmware/queue.c").is_file():
                steps.append(
                    ("ch11-firmware", [py, "-B", str(EXAMPLES / "ch11/check_firmware.py"),
                                       "--sdk", str(sdk), "--coralnpu", str(coralnpu),
                                       "--out", str(out / "ch11")], EXAMPLES / "ch11")
                )

        passed = 0
        failures: list[tuple[str, str]] = []
        for name, cmd, cwd in steps:
            ok, msg = run_step(name, cmd, cwd, env)
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}] {name:16s} | {msg.splitlines()[0][:110]}")
            if ok:
                passed += 1
            else:
                failures.append((name, msg))

        print(f"\nStandalone tutorial verification: {passed}/{len(steps)} passed.")
        if failures:
            for name, msg in failures:
                print(f"\n--- FAILURE: {name} ---\n{msg}")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
