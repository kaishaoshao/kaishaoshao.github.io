#!/usr/bin/env python3
"""One-command standalone verifier for the entire Triton-Coral tutorial (Ch01-Ch12).

Does NOT modify or depend on the user's hands-on `triton-coral` repository!
- `--host-only`: zero-toolchain host checks (74 docs links/anchors, 44 host unit tests,
  ABI v2 pack, Ch04 runtime host check, FlagGems adapter, Roofline costmodel,
  PyTorch 1-core/4-core backend, Ch10 DMA model, Ch12 overlap).
- Full mode (with `--sdk`, optional `--coralnpu`, `--qemu`, `--rtl-sim`): additionally runs
  Ch05 6-Op tts dialect + extra Ch05/06/08 standalone C++ passes (-Wall -Wextra -Werror),
  Ch06 RVV codegen, Ch07 Coral dialect TableGen/C++, Ch08 libcoral_math.a ITCM + QEMU,
  Ch08 26 portable leaves, Ch08/09 all 10 MLIR C++ pass files + FileCheck,
  Ch09 RVV vector-accumulator & LMUL assembly gate, Ch11 CoralMem/CoralRT TableGen/C++,
  Ch12 firmware/queue verification, and (when `--rtl-sim` is passed) a live bare-metal
  ABI v2 ELF smoke test on Verilator RTL (`coral-rvv-sim`).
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
    parser.add_argument(
        "--rtl-sim",
        default=None,
        help="Optional path to coral-rvv-sim (pass 'auto' to resolve $CORAL_RTL_SIM or $coralnpu/out/coral-sim/bin/coral-rvv-sim)",
    )
    args = parser.parse_args()

    py = sys.executable
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    steps: list[tuple[str, list[str], Path]] = [
        ("docs-check", [py, "-B", str(EXAMPLES / "check_docs.py")], EXAMPLES.parent),
        ("host-unittest", [py, "-B", "-m", "unittest", "discover", "-s", str(EXAMPLES), "-p", "test_suite.py"], EXAMPLES),
        ("ch01-contract", [py, "-B", str(EXAMPLES / "ch01/test_ch01_contract.py")], EXAMPLES / "ch01"),
        ("ch02-pack", [py, "-B", str(EXAMPLES / "ch02/check_pack.py")], EXAMPLES / "ch02"),
        ("ch03-block-mask", [py, "-B", str(EXAMPLES / "ch03/test_ch03_block_mask_host.py")], EXAMPLES / "ch03"),
        ("ch04-runtime", [py, "-B", str(EXAMPLES / "ch04/check_runtime_host.py")], EXAMPLES / "ch04"),
        ("ch04-dispatch", [py, "-B", str(EXAMPLES / "ch04/test_driver_dispatch_host.py")], EXAMPLES / "ch04"),
        ("ch08-flaggems", [py, "-B", str(EXAMPLES / "ch08/flaggems_adapter.py")], EXAMPLES / "ch08"),
        ("ch08-costmodel", [py, "-B", str(EXAMPLES / "ch08/coral_costmodel.py")], EXAMPLES / "ch08"),
        ("ch08-torch", [py, "-B", str(EXAMPLES / "ch08/torch_coral_backend.py")], EXAMPLES / "ch08"),
        ("ch10-dma-model", [py, "-B", str(EXAMPLES / "ch10/check_dma_model.py")], EXAMPLES / "ch10"),
        ("ch12-overlap", [py, "-B", str(EXAMPLES / "ch12/analyze_overlap.py")], EXAMPLES / "ch12"),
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
                ("ch05-08-cpps", [py, "-B", str(EXAMPLES / "check_extra_cpps.py"),
                                  "--sdk", str(sdk)], EXAMPLES),
                ("ch06-rvv", [py, "-B", str(EXAMPLES / "ch06/check_rvv_codegen.py"),
                              "--sdk", str(sdk), "--out", str(out / "ch06")], EXAMPLES / "ch06"),
                ("ch07-dialect", [py, "-B", str(EXAMPLES / "ch07/check_coral_dialect.py"),
                                  "--sdk", str(sdk), "--out", str(out / "ch07")], EXAMPLES / "ch07"),
                ("ch08-libm-qemu", [py, "-B", str(EXAMPLES / "ch08/check_coral_libm.py"),
                                    "--sdk", str(sdk), "--qemu", args.qemu, "--out", str(out / "ch08_libm")], EXAMPLES / "ch08"),
                ("ch08-leaves", [py, "-B", str(EXAMPLES / "ch08/check_workload_leaves.py"),
                                 "--sdk", str(sdk), "--out", str(out / "ch08_leaves")], EXAMPLES / "ch08"),
                ("ch08-12opts-lit", [py, "-B", str(EXAMPLES / "ch08/check_optimizations.py")], EXAMPLES / "ch08"),
                ("ch09-rvv-opt", [py, "-B", str(EXAMPLES / "ch09/check_ch09_rvv.py"),
                                  "--sdk", str(sdk)], EXAMPLES / "ch09"),
                ("ch11-dialects", [py, "-B", str(EXAMPLES / "ch11/check_dialects.py"),
                                   "--sdk", str(sdk), "--out", str(out / "ch11")], EXAMPLES / "ch11"),
            ])
            coralnpu = Path(args.coralnpu).resolve()
            if (coralnpu / "experiments/multicore/die/firmware/queue.c").is_file():
                steps.append(
                    ("ch12-firmware", [py, "-B", str(EXAMPLES / "ch12/check_firmware.py"),
                                       "--sdk", str(sdk), "--coralnpu", str(coralnpu),
                                       "--out", str(out / "ch12")], EXAMPLES / "ch12")
                )
            if args.rtl_sim:
                rtl_path = (
                    Path(os.environ.get("CORAL_RTL_SIM") or (coralnpu / "out/coral-sim/bin/coral-rvv-sim"))
                    if args.rtl_sim == "auto"
                    else Path(args.rtl_sim)
                ).resolve()
                steps.append(
                    ("ch04-rtl-smoke", [py, "-B", str(EXAMPLES / "ch04/check_rtl_smoke.py"),
                                        "--sdk", str(sdk), "--rtl-sim", str(rtl_path)], EXAMPLES / "ch04")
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
