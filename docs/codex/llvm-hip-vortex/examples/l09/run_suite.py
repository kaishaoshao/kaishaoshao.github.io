#!/usr/bin/env python3
"""Unified Chapter 9 operator verification suite runner (L09.1 & L09.2).

Supports:
  --mode dry-run : print exact commands and check all fixture files exist
  --mode compile : compile all probes at -O0 and -O2 with sha256 logging
  --mode all     : compile, run under SimX with timeout, and run negative tests
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Probe:
    name: str
    source: str
    stage: str
    extra_flags: tuple[str, ...] = ()
    neg_define: str | None = None
    requires_ext_a: bool = False


PROBES: tuple[Probe, ...] = (
    Probe("vecadd", "vecadd.hip", "L2"),
    Probe("control_flow_suite", "control_flow_suite.hip", "L3"),
    Probe("reduction", "reduction.hip", "L4", neg_define="-DNO_BARRIER"),
    Probe("tiled_sgemm", "tiled_sgemm.hip", "L5", neg_define="-DNO_SECOND_BARRIER"),
    Probe("histogram", "histogram.hip", "L6a", extra_flags=("-mattr=+a",), neg_define="-DNON_ATOMIC", requires_ext_a=True),
    Probe("scan", "scan.hip", "L6a"),
    Probe("warp_and_math", "warp_and_math.hip", "L6b"),
    Probe("async_pipeline", "async_pipeline.hip", "L7"),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)


DRIVER_MISSING_MARKERS = (
    "invalid target ID 'vortex'",
    "unsupported HIP gpu architecture",
)


def driver_missing(stderr: str) -> bool:
    """True when the failure is 'Vortex driver not wired yet', not a probe bug."""
    return any(marker in stderr for marker in DRIVER_MISSING_MARKERS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clang", default="/home/kaikai/vortex-word/build/llvm/bin/clang++")
    ap.add_argument("--mode", choices=("dry-run", "compile", "all"), default="dry-run")
    ap.add_argument("--include-ext-a", action="store_true", help="Also run A-enabled histogram probe")
    ap.add_argument("--opt-levels", nargs="+", default=["-O0", "-O2"])
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--allow-missing-driver", action="store_true",
                    help="Treat \"Vortex driver not wired yet\" compile errors as SKIP instead of FAIL")
    args = ap.parse_args()

    missing = [p.source for p in PROBES if not (SUITE_DIR / p.source).is_file()]
    if missing:
        print(f"FAIL: missing probe sources: {missing}", file=sys.stderr)
        return 1

    active_probes = [p for p in PROBES if (not p.requires_ext_a) or args.include_ext_a]

    if args.mode == "dry-run":
        for p in active_probes:
            for opt in args.opt_levels:
                cmd = [args.clang, "-mcpu=vortex", opt, *p.extra_flags, str(SUITE_DIR / p.source), "-o", f"/tmp/{p.name}{opt}"]
                print(f"[{p.stage}] {' '.join(cmd)}")
        print(f"PASS: dry-run verified {len(active_probes)} probes ({len(PROBES)} total in suite)")
        return 0

    skipped = 0
    with tempfile.TemporaryDirectory(prefix="vortex-hip-l09-") as tmp:
        out_dir = Path(tmp)
        for p in active_probes:
            src = SUITE_DIR / p.source
            hashes: dict[str, str] = {}
            probe_skipped = False
            for opt in args.opt_levels:
                exe = out_dir / f"{p.name}{opt}"
                cmd = [args.clang, "-mcpu=vortex", opt, *p.extra_flags, str(src), "-o", str(exe)]
                res = run_cmd(cmd, timeout=args.timeout)
                if res.returncode != 0:
                    if args.allow_missing_driver and driver_missing(res.stderr):
                        first = next((line for line in res.stderr.splitlines() if "error:" in line), "driver missing")
                        print(f"SKIP [{p.stage} {p.name} {opt}] Vortex driver not wired yet: {first.strip()}")
                        skipped += 1
                        probe_skipped = True
                        break
                    print(f"FAIL [{p.stage} {p.name} {opt}] compile error:\n{res.stderr}", file=sys.stderr)
                    return 1
                hashes[opt] = sha256_file(exe)
                print(f"OK   [{p.stage} {p.name} {opt}] compiled sha256={hashes[opt]}")

                if args.mode == "all":
                    clean_env = {k: v for k, v in os.environ.items() if k not in ("VORTEX_DRIVER", "LD_LIBRARY_PATH")}
                    r = run_cmd([str(exe)], env=clean_env, timeout=args.timeout)
                    if r.returncode != 0 or "PASS" not in r.stdout:
                        print(f"FAIL [{p.stage} {p.name} {opt}] runtime exit={r.returncode}\n{r.stdout}\n{r.stderr}", file=sys.stderr)
                        return 1
                    print(f"PASS [{p.stage} {p.name} {opt}] {r.stdout.strip()}")

            if probe_skipped:
                continue

            if len(hashes) >= 2 and len(set(hashes.values())) == 1:
                print(f"WARN [{p.name}] identical binary hash across {list(hashes.keys())}", file=sys.stderr)

            if args.mode == "all" and p.neg_define:
                neg_exe = out_dir / f"{p.name}-neg"
                cmd = [args.clang, "-mcpu=vortex", "-O2", p.neg_define, *p.extra_flags, str(src), "-o", str(neg_exe)]
                res = run_cmd(cmd, timeout=args.timeout)
                if res.returncode == 0:
                    r = run_cmd([str(neg_exe)], timeout=args.timeout)
                    if r.returncode == 0:
                        print(f"FAIL [{p.stage} {p.name} NEG {p.neg_define}] unexpectedly passed!", file=sys.stderr)
                        return 1
                    print(f"PASS [{p.stage} {p.name} NEG {p.neg_define}] failed as expected (exit={r.returncode})")

    if skipped:
        print(f"PASS: L09 verification suite ({args.mode}) complete ({skipped} skipped: Vortex driver not wired yet, see L07.1)")
    else:
        print(f"PASS: L09 verification suite ({args.mode}) complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
