"""Run a Chapter 2 checkpoint from the triton-coral repository root.

The ``elf``, ``pack`` and ``core0`` lessons require the 2.5 runtime wrapper.
Against the skeleton backend they fail with "not ELF32 little endian" because
``make_elf()`` still returns placeholder bytes; that failure is expected.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES))

from run_stage import check_elf


VARIANTS = {
    "empty": ("empty_kernel", None),
    "copy": ("scalar_copy", None),
    "add7": ("scalar_add", 7),
    "add_neg5": ("scalar_add", -5),
    "add1": ("scalar_add", 1),
}
SIGNATURE = {"X": "*i32", "Y": "*i32"}
TARGET_FLAGS = ("--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32", "-mno-relax")


def run(*command):
    return subprocess.check_output(command, text=True)


def filecheck(sdk, prefix, path):
    run(sdk / "FileCheck", EXAMPLES / "ir_checks.txt", f"--check-prefix={prefix}", f"--input-file={path}")


def compile_kernel(kernel, signature, constexprs=None):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    return triton.compile(ASTSource(kernel, signature, constexprs), target=GPUTarget("coral", "coral-rv32", 1))


def compile_artifacts(sdk, out, names, *, elf=False, opt_level=2):
    import kernels

    out.mkdir(parents=True, exist_ok=True)
    os.environ["CORAL_AOT_OPT"] = str(opt_level)
    for stem in names:
        kernel, delta = VARIANTS[stem]
        signature = SIGNATURE if delta is None else {**SIGNATURE, "DELTA": "constexpr"}
        constants = {} if delta is None else {"DELTA": delta}
        compiled = compile_kernel(getattr(kernels, kernel), signature, constants)
        assert compiled.metadata.name == kernel, compiled.metadata.name
        (out / f"{stem}.ttir").write_text(compiled.asm["ttir"], encoding="utf-8")
        llir = out / f"{stem}.ll"
        llir.write_text(compiled.asm["llir"], encoding="utf-8")
        run(sdk / "opt", "-passes=verify", "-disable-output", llir)
        if elf:
            binary = compiled.asm["elf"]
            check_elf(binary)
            (out / f"{stem}.elf").write_bytes(binary)
    if elf:
        info = {name: run(sdk / name, "--version").splitlines()[0] for name in ("clang", "ld.lld")}
        info["opt_level"] = opt_level
        (out / "compiler.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def lower_native(case_id, path):
    from dump_ttir import make_ttir
    from suite import cases
    from triton._C.libtriton import coral, ir

    case = next(case for case in cases() if case["id"] == case_id)
    ttir = path.with_suffix(".ttir")
    ttir.write_text(make_ttir(case["steps"][0], backend_options=True), encoding="utf-8")
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(ttir), context)
    pm = ir.pass_manager(context)
    coral.passes.add_to_llvmir(pm)
    pm.run(module, "ch02_native")
    if module.verify() is False:
        raise ValueError("LLVM dialect verifier failed")
    path.write_text(str(module), encoding="utf-8")


@contextmanager
def capture_diagnostics(path):
    # The native MLIR pass writes to the stderr file descriptor.
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with path.open("wb") as log:
            os.dup2(log.fileno(), 2)
            yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def reject(kernel, signature, diagnostic, out):
    log = out / f"{kernel.__name__}.log"
    with capture_diagnostics(log):
        try:
            compile_kernel(kernel, signature)
        except RuntimeError as error:
            if "PassManager::run failed" not in str(error):
                raise
        else:
            raise AssertionError(f"{kernel.__name__} unexpectedly compiled")
    assert diagnostic in log.read_text(encoding="utf-8"), f"expected {diagnostic!r}, see {log}"


def check_lowering(lesson, sdk, out):
    from kernels.s1_scalar import scalar_copy
    from stage_cases.s1_negative import masked_load, masked_store, scalar_sub

    if lesson == "pass":
        result = out / "empty.llvm.mlir"
        lower_native("S1.empty.frontend", result)
        filecheck(sdk, "EMPTYLLVM", result)
        return

    names = {"empty": ("empty",), "copy": ("empty", "copy"), "add": tuple(VARIANTS)}
    compile_artifacts(sdk, out, names[lesson])
    filecheck(sdk, "EMPTYLLIR", out / "empty.ll")
    if lesson == "empty":
        reject(scalar_copy, SIGNATURE, "failed to legalize operation 'tt.load'", out)
        run(sdk / "llc", "-filetype=obj", "-mattr=+m,+f", "-target-abi=ilp32",
            out / "empty.ll", "-o", out / "empty.o")
        listing = run(sdk / "llvm-objdump", "-d", out / "empty.o")
        assert re.search(r"\bret\b", listing)
        (out / "empty.dis").write_text(listing, encoding="utf-8")
        return

    filecheck(sdk, "COPYLLIR", out / "copy.ll")
    if lesson == "copy":
        result = out / "copy.llvm.mlir"
        lower_native("S1.copy", result)
        filecheck(sdk, "COPYLLVM", result)
        signature = {**SIGNATURE, "ENABLED": "i1"}
        reject(masked_load, signature, "failed to legalize operation 'tt.load'", out)
        reject(masked_store, signature, "failed to legalize operation 'tt.store'", out)
        return

    filecheck(sdk, "SCALAR", out / "add7.ttir")
    for name in ("add7", "add_neg5", "add1"):
        delta = VARIANTS[name][1]
        llir = (out / f"{name}.ll").read_text(encoding="utf-8")
        filecheck(sdk, "FINALLLVM", out / f"{name}.ll")
        assert re.search(r"add i32 %[-\w.]+, " + str(delta) + r"\s*$", llir, re.M), name
    reject(scalar_sub, SIGNATURE, "Coral scalar arithmetic supports i32 constant and unflagged addi", out)


def check_wrapper(repo, sdk, out):
    runtime = repo / "third_party/coral/backend/runtime"
    start, entry = out / "start.o", out / "entry.o"
    run(sdk / "clang", *TARGET_FLAGS, "-c", runtime / "start.S", "-o", start)
    run(sdk / "clang", *TARGET_FLAGS, "-ffreestanding", "-O2",
        "-c", runtime / "entry.c", "-o", entry)
    assert run(sdk / "llvm-nm", "-u", start).split() == ["U", "kernel_entry"]
    assert run(sdk / "llvm-nm", "-u", entry).split() == ["U", "coral_kernel"]
    listing = run(sdk / "llvm-objdump", "-dr", start, entry)
    assert re.search(r"\bwfi\b", listing) and re.search(r"\bfence\b", listing)
    (out / "wrapper.dis").write_text(listing, encoding="utf-8")


def check_linked_elf(sdk, out):
    elf = out / "copy.elf"
    assert not run(sdk / "llvm-nm", "-u", elf).strip()
    symbols = {parts[-1]: parts[0] for line in run(sdk / "llvm-nm", "-n", elf).splitlines()
               if len(parts := line.split()) == 3}
    assert {"_start", "kernel_entry", "coral_kernel", "scalar_copy"} <= symbols.keys(), symbols
    assert int(symbols["_start"], 16) == 0 and symbols["coral_kernel"] == symbols["scalar_copy"]
    header = run(sdk / "llvm-readelf", "-h", "-l", "-A", "-r", elf)
    (out / "copy.readelf").write_text(header, encoding="utf-8")
    (out / "add7.dis").write_text(run(sdk / "llvm-objdump", "-d", out / "add7.elf"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lesson", choices=("pass", "empty", "copy", "add", "wrapper", "elf", "pack", "core0", "report"))
    parser.add_argument("--sdk", type=Path, help="override the sibling pinned Coral LLVM installation")
    parser.add_argument("--sim", type=Path, help="override the patched smoke_die executable")
    args = parser.parse_args()
    repo = Path.cwd()
    if not (repo / "third_party/coral/backend/compiler.py").is_file():
        parser.error("run from the triton-coral repository root")
    sdk_root = (args.sdk or repo.parent / "coralnpu-compiler/out/llvm-zvt/install").resolve()
    sdk = sdk_root / "bin"
    out = Path(tempfile.mkdtemp(prefix=f"coral-ch02-{args.lesson}-"))
    print(f"Artifacts: {out}", flush=True)
    os.environ.update(TRITON_BACKENDS_IN_TREE="1", TRITON_STORE_BINARY_ONLY="0", CORAL_LLVM_ROOT=str(sdk_root))
    with tempfile.TemporaryDirectory(prefix="coral-ch02-cache-") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        if args.lesson in ("pass", "empty", "copy", "add"):
            check_lowering(args.lesson, sdk, out)
        elif args.lesson == "wrapper":
            check_wrapper(repo, sdk, out)
        elif args.lesson == "elf":
            compile_artifacts(sdk, out, ("copy", "add7"), elf=True)
            check_linked_elf(sdk, out)
        elif args.lesson == "pack":
            from check_pack import check_pack

            compile_artifacts(sdk, out, ("copy",), elf=True)
            check_pack(repo, out / "copy.elf", out / "packed")
        else:
            from check_device import run_cases

            chip = repo.parent / "coralnpu"
            sim = (args.sim or chip / "bazel-bin/experiments/multicore/smoke_die").resolve()
            if not sim.is_file():
                parser.error(f"build smoke_die first or pass --sim (looked for {sim})")
            if args.lesson == "core0":
                compile_artifacts(sdk, out / "compiled", ("copy", "add7"), elf=True)
                run_cases(repo, chip, sdk, sim, out, ("S1.copy", "S1.reload"))
            else:
                for level in (2, 0):
                    directory = out / f"O{level}"
                    compile_artifacts(sdk, directory / "compiled", tuple(VARIANTS), elf=True, opt_level=level)
                    run_cases(repo, chip, sdk, sim, directory,
                              ("S1.copy", "S1.add", "S1.wrap", "S1.reload", "S1.bad-abi"))

    print(f"PASS ch02 {args.lesson}")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"FAIL ch02: {error or type(error).__name__}")
