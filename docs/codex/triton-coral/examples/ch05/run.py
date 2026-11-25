"""Build chapter 5 SSA, Linalg, memref and LLVM examples, then test their output."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(1, str(EXAMPLES))


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def compile_examples(sdk, output):
    os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
    from strided_lowering import lower_strided_bias
    from transpose_lowering import lower_transpose

    tools = sdk / "bin"
    ttir = output / "ttir"
    case_prefixes = {"S4.stride-broadcast": "STRIDE", "S4.transpose": "TRANSPOSE",
                     "S4.loop.r0": "LOOP", "S4.loop.r1": "LOOP", "S4.loop.r3": "LOOP",
                     "S4.while.0": "WHILE", "S4.while.1": "WHILE"}
    selectors = [part for case in case_prefixes for part in ("--case", case)]
    run(sys.executable, "-B", EXAMPLES / "dump_ttir.py", "--stage", "S4", *selectors, "--output", ttir)
    for case, prefix in case_prefixes.items():
        run(tools / "FileCheck", EXAMPLES / "ir_checks.txt", f"--check-prefix={prefix}",
            f"--input-file={ttir / (case + '.0.ttir')}")

    stride_input = ttir / "S4.stride-broadcast.0.ttir"
    strided = output / "strided-from-ttir.mlir"
    strided.write_text(lower_strided_bias(stride_input))
    bad_mask = output / "bad-rectangular-mask.ttir"
    bad_mask.write_text(stride_input.read_text().replace("arith.cmpi slt", "arith.cmpi sge", 1))
    try:
        lower_strided_bias(bad_mask)
    except ValueError as error:
        if str(error) != "expected the signed rectangular mask":
            raise
    else:
        raise AssertionError("changed rectangle predicate was accepted")

    source = output / "structured.mlir"
    source.write_text(strided.read_text() + "\n" + "\n".join((HERE / name).read_text() for name in (
        "dynamic-control.mlir", "column-bias.mlir"))
        + "\n" + lower_transpose(ttir / "S4.transpose.0.ttir"))
    buf_args = "--one-shot-bufferize=bufferize-function-boundaries"
    default = output / "bufferized-default.mlir"
    run(tools / "mlir-opt", source, buf_args, "-o", default)
    # Inspect why the static transpose may need a copy under dynamic signatures.
    # The reference allocations are separately provided and contiguous.
    chosen = output / "bufferized.mlir"
    run(tools / "mlir-opt", source, buf_args + " function-boundary-type-conversion=identity-layout-map",
        "-o", chosen)
    source_text = chosen.read_text()
    assert "memref.alloc" not in source_text and "memref.copy" not in source_text
    assert "strided<[?, 1], offset: ?>" in source_text  # runtime stride must survive the boundary.
    lowered = output / "llvm-dialect.mlir"
    final = output / "kernel.ll"
    run(tools / "mlir-opt", chosen, "--convert-linalg-to-loops", "--convert-scf-to-cf",
        "--expand-strided-metadata", "--lower-affine", "--finalize-memref-to-llvm=index-bitwidth=32",
        "--convert-arith-to-llvm=index-bitwidth=32", "--convert-func-to-llvm=index-bitwidth=32",
        "--convert-cf-to-llvm=index-bitwidth=32", "--reconcile-unrealized-casts", "-o", lowered)
    run(tools / "mlir-translate", "--mlir-to-llvmir", lowered, "-o", final)
    run(tools / "opt", "-passes=verify", "-disable-output", final)
    run(tools / "clang", "--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32",
        "-Wno-override-module", "-O2", "-c", final, "-o", output / "kernel-rv32.o")
    print("PASS TTIR/FileCheck, structured→bufferized→LLVM verifier and RV32 object", flush=True)
    return final


def check_results(sdk, output, final):
    from suite import cases

    # MLIR returns memref descriptors as LLVM aggregates. A caller in LLVM IR
    # keeps ctypes out of the target-specific aggregate-return ABI.
    test_ir = output / "host-test.ll"
    test_ir.write_text(final.read_text() + """
define void @call_transpose(ptr %x, ptr %y) {
  %result = call {ptr, ptr, i32, [1 x i32], [1 x i32]} @transpose_tile(ptr %x, ptr %x, i32 0, i32 8, i32 1, ptr %y, ptr %y, i32 0, i32 4, i32 2, i32 2, i32 1)
  ret void
}
""")
    lib = output / "host-test.so"
    run(sdk / "bin/clang", "--target=x86_64-unknown-linux-gnu", "-Wno-override-module",
        "-shared", "-fPIC", "-O2", test_ir, "-o", lib)
    code = ctypes.CDLL(str(lib))
    i32, ptr = ctypes.c_int32, ctypes.c_void_p
    desc2, desc1 = [ptr, ptr, i32, i32, i32, i32, i32], [ptr, ptr, i32, i32, i32]
    code.strided_bias.argtypes = desc2 + desc1 + desc2 + [i32, i32, i32]
    code.strided_bias.restype = None
    code.loop_sum.argtypes = desc1 + desc1 + [i32, i32, i32]
    code.loop_sum.restype = None
    code.scalar_while.argtypes = [i32, i32, i32]
    code.scalar_while.restype = i32
    code.call_transpose.argtypes = [ptr, ptr]
    code.call_transpose.restype = None
    stages = {case["id"]: case["steps"][0] for case in cases() if case["stage"] == "S4"}
    checked = {}

    def buffer(step, name):
        values = step["buffers"][name]["values"]
        return (i32 * len(values))(*values)

    step = stages["S4.stride-broadcast"]
    x, b, y = (buffer(step, name) for name in ("X", "Bias", "Y"))
    m, n, sx, sy = (step["scalars"][name] for name in ("M", "N", "SX", "SY"))
    # Also invoke instance pid=2 to check the empty tile guard.
    for pid in range(step["grid"][0] + 1):
        code.strided_bias(x, x, 0, m, n, sx, 1, b, b, 0, n, 1,
                          y, y, 0, m, n, sy, 1, m, n, pid)
    checked["S4.stride-broadcast"] = list(y)
    for rounds in (0, 1, 3):
        key = f"S4.loop.r{rounds}"
        step = stages[key]
        x, y = buffer(step, "X"), buffer(step, "Y")
        # Null is safe only at R=0. An accidental load in this case fails the test.
        base = x if rounds else None
        code.loop_sum(base, base, 0, len(x), 1, y, y, 0, len(y), 1, step["scalars"]["N"],
                      rounds, step["scalars"]["STRIDE"])
        checked[key] = list(y)
    assert code.scalar_while(9, 0, 1) == 9
    for flag in (0, 1):
        key = f"S4.while.{flag}"
        step = stages[key]
        checked[key] = [code.scalar_while(step["buffers"]["X"]["values"][0],
                                          step["scalars"]["R"], flag)]
    transpose = stages["S4.transpose"]
    x, y = buffer(transpose, "X"), buffer(transpose, "Y")
    code.call_transpose(x, y)
    checked["S4.transpose"] = list(y)
    for case, data in checked.items():
        assert data == stages[case]["expected"]["Y"], (case, data)
        print(f"PASS {case} (host)")
    return checked


def check_rv32_strided(sdk, output, qemu):
    sys.path.insert(1, str(EXAMPLES / "ch04"))
    from abi import pack_frame
    from runtime_elf import decode_elf
    from suite import cases
    from transport import DONE, SHARED, QemuTransport, segment_key

    tools = sdk / "bin"
    device = EXAMPLES / "ch04/device"
    target = ("--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32", "-mno-relax")
    flags = ("-O2", "-ffreestanding", "-fno-stack-protector", "-ffunction-sections", "-I", device)
    sources = {"start": device / "start.S", "linux-start": device / "linux_start.S",
               "harness": device / "linux_harness.c", "entry": HERE / "strided_entry.c"}
    objects = {}
    for name, source in sources.items():
        objects[name] = output / (name + ".o")
        run(tools / "clang", *target, *flags, "-c", source, "-o", objects[name])

    link = ("-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined", "--gc-sections")
    kernel = output / "kernel-rv32.o"
    coral, linux = output / "strided-bias.elf", output / "strided-bias-linux.elf"
    run(tools / "ld.lld", *link, "-T", device / "link.ld",
        objects["start"], objects["entry"], kernel, "-o", coral)
    run(tools / "ld.lld", *link, "-T", device / "linux_link.ld",
        objects["linux-start"], objects["harness"], objects["entry"], kernel, "-o", linux)
    entry, segments = decode_elf(coral.read_bytes())
    transport = QemuTransport(qemu, {segment_key(segments): linux})
    transport.load_core0(segments)

    step = next(case["steps"][0] for case in cases() if case["id"] == "S4.stride-broadcast")
    bindings = [SHARED, SHARED + 0x400, SHARED + 0x800]
    for name, address in zip(("X", "Bias", "Y"), bindings, strict=True):
        values = step["buffers"][name]["values"]
        transport.write(address, struct.pack(f"<{len(values)}i", *values))
    scalars = [step["scalars"][name] for name in ("M", "N", "SX", "SY")]
    grid = step["grid"]
    for pid in range(grid[0]):
        frame = pack_frame(2, bindings, scalars, program_id=[pid, 0, 0], grid=grid, core_id=0, done=DONE)
        transport.run_core0(entry, frame)
    expected = step["expected"]["Y"]
    observed = list(struct.unpack(f"<{len(expected)}i", transport.read(bindings[2], 4 * len(expected))))
    if observed != expected:
        raise AssertionError(("S4.stride-broadcast", observed, expected))
    print("PASS S4.stride-broadcast (RV32/QEMU, v2 frame and output padding)")
    return observed


def check_budget():
    from scratch import reserve_static_scratch

    assert reserve_static_scratch([(20, 16), (12, 16)], 44) == [0, 32]
    try:
        reserve_static_scratch([(20, 16), (12, 16)], 43)
    except ValueError as error:
        assert str(error) == "NC_DTCM_CAPACITY"
    else:
        raise AssertionError("scratch exceeded capacity")
    print("PASS scratch alignment and NC_DTCM_CAPACITY")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--qemu", help="also execute the RV32 ABI bridge under QEMU")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        parser.error("the documented host numeric runner needs x86-64 Linux/WSL")
    args.out.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="ch05-", dir=args.out.resolve()))
    print(f"artifacts: {output}", flush=True)
    final = compile_examples(args.sdk, output)
    results = check_results(args.sdk, output, final)
    check_budget()
    summary = {"execution": "host", "cases": results}
    if args.qemu:
        summary["rv32_qemu"] = {"S4.stride-broadcast": check_rv32_strided(args.sdk, output, args.qemu)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"PASS ch05: {len(results)} numerical cases; report: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
