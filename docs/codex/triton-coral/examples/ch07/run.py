"""Generate real dot TTIR and a Zvt ELF. Verify packing and tails on the host."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
DEVICE = EXAMPLES / "ch04/device"
sys.path.insert(1, str(EXAMPLES))

from abi import pack_frame
from dot_contract import verify_tile
from suite import cases

CHIP_COMMIT = "f9ab975c"
DEVICE_SOURCE = "experiments/multicore/device"
FEATURES = ("+zvtbase", "+zvt8e", "+zvti8i32mm")


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--coralnpu", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="ch07-", dir=args.out.resolve()))
    print(f"artifacts: {out}", flush=True)
    tools = args.sdk / "bin"
    ttir = out / "ttir"
    ids = ("S8.dot.16x16x32.mask1", "S8.dot.17x19x35.mask1")
    run(sys.executable, "-B", EXAMPLES / "dump_ttir.py", "--stage", "S8", "--tutorial-dot-contract",
        *(s for item in ids for s in ("--case", item)), "--output", ttir,
        env=os.environ | {"TRITON_BACKENDS_IN_TREE": "1"})
    for case in ids:
        run(tools / "FileCheck", EXAMPLES / "ir_checks.txt", "--check-prefix=DOT",
            f"--input-file={ttir / (case + '.0.ttir')}")
    verify_tile(16, 16, 32)
    try:
        verify_tile(16, 16, 16)
    except ValueError as error:
        assert str(error) == "NC_UNSUPPORTED_SHAPE"
    else:
        raise AssertionError("unsupported dot tile accepted")

    pinned = out / "pinned-device"
    pinned.mkdir()
    for file in ("zvt.c", "task_abi.h"):
        source = run("git", "-C", args.coralnpu, "show", f"{CHIP_COMMIT}:{DEVICE_SOURCE}/{file}",
                     capture_output=True).stdout
        (pinned / file).write_bytes(source)
    flags = ("--target=riscv32-unknown-elf", "-march=rv32im_zicsr_zve32x_zvl128b",
             "-mabi=ilp32", "-O2", "-mno-relax", "-ffreestanding", "-fno-stack-protector",
             "-fno-vectorize", "-fno-slp-vectorize", "-msmall-data-limit=0", "-fstack-usage")
    feature_flags = tuple(flag for feature in FEATURES for flag in
                          ("-Xclang", "-target-feature", "-Xclang", feature))
    run(tools / "clang", *flags, *feature_flags, "-Dkernel_entry=coral_zvt_tile_entry",
        "-c", pinned / "zvt.c", "-o", out / "zvt.o")
    run(tools / "clang", *flags, "-I", DEVICE, "-c", HERE / "matmul.c", "-o", out / "matmul.o")
    run(tools / "clang", *flags, "-c", DEVICE / "start.S", "-o", out / "start.o")
    elf = out / "matmul-zvt.elf"
    run(tools / "ld.lld", "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
        "-T", DEVICE / "link.ld", out / "start.o", out / "matmul.o", out / "zvt.o", "-o", elf)
    listing = run(tools / "llvm-objdump", "-d",
                  "--mattr=" + ",".join(("+m", "+zve32x", "+zvl128b", *FEATURES)), elf,
                  capture_output=True, text=True).stdout
    (out / "zvt.dis").write_text(listing)
    assert all(re.search(rf"\b{re.escape(op)}\b", listing) for op in
               ("msetmtype", "vtzero", "vtmms.tvv", "vtmv.v.t", "vtdiscard"))
    assert "<coral_zvt_tile_entry>:" in listing
    worst_stack = sum(max(int(row.split("\t")[1]) for row in file.read_text().splitlines())
                      for file in (out / "matmul.su", out / "zvt.su"))
    assert worst_stack <= 4096, worst_stack
    print(f"PASS Zvt encoding, linker and static stack report ({worst_stack} B)", flush=True)

    library = out / "matrix-host.so"
    run(tools / "clang", "-shared", "-fPIC", "-O2", "-DCORAL_HOST_TEST", "-I", DEVICE,
        HERE / "matmul.c", "-o", library)
    code = ctypes.CDLL(str(library)).host_program
    code.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 8
    code.restype = ctypes.c_int
    inventory = {case["id"]: case for case in cases()}
    results = []
    for key in ids:
        step = inventory[key]["steps"][0]
        a, b, c = ((kind * len(step["buffers"][name]["values"]))(*step["buffers"][name]["values"])
                   for name, kind in (("A", ctypes.c_int8), ("B", ctypes.c_int8), ("C", ctypes.c_int32)))
        scalars = [step["scalars"][name] for name in ("M", "N", "K", "SA", "SB", "SC")]
        for y in range(step["grid"][1]):
            for x in range(step["grid"][0]):
                assert code(a, b, c, *scalars, x, y) == 0
        assert list(c) == step["expected"]["C"], key
        results.append(key)
        print(f"PASS {key} (host packing and numeric reference)", flush=True)
    try:
        pack_frame(2, [0x20000000, 0x20000400, 0x20000800], scalars, program_id=(0, 0, 0),
                   grid=(1, 1, 1), core_id=0, done=0x20000C00)
    except ValueError as error:
        assert "capacity" in str(error)
    else:
        raise AssertionError("v2 incorrectly accepted six scalars")
    (out / "summary.json").write_text(json.dumps({"execution": "host", "cases": results,
                                                "zvt": "compiled-only", "stack_bytes": worst_stack}, indent=2) + "\n")
    print("PASS ch07: 2 matrix reference cases; Zvt ELF generated")


if __name__ == "__main__":
    main()
