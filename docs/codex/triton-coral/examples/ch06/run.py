"""Compile integer RVV fixture and execute it with two QEMU vector widths."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
DEVICE = EXAMPLES / "ch04/device"
sys.path.insert(1, str(EXAMPLES))

from abi import pack_frame
from suite import cases

SHARED, OUTPUT, DONE = 0x20000000, 0x20001000, 0x20000C00
OPERATIONS = {"reduce_sum": 0, "reduce_max": 1, "argmax_i32": 2, "prefix_sum": 3}


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--qemu", default="qemu-riscv32")
    args = parser.parse_args()
    if not shutil.which(args.qemu):
        parser.error("qemu-riscv32 is required")
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="ch06-", dir=args.out.resolve()))
    print(f"artifacts: {out}", flush=True)
    tools = args.sdk / "bin"
    ttir = out / "ttir"
    stage_cases = [case for case in cases() if case["stage"] == "S5" and case["mode"] == "aot"]
    run(sys.executable, "-B", EXAMPLES / "dump_ttir.py", "--stage", "S5", "--output", ttir,
        env=os.environ | {"TRITON_BACKENDS_IN_TREE": "1"})
    for case, prefix in (("S5.reduce_sum.n37", "REDUCE"), ("S5.scan", "SCAN")):
        run(tools / "FileCheck", EXAMPLES / "ir_checks.txt", f"--check-prefix={prefix}",
            f"--input-file={ttir / (case + '.0.ttir')}")
    elf = out / "rvv-linux.elf"
    flags = ("--target=riscv32-unknown-elf", "-march=rv32imf_zicsr_zve32f_zvl128b",
             "-mabi=ilp32", "-O2", "-mno-relax", "-nostdlib", "-ffreestanding",
             "-fno-stack-protector", "-msmall-data-limit=0",
             "-DCORAL_STANDALONE_FIXTURE", "-I", DEVICE)
    run(tools / "clang", *flags, f"--ld-path={tools / 'ld.lld'}", "-Wl,-T," + str(DEVICE / "linux_link.ld"),
        DEVICE / "linux_start.S", DEVICE / "linux_harness.c", HERE / "collectives.c", "-o", elf)
    listing = run(tools / "llvm-objdump", "-d", "--mattr=+m,+f,+zve32f,+zvl128b", elf,
                  capture_output=True, text=True).stdout
    (out / "rvv.dis").write_text(listing)
    required = ("vredsum.vs", "vredmax.vs", "vle32.v", "vslideup.vx", "vse32.v",
                "vmseq.vx", "vfirst.m")
    assert all(re.search(rf"\b{re.escape(op)}\b", listing) for op in required)

    results = {}
    for vlen in (128, 256):
        for case in stage_cases:
            step = case["steps"][0]
            data = step["buffers"]["X"]["values"]
            expected = step["expected"]["Y"]
            initial = step["buffers"]["Y"]["values"]
            frame = pack_frame(2, [SHARED, OUTPUT], [len(data), OPERATIONS[step["kernel"]]],
                               program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=DONE)
            memory = bytearray(0x4000)
            struct.pack_into(f"<{len(data)}i", memory, 0, *data)
            struct.pack_into(f"<{len(initial)}i", memory, OUTPUT-SHARED, *initial)
            guard_offset = OUTPUT - SHARED + 4 * len(initial)
            struct.pack_into("<I", memory, guard_offset, 0xa5a5a5a5)
            process = run(args.qemu, "-cpu", f"rv32,v=true,vlen={vlen},elen=32,vext_spec=v1.0", elf,
                          input=frame.ljust(128, b"\0") + memory, capture_output=True, timeout=15)
            assert len(process.stdout) == len(memory)
            actual = list(struct.unpack_from(f"<{len(expected)}i", process.stdout, OUTPUT-SHARED))
            assert actual == expected, (case["id"], vlen, actual)
            assert struct.unpack_from("<I", process.stdout, DONE-SHARED) == (1,)
            assert struct.unpack_from("<I", process.stdout, guard_offset) == (0xa5a5a5a5,)
            results[f"{vlen}:{case['id']}"] = {"values": actual, "vlen": vlen}
    (out / "summary.json").write_text(json.dumps({"execution": "qemu-user", "cases": results}, indent=2) + "\n")
    print(f"PASS ch06: {len(results)} RV32/QEMU checks, VLEN 128 and 256")


if __name__ == "__main__":
    main()
