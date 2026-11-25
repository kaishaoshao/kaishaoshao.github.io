"""Check FP32/BF16, indexing and sort reference implementations on RV32."""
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
from run_stage import check_values
from suite import cases

BASE, INDEX, OUT, DONE = 0x20000000, 0x20000400, 0x20000800, 0x20000C00
IDS = ("S9.fp32", "S9.bf16", "S9.fp32-ieee-add", "S9.gather", "S9.scatter",
       "S9.tensor-gather.axis0", "S9.tensor-gather.axis1", "S9.sort", "S9.atomic-add")
FORMATS = {"i32": "i", "f32": "f", "bf16": "H"}


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def conversion(case_id, step):
    s, c = step["scalars"], step["constants"]
    fixed = {"S9.fp32": (0, s.get("N"), float_bits(c.get("DELTA", 0))),
             "S9.fp32-ieee-add": (0, s.get("N"), float_bits(c.get("DELTA", 0))),
             "S9.bf16": (1, s.get("N")), "S9.gather": (2, s.get("N")),
             "S9.scatter": (3, s.get("N")), "S9.sort": (5, c.get("BLOCK")),
             "S9.atomic-add": (6, s.get("DELTA"))}
    if case_id.startswith("S9.tensor-gather"):
        return (4, *(c[k] for k in ("ROWS", "COLS", "INDEX_ROWS", "INDEX_COLS", "AXIS")))
    return fixed[case_id]


def encode(buffer):
    data = buffer["values"]
    if buffer.get("encoding") == "ieee_bits":
        fmt = "I"
    else:
        fmt = FORMATS[buffer["dtype"]]
        if buffer["dtype"] == "bf16":
            data = [float_bits(value) >> 16 for value in data]
    return struct.pack(f"<{len(data)}{fmt}", *data)


def read(memory, buffer, address):
    fmt = "I" if buffer.get("encoding") == "ieee_bits" else FORMATS[buffer["dtype"]]
    return list(struct.unpack_from(f"<{len(buffer['values'])}{fmt}", memory, address - BASE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--qemu", default="qemu-riscv32")
    args = parser.parse_args()
    if not shutil.which(args.qemu):
        parser.error("qemu-riscv32 is required")
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="ch08-", dir=args.out.resolve()))
    print(f"artifacts: {out}", flush=True)
    tools = args.sdk / "bin"
    ttir = out / "ttir"
    run(sys.executable, "-B", EXAMPLES / "dump_ttir.py", "--stage", "S9",
        *(flag for case in IDS for flag in ("--case", case)), "--output", ttir,
        env=os.environ | {"TRITON_BACKENDS_IN_TREE": "1"})
    for case, prefix in (("S9.tensor-gather.axis0", "TENSORGATHER0"),
                         ("S9.tensor-gather.axis1", "TENSORGATHER1"),
                         ("S9.fp32-ieee-add", "IEEEADD"), ("S9.atomic-add", "ATOMIC")):
        run(tools / "FileCheck", EXAMPLES / "ir_checks.txt", f"--check-prefix={prefix}",
            f"--input-file={ttir / (case + '.0.ttir')}")
    elf = out / "extended-linux.elf"
    run(tools / "clang", "--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32",
        "-O2", "-mno-relax", "-fno-fast-math", "-ffp-contract=off", "-nostdlib", "-ffreestanding",
        "-fno-stack-protector", "-msmall-data-limit=0", "-I", DEVICE,
        f"--ld-path={tools / 'ld.lld'}", "-Wl,-T," + str(DEVICE / "linux_link.ld"),
        DEVICE / "linux_start.S", DEVICE / "linux_harness.c", HERE / "extended.c", "-o", elf)
    listing = run(tools / "llvm-objdump", "-d", "--mattr=+f", elf,
                  capture_output=True, text=True).stdout
    (out / "extended.dis").write_text(listing)
    assert re.search(r"\bfadd\.s\b", listing)

    inventory = {case["id"]: case for case in cases()}
    report = {}
    for key in (*IDS, "S9.tensor-gather.bad-axis"):
        case = inventory[key]
        step = case["steps"][0]
        buffers = step["buffers"]
        locations = {"X": BASE, "Counter": BASE, "Index": INDEX, "Y": OUT, "Old": OUT}
        memory = bytearray(0x4000)
        for name, item in buffers.items():
            payload = encode(item)
            offset = locations[name] - BASE
            memory[offset:offset+len(payload)] = payload
        scalars = conversion(key, step)
        frame = pack_frame(3, [BASE, INDEX, OUT], [*scalars, *([0] * (6 - len(scalars)))],
                           program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=DONE)
        result = run(args.qemu, elf, input=frame + memory, capture_output=True, timeout=15).stdout
        assert len(result) == len(memory)
        done = struct.unpack_from("<I", result, DONE - BASE)[0]
        if key == "S9.tensor-gather.bad-axis":
            assert done == 0 and result == memory
            outputs = {"fixture_error": "invalid axis, no writes"}
        else:
            assert done == 1
            outputs = {name: read(result, buffers[name], locations[name]) for name in step["expected"]}
            check_values(outputs, step["expected"], case.get("tolerance"), buffers=buffers)
        report[key] = outputs
        print(f"PASS {key} (RV32 reference)")
    (out / "summary.json").write_text(json.dumps({"execution": "qemu-user", "cases": report}, indent=2) + "\n")
    print(f"PASS ch08: {len(report)} RV32/QEMU reference checks")


if __name__ == "__main__":
    main()
