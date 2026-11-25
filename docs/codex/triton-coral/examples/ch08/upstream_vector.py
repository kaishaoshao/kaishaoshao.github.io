"""Compile the original upstream FP32 add with the native Coral pass and test its RV32 object."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(1, str(EXAMPLES))
sys.path.insert(1, str(EXAMPLES / "ch04"))

from abi import pack_frame
from runtime_elf import decode_elf
from transport import DONE, SHARED, QemuTransport, segment_key
from tutorial_gallery import PROBES, make_source

X, Y, OUT = SHARED + 0x10, SHARED + 0x500, SHARED + 0x1000
GUARD = b"\x5a\xa5\x5a\xa5"


def run(*command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def link_images(tools, out, llir):
    device = EXAMPLES / "ch04/device"
    target = ("--target=riscv32-unknown-elf", "-march=rv32imf_zicsr", "-mabi=ilp32", "-mno-relax")
    flags = ("-O2", "-ffreestanding", "-fno-stack-protector", "-msmall-data-limit=0")
    inputs = {"kernel": llir, "entry": HERE / "fp32_entry.c", "start": HERE / "fp32_start.S",
              "linux-start": device / "linux_start.S", "harness": device / "linux_harness.c"}
    objects = {}
    for name, source in inputs.items():
        objects[name] = out / f"{name}.o"
        include = ("-I", device) if source.suffix == ".c" else ()
        run(tools / "clang", *target, *flags, *include, "-Wno-override-module", "-c", source, "-o", objects[name])
    common = ("-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined")
    kernel_objects = (objects["entry"], objects["kernel"])
    coral, linux = out / "vector-add.elf", out / "vector-add-linux.elf"
    run(tools / "ld.lld", *common, "-T", device / "link.ld", objects["start"], *kernel_objects, "-o", coral)
    run(tools / "ld.lld", *common, "-T", device / "linux_link.ld",
        objects["linux-start"], objects["harness"], *kernel_objects, "-o", linux)
    disassembly = run(tools / "llvm-objdump", "-d", coral, capture_output=True, text=True).stdout
    kernel = re.search(r"(?ms)^[0-9a-f]+ <add_kernel>:\n(.+?)(?=^[0-9a-f]+ <|\Z)", disassembly)
    assert kernel is not None
    for mnemonic in ("flw", "fadd.s", "fsw"):
        assert re.search(rf"\b{re.escape(mnemonic)}\b", kernel.group(1)), mnemonic
    (out / "vector-add.dis").write_text(disassembly, encoding="utf-8")
    return coral, linux


def check_values(block, qemu, coral, linux):
    entry, segments = decode_elf(coral.read_bytes())
    images = {segment_key(segments): linux}
    rows = []

    def check(n, programs, output, alias=False):
        transport = QemuTransport(qemu, images)
        transport.load_core0(segments)
        left = [((i % 13) - 6) / 8 for i in range(n)]
        right = [((i % 9) - 4) / 4 for i in range(n)]
        expected = struct.pack(f"<{n}f", *(x + y for x, y in zip(left, right, strict=True)))
        transport.write(X, struct.pack(f"<{n}f", *left))
        transport.write(Y, struct.pack(f"<{n}f", *right))
        if not alias:
            transport.write(output, GUARD * n)
        transport.write(output - 4, GUARD)
        transport.write(output + n * 4, GUARD)
        grid = (programs, 1, 1)
        for pid in range(programs):
            frame = pack_frame(2, [X, Y, output], [n], program_id=(pid, 0, 0),
                               grid=grid, core_id=0, done=DONE)
            transport.run_core0(entry, frame)
        assert len(transport.launches) == programs
        assert transport.read(output, n * 4) == expected
        assert transport.read(output - 4, 4) == transport.read(output + n * 4, 4) == GUARD
        rows.append({"n": n, "launches": programs, "inplace": alias})

    for n in (0, 1, block - 1, block, block + 1, 2 * block + 1):
        check(n, (n + block - 1) // block, OUT)
    check(0, 1, OUT)  # Nonempty grid with an all-false data mask.
    check(block + 1, 2, X, alias=True)

    transport = QemuTransport(qemu, images)
    transport.load_core0(segments)
    frame = pack_frame(2, [X, Y, X + 4], [7], program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=DONE)
    try:
        transport.run_core0(entry, frame)
    except ValueError as error:
        assert str(error) == "RV32 program did not write done"
        assert transport.launches == []
    else:
        raise AssertionError("partially overlapping destination was accepted")
    rows.append({"partial_overlap": "rejected"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--qemu", default="qemu-riscv32")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="upstream-fp32-", dir=args.out.resolve()))
    print(f"artifacts: {out}", flush=True)
    os.environ.update(TRITON_BACKENDS_IN_TREE="1", TRITON_ALWAYS_COMPILE="1",
                      TRITON_STORE_BINARY_ONLY="0", TRITON_CACHE_DIR=str(out / "cache"))

    import triton
    from triton.backends.compiler import GPUTarget

    repo = args.repo.resolve()
    gallery = repo / "python/tutorials"
    if not Path(triton.__file__).resolve().is_relative_to(repo):
        parser.error("use the matching checkout's Triton Python environment")
    target = GPUTarget("coral", "coral-rv32", 1)
    results = {}
    for block in (64, 128):
        path = out / f"b{block}"
        path.mkdir()
        compiled = triton.compile(make_source(gallery, PROBES[f"vector.add.b{block}"]), target=target)
        (path / "vector-add.ttir").write_text(compiled.asm["ttir"], encoding="utf-8")
        llir = path / "vector-add.ll"
        llir.write_text(compiled.asm["llir"], encoding="utf-8")
        run(args.sdk / "bin/opt", "-passes=verify", "-disable-output", llir)
        assert "fadd float" in compiled.asm["llir"]
        coral, linux = link_images(args.sdk / "bin", path, llir)
        rows = check_values(block, args.qemu, coral, linux)
        results[block] = {"elf_sha256": hashlib.sha256(coral.read_bytes()).hexdigest(), "cases": rows}
        print(f"PASS BLOCK={block}: 8 RV32 value/guard cases and partial-overlap rejection")

    # A different arithmetic op must never be silently matched as add.
    probe = PROBES["vector.add.b64"]
    original = (gallery / probe.filename).read_text(encoding="utf-8")
    assert original.count("output = x + y") == 1
    (out / "subtract.py").write_text(original.replace("output = x + y", "output = x - y"), encoding="utf-8")
    try:
        triton.compile(make_source(out, replace(probe, filename="subtract.py")), target=target)
    except RuntimeError as error:
        assert "PassManager" in str(error)
    else:
        raise AssertionError("the restricted FP32 add path accepted a subtract kernel")
    summary = {"execution": "RV32/QEMU", "origin": "upstream 01-vector-add.py", "blocks": results,
               "subtraction": "unsupported in this increment"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("PASS native FP32 lowering, ELF link and RV32/QEMU readback")


if __name__ == "__main__":
    main()
