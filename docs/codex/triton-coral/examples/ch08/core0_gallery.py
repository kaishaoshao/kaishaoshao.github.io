"""Run portable upstream kernels through the installed Coral backend and RV32 QEMU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))

from tutorial_gallery import PROBES, load_kernels

CASES = ("vector.add.b64", "vector.add.b128", "dropout.mask", "pdl.disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Triton checkout containing python/tutorials")
    parser.add_argument("--out", required=True, type=Path, help="new report directory")
    parser.add_argument("--case", action="append", choices=CASES, help="run only the named probes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "elf").mkdir()
    os.environ["TRITON_BACKENDS_IN_TREE"] = "1"
    os.environ["TRITON_CACHE_DIR"] = str(args.out.resolve() / "cache")

    from triton.backends.coral.driver import activate_coral
    from triton.backends.coral.qemu_transport import Core0QemuTransport
    from triton.backends.coral.runtime_abi import allocate_f32, allocate_i1, allocate_i32

    gallery = args.repo / "python/tutorials"
    results = {}
    for key in dict.fromkeys(args.case or CASES):
        probe = PROBES[key]
        fn = getattr(load_kernels(gallery / probe.filename, (probe.function,)), probe.function)
        block = probe.constants["BLOCK_SIZE"]
        rows = []
        for n in (0, 1, block - 1, block, block + 1, 2 * block + 1):
            transport = Core0QemuTransport()
            session = activate_coral(transport)
            inputs = [((i % 17) - 8) / 8 for i in range(n)]
            x = allocate_f32(session, inputs)
            out = allocate_f32(session, [-99.0] * (n + 3))
            grid = ((n + block - 1) // block,)
            if key == "dropout.mask":
                keep = [i % 3 != 0 for i in range(n)]
                mask = allocate_i1(session, keep)
                compiled = fn[grid](x, mask, out, n, 0.5, **probe.constants, qemu=True)
                expected = [value * 2 if enabled else 0.0 for value, enabled in zip(inputs, keep, strict=True)]
                before = len(transport.launches)
                try:
                    compiled[(grid[0], 1, 1)](x, allocate_i32(session, [1] * n), out, n, 0.5, block)
                except ValueError as error:
                    assert str(error) == "NC_INVALID_BUFFER"
                else:
                    if n:
                        raise AssertionError("wrong mask dtype was accepted")
                assert len(transport.launches) == before
            else:
                values = [((i % 13) - 6) / 4 for i in range(n)]
                y = allocate_f32(session, values)
                compiled = fn[grid](x, y, out, n, **probe.constants, qemu=True)
                expected = [a + b for a, b in zip(inputs, values, strict=True)]
            assert out.read_f32() == expected + [-99.0] * 3, (key, n, out.read_f32())
            assert [frame["program_id"] for frame in transport.launches] == [[i, 0, 0] for i in range(grid[0])]
            elf = compiled.asm["elf"]
            assert elf.startswith(b"\x7fELF")
            digest = hashlib.sha256(elf).hexdigest()
            artifact = Path("elf") / f"{digest}.elf"
            (args.out / artifact).write_bytes(elf)
            rows.append({"length": n, "launches": grid[0], "elf": artifact.as_posix(), "elf_sha256": digest})
        results[key] = rows
        print(f"PASS {key}: {len(rows)} native core0 RV32/QEMU lengths")
    (args.out / "summary.json").write_text(
        json.dumps({"execution": "qemu-user", "coral_device_evidence": False, "cases": results}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
