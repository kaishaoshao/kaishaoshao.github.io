"""Exercise the serialized DMA plan and build the Coral RV32 kernel."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(1, str(EXAMPLES))

from images import build_images, build_kernel, pinned_firmware
from model import Event, Model
from plan import HBF, OUTPUT, Span, build_plan, row_spans, validate
from suite import cases


def expect(call, error):
    try:
        call()
    except (ValueError, RuntimeError) as caught:
        assert str(caught) == error, caught
    else:
        raise AssertionError(f"expected {error}")


def check_model_boundaries():
    """Exercise logical lengths and fault points using independent host arithmetic."""
    guard = b"\x5a\xa5\x5a\xa5"
    report = {"shapes": [], "faults": [], "negative_shapes": []}
    shapes = [(1, 1), (3, 16), (15, 16), (16, 16), (17, 16), (63, 64),
              (64, 64), (65, 64), (256, 16), (257, 16), (959, 64), (960, 64)]
    for n, block in shapes:
        words = [(0x7fffffff - i * 2654435761) & 0xffffffff for i in range(n)]
        initial = struct.pack(f"<{n}I", *words)
        delta = -11 if n % 2 else 7
        expected = [(word + delta) & 0xffffffff for word in words]
        tasks = build_plan(n, block)
        tiles = (n + block - 1) // block
        assert [t.pid for t in tasks[2::4]] == list(range(tiles))
        assert len(tasks) == 4 * tiles
        assert tasks[-1].target.size == 4 * (n - (tiles - 1) * block)
        model = Model()
        model.put(HBF, initial)
        model.put(OUTPUT - 4, guard)
        model.put(OUTPUT + 4 * n, guard)
        ticket = model.execute(tasks, delta)
        actual = [value & 0xffffffff for value in model.output(ticket, n)]
        assert actual == expected, (n, block, actual)
        assert model.read(HBF, len(initial)) == initial
        assert model.read(OUTPUT - 4, 4) == model.read(OUTPUT + 4 * n, 4) == guard
        report["shapes"].append({"n": n, "block": block, "tasks": len(tasks)})

    for n, block in ((0, 16), (961, 64), (17, 0), (17, 3), (1, True)):
        expect(lambda: build_plan(n, block), "unsupported fixture dimensions")
        report["negative_shapes"].append({"n": n, "block": block})

    tasks = build_plan(17, 16)
    initial = struct.pack("<17i", *range(17))
    # Inject a partial output write as well as both input transfers.
    for signal in (1, 2, 4):
        copy = tasks[signal - 1]
        for progress in (4, copy.target.size - 4):
            model = Model()
            model.put(HBF, initial)
            model.put(copy.target.address, guard * (copy.target.size // 4))
            expect(lambda: model.execute(tasks, 7, fault=(signal, progress)), "NC_DMA_ERROR")
            assert len(model.history) == signal and model.done == signal - 1
            assert model.history[-1] == ("dma_error", signal, progress)
            assert model.read(copy.target.address, progress) == model.read(copy.source.address, progress)
            assert model.read(copy.target.address + progress, copy.target.size - progress) == guard * (
                (copy.target.size - progress) // 4)
            expect(lambda: model.execute(tasks, 7), "NC_SESSION")
            expect(lambda: model.output(Event(model.generation, signal), 17), "NC_STALE")
            report["faults"].append({"signal": signal, "bytes": progress})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--coralnpu", type=Path, help="also build the optional board firmware image")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="ch09-", dir=args.out.resolve()))
    print(f"artifacts: {out}", flush=True)
    inventory = {c["id"]: c for c in cases()}
    step = inventory["S7.tiers.mask1"]["steps"][0]
    n, block, delta = step["scalars"]["N"], step["constants"]["BLOCK"], step["constants"]["DELTA"]
    tasks = build_plan(n, block)
    assert len(tasks) == 4 * step["grid"][0] and tasks[-1].target.size == 4
    assert row_spans(0x1000, 2, 3, 7) == [(0x1000, 12), (0x101c, 12)]
    (out / "plan.json").write_text(json.dumps([asdict(task) for task in tasks], indent=2) + "\n")
    c_tasks = ["static const PlanTask generated_plan[] = {"]
    for task in tasks:
        fields = (1 if task.kind == "copy" else 2, task.source.address, task.target.address, task.target.size,
                  task.wait, task.signal, task.pid)
        c_tasks.append("  {" + ", ".join(f"0x{value:x}u" for value in fields) + "},")
    (out / "plan.inc").write_text("\n".join(c_tasks + ["};"]) + "\n")
    contract = {"mode": "reference-model", "tasks": len(tasks), "last_copy_bytes": tasks[-1].target.size}
    initial = struct.pack(f"<{n}i", *step["buffers"]["X"]["values"])
    (out / "hbf-input.bin").write_bytes(initial)
    expected = step["expected"]["Y"]
    guard = b"\x5a\xa5\x5a\xa5"
    model = Model()
    model.put(HBF, initial)
    model.put(OUTPUT + 4*n, guard)
    ticket = model.execute(tasks, delta)
    assert model.output(ticket, n) == expected
    assert model.read(HBF, len(initial)) == initial
    assert model.read(OUTPUT + 4*n, 4) == guard
    contract["positive"] = model.history
    print(f"PASS S7.tiers.mask1 model: {len(tasks)} tasks, last copy {tasks[-1].target.size} bytes")

    # Invalid plans must not change memory or submit any work.
    diagnostics = [
        (replace(tasks[0], target=Span("hbf", HBF, 64)), "NC_READ_ONLY"),
        (replace(tasks[1], target=replace(tasks[1].target, owner=3)), "NC_OWNER"),
        (replace(tasks[0], target=replace(tasks[0].target, address=0x6ffffffc)), "NC_REGION_RANGE"),
        (replace(tasks[0], target=replace(tasks[0].target, address=tasks[0].target.address + 2)),
         "NC_DMA_ALIGNMENT"),
        (replace(tasks[2], wait=0), "NC_DEPENDENCY"),
    ]
    for bad, code in diagnostics:
        broken = tasks.copy()
        broken[bad.signal - 1] = bad
        model.reset()
        before = model.memory.copy()
        expect(lambda: model.execute(broken, delta), code)
        assert model.memory == before and model.history == []
    model.reset()
    model.put(HBF, initial)
    expect(lambda: model.execute(tasks, delta, fault=(1, 16)), "NC_DMA_ERROR")
    assert model.history == [("dma_error", 1, 16)]
    assert model.read(tasks[0].target.address, 16) == initial[:16]
    expect(lambda: model.output(Event(model.generation, 1), n), "NC_STALE")
    model.reset()
    model.put(HBF, initial)
    second = model.execute(tasks, delta)
    expect(lambda: model.output(ticket, n), "NC_STALE")
    assert model.output(second, n) == expected
    contract["negative"] = [code for _, code in diagnostics] + ["NC_DMA_ERROR", "NC_STALE"]
    contract["boundaries"] = check_model_boundaries()
    print("PASS DMA model boundaries: 12 shapes, 5 rejections, 6 partial faults")
    if args.coralnpu is None:
        build_kernel(args.sdk, out, step)
    else:
        firmware = pinned_firmware(args.coralnpu, out)
        # Include the generated plan in a real translation unit for the firmware build.
        native = out / "guide-controller.c"
        native.write_text((HERE / "controller.c").read_text() + '\n#include "plan.inc"\n'
            'uint32_t run_generated_plan(uint32_t entry) {\n'
            f'  return run_plan(generated_plan, {len(tasks)}u, entry, {n}u, {step["grid"][0]}u, 100000u);\n'
            '}\n')
        subprocess.run([args.sdk / "bin/clang", "--target=riscv32-unknown-elf", "-march=rv32im",
                        "-mabi=ilp32", "-ffreestanding", "-Wall", "-Werror", "-O2", "-I", firmware,
                        "-c", native, "-o", out / "controller-rv32.o"], check=True)
        build_images(args.sdk, firmware, native, out, step)
    (out / "summary.json").write_text(json.dumps(contract, indent=2) + "\n")
    print("PASS ch09: DMA model, preflight/recovery tests, and Triton-derived Coral ELF")


if __name__ == "__main__":
    main()
