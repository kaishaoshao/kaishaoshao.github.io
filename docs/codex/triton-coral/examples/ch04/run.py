"""Run real Triton JIT and RV32 instructions for selected ch04 examples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(EXAMPLES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--qemu", default="qemu-riscv32")
    parser.add_argument("--s2-aot", action="store_true", help="run the Chapter 3 block/mask AOT subset")
    args = parser.parse_args()
    qemu = shutil.which(args.qemu)
    if not qemu:
        parser.error("qemu-riscv32 is required; install qemu-user or pass --qemu")
    args.out.mkdir(parents=True, exist_ok=True)
    chapter = "ch03" if args.s2_aot else "ch04"
    output = Path(tempfile.mkdtemp(prefix=chapter + "-", dir=args.out.resolve()))
    print(f"artifacts: {output}", flush=True)
    os.environ.update(TRITON_CACHE_DIR=str(output / "cache"), TRITON_BACKENDS_IN_TREE="1",
                      TRITON_ALWAYS_COMPILE="0", TRITON_STORE_BINARY_ONLY="0")

    import triton
    from triton import knobs
    from triton.backends import Backend, backends
    from triton.compiler.compiler import ASTSource

    from compiler import make_reference_backend
    from driver import activate_coral, CoralDriver
    from jit_entry import launch
    import kernels
    from kernels.s3_abi import sum_scalars
    from run_stage import request_for
    from runtime_abi import allocate_i32, DeviceBuffer
    from suite import cases
    from transport import QemuTransport

    images = {}
    reference = make_reference_backend(args.sdk.resolve(), output, images)
    backends["coral"] = Backend(reference, CoralDriver)
    all_cases = {case["id"]: case for case in cases()}
    keys = []
    knobs.runtime.jit_post_compile_hook = lambda **event: keys.append(event["key"])

    report = {}
    if args.s2_aot:
        selected = ("S2.abi-grid-tail", "S2.vector-add", "S2.other", "S2.mask.n0.b16",
                    "S2.mask.n37.b16", "S2.mask.n37.b64", "S2.inplace")
    else:
        selected = ("S1.copy.jit", "S2.vector-add.jit", "S2.inplace.jit", "S3.cache",
                    "S3.zero-grid", "S3.abi-v3", "S3.abi-v3.jit", "S3.abi-v3-order",
                    "S3.abi-v3-order.jit", "S3.bad-buffer")
    for case_id in selected:
        case = all_cases[case_id]
        request = request_for(case)
        transport = QemuTransport(qemu, images)
        session = activate_coral(transport)
        rows = []
        for step_index, step in enumerate(request["steps"]):
            buffers = {}
            for name, item in step["buffers"].items():
                if not item.get("alias_of"):
                    buffers[name] = allocate_i32(session, item["values"])
            for name, item in step["buffers"].items():
                if root := item.get("alias_of"):
                    buffers[name] = buffers[root]
            if case_id == "S3.bad-buffer":
                valid = buffers["X"]
                # The binder sees a typed pointer; the launch must reject a non-owned handle.
                buffers["X"] = DeviceBuffer(session, valid.address, valid.length)
            before, key_count = len(transport.launches), len(keys)
            try:
                if case["mode"] == "jit":
                    compiled, invocation = launch(step, buffers, request_sha256=request["request_sha256"],
                                                   step_index=step_index)
                else:
                    fn = getattr(kernels, step["kernel"])
                    constants = step["constants"]
                    signature = {name: "constexpr" if name in constants else "*i32" if name in buffers else "i32"
                                 for name in fn.arg_names}
                    compiled = triton.compile(ASTSource(fn, signature, constexprs=constants),
                                              target=CoralDriver().get_current_target(),
                                              options={"abi_version": request["abi_version"]})
                    arguments = buffers | step["scalars"] | constants
                    # CompiledKernel's launcher takes the full ordered list and packs runtime arguments only.
                    packed = [arguments[name] for name in fn.arg_names]
                    compiled[tuple(step["grid"])](*packed)
                    invocation = {"compiled_elf_sha256": hashlib.sha256(compiled.asm["elf"]).hexdigest()}
            except ValueError as error:
                if case_id != "S3.bad-buffer" or str(error) != "NC_INVALID_BUFFER":
                    raise
                assert len(transport.launches) == before
                rows.append({"diagnostic": str(error), "launches": 0})
                continue
            assert case_id != "S3.bad-buffer"
            actual = {name: buffers[name].read_i32() for name in step["output_bindings"]}
            assert actual == case["steps"][step_index]["expected"], (case_id, actual)
            frames = transport.launches[before:]
            nx, ny, nz = step["grid"]
            expected_grid = [[x, y, z] for z in range(nz) for y in range(ny) for x in range(nx)]
            assert [frame["program_id"] for frame in frames] == expected_grid
            assert all(frame["version"] == request["abi_version"] for frame in frames)
            if frames:
                artifact = output / compiled.metadata.reference_artifact / "coral.elf"
                assert invocation["compiled_elf_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
            if case_id.startswith("S3.abi-v3"):
                assert len(frames[0]["scalars"]) == 6
                assert frames[0]["bindings"] == [buffers["X"].address, buffers["Y"].address]
                assert frames[0]["scalars"] == [
                    case["steps"][step_index]["scalars"][key] & 0xffffffff for key in "ABCDEF"]
            row = {"outputs": actual, "launches": len(frames), "mode": case["mode"]}
            if case["mode"] == "jit":
                row.update(cache_hit=len(keys) == key_count, cache_key=compiled.hash)
            rows.append(row)
        if case_id == "S3.cache":
            assert [item["cache_hit"] for item in rows] == [False, True, False]
            assert rows[0]["cache_key"] == rows[1]["cache_key"] != rows[2]["cache_key"]
        report[case_id] = rows
        print(f"PASS {case_id}", flush=True)

    if not args.s2_aot:
        src = ASTSource(sum_scalars, {"X": "*i32", "Y": "*i32", **dict.fromkeys("ABCDEF", "i32")})
        try:
            triton.compile(src, target=CoralDriver().get_current_target(), options={"abi_version": 2})
        except ValueError as error:
            assert str(error) == "NC_ABI_CAPACITY"
        else:
            raise AssertionError("v2 accepted six scalar arguments")
        report["S3.abi-v2-capacity"] = {"diagnostic": "NC_ABI_CAPACITY", "launches": 0}
        print("PASS S3.abi-v2-capacity", flush=True)
    (output / "summary.json").write_text(json.dumps({"execution": "qemu-user", "cases": report}, indent=2) + "\n")
    print(f"PASS {chapter}: {len(report)} cases (QEMU reference); report: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
