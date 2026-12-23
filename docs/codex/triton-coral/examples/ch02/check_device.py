"""Run and check Chapter 2 scalar cases on the patched core0 RTL simulator."""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

EXAMPLES = Path(__file__).resolve().parents[1]
if str(EXAMPLES) not in sys.path:
    sys.path.insert(1, str(EXAMPLES))

from suite import cases
STEMS = {1: "add1", 7: "add7", -5: "add_neg5"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word(value):
    return value & 0xffffffff


def signed(value):
    return value - (1 << 32) if value >= (1 << 31) else value


def run_case(repo, firmware, sdk, sim, compiled, case, case_dir):
    env = dict(os.environ, PYTHONPATH=str(EXAMPLES))
    subprocess.run([sys.executable, "-B", repo / "third_party/coral/tools/build_scalar_boot.py",
                    case["id"], compiled, case_dir], env=env, check=True)
    controller = case_dir / "controller.elf"
    boot = case_dir / "controller.bin"
    subprocess.run(
        [sdk / "clang", "--target=riscv32-unknown-elf", "-march=rv32im", "-mabi=ilp32",
         "-O2", "-mno-relax", "-ffreestanding", "-fno-stack-protector", "-nostdlib",
         "-ffunction-sections", "-fdata-sections", f"--ld-path={sdk / 'ld.lld'}",
         f"-Wl,--gc-sections,--no-undefined,-T,{firmware / 'link.ld'}",
         f"-I{firmware}", f"-I{case_dir}", firmware / "start.S",
         firmware / "runtime.c", firmware / "triton_scalar.c", "-o", controller],
        check=True,
    )
    subprocess.run([sdk / "llvm-objcopy", "-O", "binary", controller, boot], check=True)
    count = read_json(case_dir / "jobs.json")["count"]
    with (case_dir / "readback.json").open("w", encoding="utf-8") as readback:
        subprocess.run([sim, "--boot", boot, "--scalar-jobs", str(count),
                        "--max-cycles", "2000000"], stdout=readback, timeout=120, check=True)


def check_readback(case, compiled, case_dir):
    readback = case_dir / "readback.json"
    observed = read_json(readback)
    launches = 0 if case["error"] else len(case["steps"])
    assert observed["core_mask"] == int(launches > 0), (case["id"], observed)
    assert observed["launches"] == launches, (case["id"], observed)
    evidence = []
    for seq, (row, step) in enumerate(zip(observed["rows"], case["steps"], strict=True), 1):
        x = step["buffers"]["X"]["values"][0]
        if case["error"]:
            assert case["error"] == "NC_ABI_VERSION"
            y = step["buffers"]["Y"]["values"][0]
        else:
            y = step["expected"]["Y"][0]
        expected = [seq, seq if launches else 0, int(bool(case["error"])),
                    word(x), word(y), 0xa5a5a5a5, 0x5a5a5a5a, int(launches > 0)]
        assert row == expected, (case["id"], row, expected)

        frame = case_dir / f"frame-{seq}.bin"
        data = frame.read_bytes()
        assert len(data) == 68 and struct.unpack_from("<I", data)[0] == word(case.get("abi_version", 2))
        stem = "copy" if step["kernel"] == "scalar_copy" else STEMS[step["constants"]["DELTA"]]
        manifest_path = case_dir / stem / "manifest.json"
        manifest = read_json(manifest_path)
        assert digest(compiled / f"{stem}.elf") == manifest["elf_sha256"]
        for segment in manifest["segments"]:
            assert digest(manifest_path.parent / segment["image"]) == segment["sha256"]

        evidence.append({
            "seq": seq, "launches": row[1], "status": case["error"] or "OK",
            "input": signed(row[3]), "actual": signed(row[4]), "expected": y,
            "done": row[7], "frame_sha256": digest(frame),
            "ttir_sha256": digest(compiled / f"{stem}.ttir"),
            "llvm_ir_sha256": digest(compiled / f"{stem}.ll"),
            "elf_sha256": manifest["elf_sha256"], "manifest_sha256": digest(manifest_path),
        })
    if case["id"] == "S1.reload":
        assert evidence[0]["elf_sha256"] == evidence[2]["elf_sha256"]
        assert evidence[0]["elf_sha256"] != evidence[1]["elf_sha256"]
    return {
        "controller_sha256": digest(case_dir / "controller.bin"),
        "readback_sha256": digest(readback), "launches": launches, "invocations": evidence,
    }


def run_cases(repo, chip, sdk, sim, output, case_ids):
    firmware = chip / "experiments/multicore/die/firmware"
    compiled = output / "compiled"
    kernel_sdk = read_json(compiled / "compiler.json")
    summary = {
        "chapter": "S1", "mode": "aot", "opt_level": kernel_sdk["opt_level"],
        "simulator": str(sim), "simulator_sha256": digest(sim), "kernel_sdk": kernel_sdk,
        "controller_clang": subprocess.check_output([sdk / "clang", "--version"],
                                                    text=True).splitlines()[0],
        "kernel_source_sha256": digest(EXAMPLES / "kernels/s1_scalar.py"),
        "cases": {},
    }
    catalog = {case["id"]: case for case in cases()}
    for case_id in case_ids:
        case_dir = output / "runs" / case_id
        run_case(repo, firmware, sdk, sim, compiled, catalog[case_id], case_dir)
        result = check_readback(catalog[case_id], compiled, case_dir)
        print(f"{case_id} PASS {[row['actual'] for row in result['invocations']]}")
        summary["cases"][case_id] = result
    summary["status"] = "PASS"
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
