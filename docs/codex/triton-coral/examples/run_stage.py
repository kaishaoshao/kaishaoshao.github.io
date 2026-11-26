"""Run tutorial cases through a user-supplied Coral adapter; missing evidence fails."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import uuid

from suite import STAGE_ORDER, cases, coverage_case_ids
from access import select_cases
from kernels import source_sha256
from trace_contract import check_trace

HERE = Path(__file__).resolve().parent
IEEE_FORMATS = {
    "f32": (32, 0x7F800000, 0x007FFFFF),
    "bf16": (16, 0x7F80, 0x007F),
}
INSTRUCTION_LINE = re.compile(
    r"^[ \t]*([0-9a-fA-F]+):[ \t]+"
    r"((?:[0-9a-fA-F]{2}[ \t]+){2,8}|[0-9a-fA-F]{4,16}[ \t]+)"
    r"([a-zA-Z_][\w.]*)\b"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request_for(case, nonce=None):
    request = copy.deepcopy(case)
    for item in request["steps"]:
        for name, buffer in item["buffers"].items():
            if buffer.get("encoding") == "ieee_bits":
                require(buffer["dtype"] in IEEE_FORMATS, "invalid IEEE bits dtype: " + name)
                width = IEEE_FORMATS[buffer["dtype"]][0]
                for value in buffer["values"]:
                    require(type(value) is int and 0 <= value < (1 << width),
                            "invalid IEEE input bit pattern: " + name)
        item["output_bindings"] = list(item.pop("expected"))
    request.setdefault("abi_version", 2)
    request.update(protocol=2, nonce=nonce or uuid.uuid4().hex, pipeline="current-mainline",
                   kernel_source_sha256=source_sha256())
    encoded = json.dumps(request, sort_keys=True, allow_nan=False).encode()
    request["request_sha256"] = digest(encoded)
    return request


def require(condition, message):
    if not condition:
        raise ValueError(message)


def artifact(records, name, root):
    require(name in records, "missing artifact: " + name)
    record = records[name]
    path = (root / record["path"]).resolve()
    require(path.is_relative_to(root.resolve()), "artifact escapes case directory")
    data = path.read_bytes()
    require(bool(data), "empty artifact: " + name)
    require(digest(data) == record["sha256"], "artifact hash mismatch: " + name)
    return data


def check_elf(data):
    require(len(data) >= 52 and data[:7] == b"\x7fELF\x01\x01\x01", "not ELF32 little endian")
    header = struct.unpack_from("<HHIIIIIHHHHHH", data, 16)
    kind, machine, version, entry, offset = header[:5]
    phsize, phcount = header[8:10]
    require(kind == 2 and machine == 243 and version == 1, "not a static RISC-V executable")
    require(phsize == 32 and phcount > 0 and offset >= 52, "invalid program header table")
    require(offset + phsize * phcount <= len(data), "truncated program headers")
    executable = []
    for index in range(phcount):
        typ, pos, va, pa, filesz, memsz, flags, align = struct.unpack_from("<IIIIIIII", data, offset + index * phsize)
        require(typ not in (2, 3), "dynamic/interpreter segment is outside the first static ABI")
        if typ != 1:
            continue
        require(filesz <= memsz and pos + filesz <= len(data), "invalid load segment")
        require(va + memsz <= 1 << 32 and pa + memsz <= 1 << 32, "segment address overflow")
        require(align in (0, 1) or (align & (align - 1) == 0 and (va - pos) % align == 0), "invalid segment alignment")
        if flags & 1 and filesz:
            executable.append((va, pos, filesz))
    require(any(va <= entry < va + size for va, _, size in executable),
            "entry is not inside a file-backed executable load segment")
    return executable


def check_executed_instructions(elf, executable, disassembly, trace, checks):
    """Tie the adapter's locked-SDK disassembly to the file bytes and executed PCs."""
    listing = {}
    for line in disassembly.decode("utf-8").splitlines():
        match = INSTRUCTION_LINE.match(line)
        if not match:
            continue
        pc, raw, mnemonic = match.groups()
        fields = raw.split()
        if len(fields) == 1:
            # LLVM prints a RISC-V instruction word in numeric (little-endian) order.
            if len(fields[0]) % 2:
                continue
            encoding = int(fields[0], 16).to_bytes(len(fields[0]) // 2, "little")
        else:
            encoding = bytes.fromhex(raw)
        pc = int(pc, 16)
        previous = listing.setdefault(pc, (encoding, mnemonic))
        require(previous == (encoding, mnemonic), f"conflicting disassembly at PC 0x{pc:x}")

    launches = {event["id"] for event in trace["events"] if event["kind"] == "launch"}
    matched = {feature: set() for feature in checks}
    for event in trace["events"]:
        feature = event["kind"]
        if feature not in checks:
            continue
        pc = event["pc"]
        require(pc in listing, f"executed PC 0x{pc:x} missing from ELF disassembly")
        encoding, mnemonic = listing[pc]
        offsets = [pos + pc - base for base, pos, size in executable
                   if base <= pc and pc + len(encoding) <= base + size]
        require(len(offsets) == 1, f"executed PC 0x{pc:x} is outside a unique file-backed executable segment")
        offset = offsets[0]
        require(elf[offset:offset + len(encoding)] == encoding,
                f"disassembly bytes differ from ELF at PC 0x{pc:x}")
        if mnemonic in checks[feature]:
            matched[feature].add(event["launch"])
    for feature, allowed in checks.items():
        missing = sorted(launches - matched[feature])
        require(not missing, f"missing executed {feature} opcode {', '.join(allowed)} in launches {', '.join(missing)}")


def check_values(actual, expected, tolerance=None, *, buffers=None):
    require(set(actual) == set(expected), "output binding set differs")
    for binding, values in expected.items():
        observed = actual[binding]
        require(len(observed) == len(values), "output length differs: " + binding)
        spec = buffers.get(binding, {}) if buffers else {}
        for index, (got, want) in enumerate(zip(observed, values)):
            if spec.get("encoding") == "ieee_bits":
                width, exponent, fraction = IEEE_FORMATS[spec["dtype"]]
                require(type(got) is int and 0 <= got < (1 << width),
                        f"{binding}[{index}]: invalid IEEE output bit pattern")
                if want == {"class": "nan"}:
                    equal = (got & exponent) == exponent and (got & fraction) != 0
                else:
                    equal = type(want) is int and got == want
            elif type(want) is int:
                equal = type(got) is int and got == want
            else:
                tol = tolerance or {"rtol": 0.0, "atol": 0.0}
                equal = (type(got) in (int, float) and math.isfinite(got) and
                         math.isclose(got, want, rel_tol=tol["rtol"], abs_tol=tol["atol"]))
            require(equal, f"{binding}[{index}]: {got!r} != {want!r}")


def g9_report(plan, results):
    passing = {item["id"] for item in results if item["status"] == "pass"}
    rows = []
    for row in plan["single_core_coverage"]:
        required = coverage_case_ids(row)
        pending = plan["single_core_pending"][row[0]]
        missing = [case_id for case_id in required if case_id not in passing]
        rows.append({"coverage": row[0], "required_cases": required, "missing_cases": missing,
                     "pending": pending, "status": "pass" if required and not (missing or pending) else "incomplete"})
    ready = bool(rows) and all(row["status"] == "pass" for row in rows)
    return {"gate": "G9", "status": "pass" if ready else "incomplete", "coverage": rows}


def verify_response(case, request, response, root):
    require(response.get("protocol") == 2, "response protocol mismatch")
    require(response.get("nonce") == request["nonce"] and
            response.get("request_sha256") == request["request_sha256"], "stale or mismatched response")
    records = response.get("artifacts", {})
    build = json.loads(artifact(records, "build", root))
    require(all(isinstance(build.get(k), str) and build[k].strip() for k in
                ("triton_commit", "llvm_commit", "coral_commit", "abi", "target")), "incomplete build identity")
    require(build.get("kernel_source_sha256") == request["kernel_source_sha256"], "source identity differs")
    require(build.get("pipeline") == request["pipeline"], "regression did not use the current mainline")
    if case["mode"] in ("aot", "jit"):
        require(build.get("abi_version") in (2, 3) if case["error"] == "NC_ABI_VERSION" else
                build.get("abi_version") == request["abi_version"], "runtime ABI does not match the request")
    if case["error"]:
        require(response.get("status") == "error", "expected a diagnostic")
        diagnostic = response.get("diagnostic", {})
        require(diagnostic.get("code") == case["error"] and bool(diagnostic.get("message")) and
                bool(diagnostic.get("stage")), "wrong/incomplete diagnostic")
        trace = json.loads(artifact(records, "trace", root))
        require(trace.get("protocol") == 2, "trace protocol must be 2")
        if case["error"] == "NC_DMA_ERROR":
            require(any(e["kind"] == "dma_error" and e["completed_bytes"] > 0 for e in trace["events"]),
                    "missing injected partial DMA failure")
            require(response.get("quiescent") is True, "failed resources have not stopped")
            recovery = json.loads(artifact(records, "recovery", root))
            require(recovery.get("old_handles_invalid") is True and recovery.get("restart_verified") is True,
                    "recovery/restart evidence missing")
        else:
            require(not any(e["kind"] in ("launch", "dma", "access") for e in trace["events"]),
                    "invalid request executed work before validation")
        return
    require(response.get("status") == "ok", "adapter reported failure")
    results = response.get("results", [])
    require(len(results) == len(case["steps"]), "missing step results")
    cache_keys = []
    session_id = None
    last_submission = None
    for index, (source, result) in enumerate(zip(case["steps"], results)):
        records = result.get("artifacts", {})
        if not case.get("zero_launch"):
            ttir = artifact(records, "ttir", root).decode()
            require(re.search(r"tt\.func\s+(?:public\s+)?@" + re.escape(source["kernel"]) + r"\b", ttir) is not None,
                    "TTIR does not contain the source kernel")
            require("tt.return" in ttir, "TTIR return missing")
            if source["kernel"] == "empty_kernel":
                require("tt.load" not in ttir and "tt.store" not in ttir, "empty kernel unexpectedly accesses memory")
            else:
                require("tt.store" in ttir, "TTIR store missing")
            verification = json.loads(artifact(records, "verification", root))
            require(verification.get("ttir") is True, "TTIR verifier did not pass")
        if case["mode"] == "frontend":
            continue
        if case["mode"] == "ir":
            lowered = artifact(records, "llvm_dialect", root).decode()
            require("llvm.func" in lowered and "llvm.return" in lowered and "tt.func" not in lowered,
                    "LLVM dialect checkpoint is incomplete")
            require(verification.get("llvm_dialect") is True, "LLVM dialect verifier did not pass")
            continue
        require(result.get("execution") in ("rtl", "device"), "not Coral execution")
        invocation = json.loads(artifact(records, "invocation", root))
        require(invocation.get("protocol") == 2 and invocation.get("backend") == "coral" and
                invocation.get("api") == ("kernel[grid](...)" if case["mode"] == "jit" else "aot_bridge") and
                invocation.get("kernel") == source["kernel"] and invocation.get("grid") == source["grid"] and
                invocation.get("step") == index and invocation.get("request_sha256") == request["request_sha256"],
                "invocation does not prove the requested AOT/JIT route")
        if case.get("same_session"):
            observed = invocation.get("session_id")
            submission = invocation.get("submission_seq")
            require(isinstance(observed, str) and bool(observed) and
                    (session_id is None or observed == session_id), "execution session changed")
            require(type(submission) is int and submission >= 0 and
                    (last_submission is None or submission > last_submission), "submission order is invalid")
            session_id, last_submission = observed, submission
        # A zero grid may return without compiling or launching any ELF.
        if not case.get("zero_launch"):
            elf = artifact(records, "elf", root)
            executable = check_elf(elf)
            require(invocation.get("compiled_elf_sha256") == records["elf"]["sha256"], "invoked ELF differs from compiled ELF")
            artifact(records, "llir", root)
            require(verification.get("llvm") is True and verification.get("elf") is True, "LLVM/ELF checks missing")
        if "structured" in case["features"]:
            structured = artifact(records, "structured", root).decode()
            bufferized = artifact(records, "bufferized", root).decode()
            require("memref" in bufferized or "llvm" in bufferized, "bufferized checkpoint missing")
            if source["kernel"] == "strided_bias":
                require("linalg." in structured, "structured tensor computation missing")
        features = case["features"] + source.get("step_features", [])
        checks = source.get("instruction_checks", {})
        require(set(checks) == set(features) & {"rvv", "zvt"} and all(checks.values()),
                "instruction checks differ from requested feature evidence")
        trace = json.loads(artifact(records, "trace", root))
        check_trace(trace, source, {**case, "features": features})
        if checks:
            require(not case.get("zero_launch"), "zero-grid case cannot require an executed opcode")
            check_executed_instructions(elf, executable, artifact(records, "disassembly", root), trace, checks)
        check_values(result.get("outputs", {}), source["expected"], case.get("tolerance"),
                     buffers=source["buffers"])
        if "cache_pattern" in case:
            require(result.get("cache_hit") is case["cache_pattern"][index], "cache hit pattern differs")
            require(bool(result.get("kernel_cache_key")), "cache key missing")
            cache_keys.append(result["kernel_cache_key"])
        if case.get("compare_single_buffer"):
            comparison = json.loads(artifact(records, "single_buffer_comparison", root))
            check_values(comparison["outputs"], source["expected"], buffers=source["buffers"])
            require(all(type(comparison.get(k)) is int and comparison[k] > 0 for k in
                        ("single_cycles", "double_cycles")), "comparison cycle counters missing")
    if cache_keys:
        require(cache_keys[0] == cache_keys[1] and cache_keys[1] != cache_keys[2], "specialization cache identity differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGE_ORDER, required=True)
    parser.add_argument("--cumulative", action="store_true")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--case", action="append", default=[], help="select an exact case ID; repeat to select several")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--emit-only", action="store_true", help="write adapter requests without compiling or executing")
    parser.add_argument("--adapter", type=Path, help="Python script: --request FILE --response FILE")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--capabilities", type=Path, help="optional per-target JSON manifest with validated_capabilities")
    parser.add_argument("--require-g9", action="store_true",
                        help="fail a full S9 regression unless every G9 coverage item is closed")
    args = parser.parse_args()
    full_g9 = args.stage == "S9" and args.cumulative and not args.case
    if args.require_g9 and (not full_g9 or args.list or args.emit_only):
        parser.error("--require-g9 needs a full --stage S9 --cumulative device run")
    plan = json.loads((HERE / "coverage_config.json").read_text(encoding="utf-8"))
    if args.capabilities:
        capabilities = json.loads(args.capabilities.read_text(encoding="utf-8"))["validated_capabilities"]
    else:
        capabilities = plan["testing"]["validated_capabilities"]
    selected = select_cases(cases(), args.stage, cumulative=args.cumulative, ids=args.case,
                            include_optional=args.include_optional, validated=capabilities)
    if args.list:
        print(json.dumps([{k: c[k] for k in ("id", "mode", "features", "error")} for c in selected], indent=2))
        return 0
    if not args.output:
        parser.error("--output is required for requests and execution evidence")
    if not args.emit_only and (not args.adapter or not args.adapter.is_file()):
        parser.error("real runs require --adapter existing_script.py and --output directory; no fallback is provided")
    require(args.timeout > 0, "timeout must be positive")
    run_dir = args.output.resolve() / uuid.uuid4().hex
    run_dir.mkdir(parents=True)
    summary = []
    for case in selected:
        root = run_dir / case["id"]; root.mkdir()
        request = request_for(case)
        request_path, response_path = root / "request.json", root / "response.json"
        request_path.write_text(json.dumps(request, indent=2, allow_nan=False), encoding="utf-8")
        if args.emit_only:
            summary.append({"id": case["id"], "mode": case["mode"], "status": "prepared"})
            print("PREPARED", case["id"], "[no compilation or execution]")
            continue
        with (root / "adapter.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run([sys.executable, str(args.adapter.resolve()), "--request", str(request_path),
                                        "--response", str(response_path)], stdout=log, stderr=subprocess.STDOUT,
                                       timeout=args.timeout, check=False)
        require(completed.returncode == 0, f"adapter failed for {case['id']}; see {root / 'adapter.log'}")
        verify_response(case, request, json.loads(response_path.read_text(encoding="utf-8")), root)
        summary.append({"id": case["id"], "mode": case["mode"], "status": "pass"})
        print("PASS", case["id"], "[" + case["mode"] + "]")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Requests only:" if args.emit_only else "Evidence:", run_dir)
    if full_g9:
        gate = g9_report(plan, summary)
        (run_dir / "g9.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        incomplete = sum(row["status"] != "pass" for row in gate["coverage"])
        print(f"G9 {gate['status'].upper()}: {incomplete} coverage rows still open")
        if args.require_g9 and gate["status"] != "pass":
            return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, TypeError, subprocess.TimeoutExpired) as error:
        print("FAIL:", error, file=sys.stderr)
        sys.exit(1)
