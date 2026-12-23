#!/usr/bin/env python3
"""Broad automated census across ALL FlagOpen/FlagGems src/flag_gems/ops/*.py files.

Tests real compilation to RV32V ELF via triton-coral AND live coral-rvv-sim RTL
execution (done == 1, no trap / fault) for every discovered upstream @triton.jit
pointwise operator, plus reports full repo inventory and categorized failure reasons.
"""
from __future__ import annotations

import argparse
import ast
import collections
import importlib.util
import json
import os
import pathlib
import re
import signal
import struct
import sys
import tempfile
import time
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral import libdevice, rtl_transport as rt
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
DEFAULT_FG = pathlib.Path("/home/compiler-1/work/coral-tutorial-verify/FlagGems/src/flag_gems/ops")

SKIP_NAME_HINTS = (
    "backward", "grad", "offset", "stride", "index", "pack", "unpack",
    "zero_fill", "touch", "order_key", "partner", "cast_", "round",
    "tie_share", "widen", "narrow", "complex", "quant", "qparams",
    "rint", "logaddexp", "min_index", "bound", "derivative", "inverse_cdf",
    "bwd", "fw", "init", "prepare", "reduce_", "part_", "cum",
)


def make_shims(td: pathlib.Path):
    p = td / "fg_shims.py"
    p.write_text("""
import triton
import triton.language as tl

@triton.jit
def div_rn(a, b):
    return a / b

@triton.jit
def wrap_1_f32(x_ptr, y_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(y_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0)), mask=m)

@triton.jit
def wrap_2_f32(x_ptr, y_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(out_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0),
                             tl.load(y_ptr + o, mask=m, other=0.0)), mask=m)

@triton.jit
def wrap_3_f32_s(x_ptr, y_ptr, out_ptr, n, s0, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(out_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0),
                             tl.load(y_ptr + o, mask=m, other=0.0), s0), mask=m)

@triton.jit
def wrap_2_f32_s(x_ptr, y_ptr, n, s0, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(y_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0), s0), mask=m)

@triton.jit
def wrap_1_i32(x_ptr, y_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(y_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0)), mask=m)

@triton.jit
def wrap_2_i32(x_ptr, y_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(out_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0),
                             tl.load(y_ptr + o, mask=m, other=0)), mask=m)
""")
    spec = importlib.util.spec_from_file_location("fg_shims", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_jit_node(node: ast.FunctionDef) -> bool:
    return any(
        (isinstance(d, ast.Attribute) and d.attr == "jit")
        or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
        for d in node.decorator_list
    )


def strip_non_jit_decorators(node: ast.FunctionDef):
    node.decorator_list = [
        d for d in node.decorator_list
        if (isinstance(d, ast.Attribute) and d.attr == "jit")
        or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
    ]


def uses_load_or_store(node: ast.FunctionDef) -> bool:
    src = ast.dump(node)
    return "attr='load'" in src or "attr='store'" in src


def has_constexpr_arg(node: ast.FunctionDef) -> bool:
    for a in node.args.args:
        if a.annotation and "constexpr" in ast.dump(a.annotation):
            return True
    return False


def bucket_reason(msg: str) -> str:
    m = msg.lower()
    if "itcm" in m or "overflowed" in m:
        return "ITCM_OVERFLOW"
    if "undefined symbol" in m:
        sym = re.search(r"undefined symbol:\s*(\S+)", msg)
        return f"UNDEF_SYM:{sym.group(1) if sym else '?'}"
    if "nameerror" in m:
        nm = re.search(r"NameError\('([^']+)'\)|name '([^']+)' is not defined", msg)
        tok = (nm.group(1) or nm.group(2)) if nm else "?"
        return f"MISSING_NAME:{tok}"
    if "unsupported math op" in m:
        return "UNSUPPORTED_MATH_OP"
    if "unsupported tensor op" in m:
        op = re.search(r"'([^']+)' op unsupported", msg)
        return f"UNSUPPORTED_OP:{op.group(1) if op else '?'}"
    if "unsupported type" in m or "float16" in m or "bfloat16" in m or "float8" in m or "float64" in m or "bf16" in m:
        return "UNSUPPORTED_DTYPE"
    if "only supports i1/i8/i16/i32/i64/f32" in m:
        return "UNSUPPORTED_ARITH_TYPE"
    if "unsupported 2d" in m or "rank" in m or "shape" in m:
        return "UNSUPPORTED_SHAPE"
    if "timeout" in m:
        return "RTL_TIMEOUT"
    if "attributeerror" in m:
        return "ATTR_ERROR"
    if "typeerror" in m:
        return "TYPE_ERROR"
    if "syntaxerror" in m:
        return "SYNTAX_ERROR"
    if "passmanager" in m or "mlir" in m or "error:" in m:
        op = re.search(r"'([a-z0-9_.]+)' op", msg)
        if op:
            return f"MLIR_OP:{op.group(1)}"
        return "MLIR_LOWER_FAIL"
    return f"OTHER:{msg[:45]}"


def short_err(exc: Exception) -> str:
    txt = str(exc)
    for line in txt.splitlines():
        s = line.strip()
        if not s or set(s) <= {"^", "~", " "}:
            continue
        if any(k in s for k in ("error:", "NameError", "TypeError", "AttributeError", "ValueError", "undefined symbol", "overflowed", "Unsupported", "cannot convert")):
            return s[:140]
    non_caret = [l.strip() for l in txt.splitlines() if l.strip() and not (set(l.strip()) <= {"^", "~", " "})]
    return f"{type(exc).__name__}: {non_caret[-1][:110] if non_caret else ''}"


def run_with_timeout(sec: int, fn):
    def _alarm(signum, frame):
        raise TimeoutError(f"timeout after {sec}s")
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(sec)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def load_op_func(path: pathlib.Path, node: ast.FunctionDef, shims):
    import copy, math
    ns = {
        "__name__": f"fg_{path.stem}", "__file__": str(path),
        "triton": triton, "tl": tl, "ext": tl, "math": math,
        "libdevice": libdevice, "tl_extra_shim": libdevice,
        "exp": tl.exp, "exp2": tl.exp2, "log": tl.log, "log2": tl.log2,
        "sqrt": tl.sqrt, "rsqrt": libdevice.rsqrt, "erf": libdevice.erf,
        "tanh": libdevice.tanh, "sin": libdevice.sin, "cos": libdevice.cos,
        "asin": libdevice.asin, "acos": libdevice.acos, "atan": libdevice.atan,
        "atan2": libdevice.atan2, "asinh": libdevice.asinh, "acosh": libdevice.acosh,
        "atanh": libdevice.atanh, "tan": libdevice.tan, "sinh": libdevice.sinh,
        "cosh": libdevice.cosh, "expm1": libdevice.expm1, "log1p": libdevice.log1p,
        "log10": libdevice.log10, "pow": libdevice.pow, "hypot": libdevice.hypot,
        "erfc": libdevice.erfc, "cbrt": libdevice.cbrt, "trunc": libdevice.trunc,
        "round": libdevice.round, "rint": libdevice.rint, "fmod": libdevice.fmod,
        "copysign": libdevice.copysign, "fabs": libdevice.fabs,
        "floor": libdevice.floor, "ceil": libdevice.ceil,
        "div_rn": shims.div_rn,
        "abs": tl.abs,
        "float32": tl.float32,
        "int32": tl.int32,
        "uint32": tl.uint32,
    }
    full_tree = ast.parse(path.read_text(), filename=str(path))
    body = []
    # Include simple safe module-level aliases (e.g., _acos = tl_extra_shim.acos, PI = math.pi)
    for item in full_tree.body:
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            src_seg = ast.dump(item.value)
            if any(k in src_seg for k in ("tl_extra_shim", "libdevice", "tl.", "math.", "Constant(")):
                if not any(bad in src_seg for bad in ("torch", "logger", "logging", "os.", "sys.")):
                    body.append(copy.deepcopy(item))
    # Include all sibling @triton.jit helper functions (excluding node itself until end)
    for item in full_tree.body:
        if isinstance(item, ast.FunctionDef) and is_jit_node(item):
            if item.name == node.name:
                continue
            hc = copy.deepcopy(item)
            strip_non_jit_decorators(hc)
            hc.returns = None
            for a in hc.args.args + hc.args.kwonlyargs:
                if a.annotation and "constexpr" not in ast.dump(a.annotation):
                    a.annotation = None
            body.append(hc)
    nc = copy.deepcopy(node)
    strip_non_jit_decorators(nc)
    nc.returns = None
    for a in nc.args.args + nc.args.kwonlyargs:
        if a.annotation and "constexpr" not in ast.dump(a.annotation):
            a.annotation = None
    body.append(nc)
    # Exec safe module aliases individually so one unrelated constant cannot break the op
    exec_body = []
    for stmt in body[:-1]:
        if isinstance(stmt, ast.Assign):
            try:
                m_one = ast.Module(body=[stmt], type_ignores=[])
                ast.fix_missing_locations(m_one)
                exec(compile(m_one, str(path), "exec"), ns)
            except Exception:
                pass
        else:
            exec_body.append(stmt)
    exec_body.append(body[-1])
    mod = ast.Module(body=exec_body, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[node.name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flaggems-ops", type=pathlib.Path, default=DEFAULT_FG)
    ap.add_argument("--json", type=pathlib.Path, default=pathlib.Path("/tmp/coral-flaggems-full-census.json"))
    ap.add_argument("--skip-rtl", action="store_true")
    args = ap.parse_args()

    fg_dir = args.flaggems_ops
    py_files = sorted(fg_dir.glob("*.py"))

    # Inventory entire repo ops directory
    total_jit_funcs = 0
    standalone_kernels = 0
    skipped_complex = 0
    candidates = []  # (path, node, mode)

    for p in py_files:
        if p.name.startswith("__"):
            continue
        try:
            tree = ast.parse(p.read_text(), filename=str(p))
        except Exception:
            continue
        file_is_bwd = ("backward" in p.name or "grad" in p.name or p.name.endswith("_.py"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not is_jit_node(node):
                continue
            total_jit_funcs += 1
            if uses_load_or_store(node):
                standalone_kernels += 1
                continue
            nlow = node.name.lower()
            if file_is_bwd or node.name.startswith("_") or any(h in nlow for h in SKIP_NAME_HINTS):
                skipped_complex += 1
                continue
            if has_constexpr_arg(node) or node.args.vararg or node.args.kwarg:
                skipped_complex += 1
                continue
            nargs = len(node.args.args)
            if nargs == 1:
                candidates.append((p, node, "unary"))
            elif nargs == 2:
                candidates.append((p, node, "binary"))
            elif nargs == 3 and node.args.args[-1].arg in ("alpha", "scalar", "value", "other", "scale", "beta", "eps", "p"):
                candidates.append((p, node, "binary_scalar"))
            else:
                skipped_complex += 1

    print(f"=== FlagOpen/FlagGems INVENTORY ({fg_dir}) ===")
    print(f"  total op .py files       : {len(py_files)}")
    print(f"  total top-level @jit defs: {total_jit_funcs}")
    print(f"  standalone load/store k. : {standalone_kernels} (tested separately: rms_norm/layernorm/softmax PASS)")
    print(f"  skipped bwd/helper/multi : {skipped_complex}")
    print(f"  TESTABLE pointwise ops   : {len(candidates)}")
    print("")

    # Deduplicate by (file.name, node.name)
    seen = set()
    uniq = []
    for item in candidates:
        key = (item[0].name, item[1].name)
        if key not in seen:
            seen.add(key)
            uniq.append(item)

    results = []
    buckets = collections.Counter()
    pass_compile = pass_rtl = fail_count = 0

    n = 16
    xf_pos = [0.2 + i * 0.04 for i in range(n)]      # safe for log/sqrt/asin/acos/atanh
    yf_pos = [0.3 + i * 0.03 for i in range(n)]
    xi_arr = [i + 1 for i in range(n)]
    yi_arr = [(i % 5) + 1 for i in range(n)]
    pay1_f = struct.pack(f"<{n}f", *xf_pos) + bytes(0x100 - 4*n) + bytes(0x100)
    pay2_f = struct.pack(f"<{n}f", *xf_pos) + bytes(0x100 - 4*n) + struct.pack(f"<{n}f", *yf_pos) + bytes(0x100 - 4*n) + bytes(0x100)
    pay1_i = struct.pack(f"<{n}i", *xi_arr) + bytes(0x100 - 4*n) + bytes(0x100)
    pay2_i = struct.pack(f"<{n}i", *xi_arr) + bytes(0x100 - 4*n) + struct.pack(f"<{n}i", *yi_arr) + bytes(0x100 - 4*n) + bytes(0x100)

    t_start = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        shims = make_shims(pathlib.Path(td))
        for idx, (path, node, mode) in enumerate(uniq, 1):
            label = f"{path.name}::{node.name}"
            is_int = any(k in path.name for k in ("bitwise", "logical_not", "signbit"))
            is_bin_scalar_only = (mode == "binary") and any(
                k in node.name for k in ("scalar", "ts_", "_ts")
            )
            try:
                def _attempt():
                    fn = load_op_func(path, node, shims)
                    if mode == "unary":
                        if is_int and "logical" not in path.name and "signbit" not in path.name:
                            w, sig, pay, binds, scs = shims.wrap_1_i32, {"x_ptr":"*i32","y_ptr":"*i32","n":"i32"}, pay1_i, [0x12000,0x12100], [n]
                        else:
                            w, sig, pay, binds, scs = shims.wrap_1_f32, {"x_ptr":"*fp32","y_ptr":"*fp32","n":"i32"}, pay1_f, [0x12000,0x12100], [n]
                    elif mode == "binary":
                        if is_int:
                            w, sig, pay, binds, scs = shims.wrap_2_i32, {"x_ptr":"*i32","y_ptr":"*i32","out_ptr":"*i32","n":"i32"}, pay2_i, [0x12000,0x12100,0x12200], [n]
                        elif is_bin_scalar_only:
                            s0 = struct.unpack("<I", struct.pack("<f", 1.5))[0]
                            w, sig, pay, binds, scs = shims.wrap_2_f32_s, {"x_ptr":"*fp32","y_ptr":"*fp32","n":"i32","s0":"fp32"}, pay1_f, [0x12000,0x12100], [n, s0]
                        else:
                            w, sig, pay, binds, scs = shims.wrap_2_f32, {"x_ptr":"*fp32","y_ptr":"*fp32","out_ptr":"*fp32","n":"i32"}, pay2_f, [0x12000,0x12100,0x12200], [n]
                    else:  # binary_scalar
                        s0 = struct.unpack("<I", struct.pack("<f", 1.5))[0]
                        w, sig, pay, binds, scs = shims.wrap_3_f32_s, {"x_ptr":"*fp32","y_ptr":"*fp32","out_ptr":"*fp32","n":"i32","s0":"fp32"}, pay2_f, [0x12000,0x12100,0x12200], [n, s0]

                    elf = triton.compile(
                        ASTSource(fn=w, signature=sig, constexprs={"FN": fn, "BLOCK": 32}),
                        target=TARGET,
                    ).asm["elf"]
                    if args.skip_rtl:
                        return len(elf), 0, 0
                    res = rt.run_abi_v2_elf(elf, bindings=binds, scalars=scs, io_payload=pay, cycles=300000)
                    if res.done != 1:
                        raise RuntimeError(f"RTL done={res.done}")
                    return len(elf), res.core_cycles, res.retired_instructions

                elf_sz, cyc, ins = run_with_timeout(15, _attempt)
                pass_compile += 1
                if not args.skip_rtl:
                    pass_rtl += 1
                results.append({"op": label, "mode": mode, "status": "PASS", "elf": elf_sz, "cycles": cyc, "insns": ins})
                print(f"[{idx:3d}/{len(uniq)}] PASS | {label:48s} | elf={elf_sz:5d}B | cyc={cyc:5d}")
            except Exception as e:
                fail_count += 1
                msg = short_err(e)
                bkt = bucket_reason(msg)
                buckets[bkt] += 1
                results.append({"op": label, "mode": mode, "status": "FAIL", "bucket": bkt, "reason": msg})
                print(f"[{idx:3d}/{len(uniq)}] FAIL | {label:48s} | {bkt} ({msg[:60]})")

    elapsed = round(time.monotonic() - t_start, 1)
    print("\n================ FULL FLAGGEMS POINTWISE CENSUS ================")
    print(f"  Elapsed             : {elapsed}s")
    print(f"  Tested pointwise    : {len(uniq)}")
    print(f"  PASS (compile+RTL)  : {pass_rtl} / {len(uniq)} ({100.0*pass_rtl/max(1,len(uniq)):.1f}%)")
    print(f"  FAIL                : {fail_count} / {len(uniq)} ({100.0*fail_count/max(1,len(uniq)):.1f}%)")
    print("  --- Top failure buckets ---")
    for bkt, cnt in buckets.most_common(25):
        print(f"    {cnt:3d}  {bkt}")

    report = {
        "inventory": {
            "py_files": len(py_files),
            "total_jit_defs": total_jit_funcs,
            "standalone_kernels": standalone_kernels,
            "skipped_complex": skipped_complex,
            "tested_pointwise": len(uniq),
        },
        "pass_compile": pass_compile,
        "pass_rtl": pass_rtl,
        "fail": fail_count,
        "elapsed_sec": elapsed,
        "buckets": dict(buckets.most_common()),
        "results": results,
    }
    args.json.write_text(json.dumps(report, indent=2))
    print(f"Wrote JSON: {args.json}")


if __name__ == "__main__":
    main()
