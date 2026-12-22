#!/usr/bin/env python3
"""Real Coral-RVV-Sim RTL operator census: Official Triton + Upstream FlagOpen/FlagGems."""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import tempfile
import time
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral import libdevice, rtl_transport as rt
from triton.backends.coral.abi import pack_frame
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
REPO = pathlib.Path(__file__).resolve().parents[4]
TUT_DIR = REPO / "python" / "tutorials"
DEFAULT_FG = pathlib.Path("/home/compiler-1/work/coral-tutorial-verify/FlagGems/src/flag_gems/ops")
OBJDUMP = pathlib.Path(os.environ.get("CORAL_LLVM_ROOT", "")) / "bin" / "llvm-objdump"
SIZE_BIN = pathlib.Path(os.environ.get("CORAL_LLVM_ROOT", "")) / "bin" / "llvm-size"


def f32_bytes(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def f32_unpack(b, n):
    return list(struct.unpack(f"<{n}f", b[: 4 * n]))


def i32_bytes(vals):
    return struct.pack(f"<{len(vals)}i", *vals)


def i32_unpack(b, n):
    return list(struct.unpack(f"<{n}i", b[: 4 * n]))


def elf_stats(elf: bytes):
    if not OBJDUMP.is_file() or not SIZE_BIN.is_file():
        return 0, 0, []
    with tempfile.TemporaryDirectory() as td:
        ep = pathlib.Path(td) / "k.elf"
        ep.write_bytes(elf)
        sz = subprocess.check_output([str(SIZE_BIN), str(ep)], text=True).splitlines()[1].split()
        dis = subprocess.check_output(
            [str(OBJDUMP), "-d", "--mattr=+m,+f,+zve32f,+zvl128b", str(ep)], text=True
        )
        vops = sorted(set(re.findall(
            r"\b(vfadd\.vv|vfsub\.vv|vfmul\.vv|vfdiv\.vv|vfmacc\.\w+|vfred\w+\.vs|vmerge\.vvm|vmax\.vv|vmin\.vv)\b",
            dis,
        )))
        return int(sz[0]), int(sz[2]), vops


def load_jits_from_file(path: pathlib.Path, want_names: tuple[str, ...]):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want_names:
            node.decorator_list = [
                d for d in node.decorator_list
                if (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            ]
            kept.append(node)
    if not kept:
        return {}
    ns = {
        "__name__": f"census_{path.stem}", "__file__": str(path),
        "triton": triton, "tl": tl, "ext": tl,
        "libdevice": libdevice, "tl_extra_shim": libdevice,
        "exp": tl.exp, "exp2": tl.exp2, "log": tl.log, "log2": tl.log2,
        "sqrt": tl.sqrt, "rsqrt": libdevice.rsqrt, "erf": libdevice.erf,
        "tanh": libdevice.tanh, "sin": libdevice.sin, "cos": libdevice.cos,
        "asin": libdevice.asin, "floor": libdevice.floor, "ceil": libdevice.ceil,
        "div_rn": lambda a, b: a / b,
    }
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def compile_elf(fn, sig, constexprs, opt: str = "2"):
    prev = os.environ.get("CORAL_AOT_OPT")
    os.environ["CORAL_AOT_OPT"] = opt
    try:
        return triton.compile(ASTSource(fn=fn, signature=sig, constexprs=constexprs), target=TARGET).asm["elf"]
    finally:
        if prev is None:
            os.environ.pop("CORAL_AOT_OPT", None)
        else:
            os.environ["CORAL_AOT_OPT"] = prev


def run_v3(elf, ptrs, scalars_u32, buf: bytearray, grid_x: int, base: int = 0x12000, cycles: int = 800000):
    cyc, ins = 0, 0
    for pid in range(grid_x):
        frame = pack_frame(
            3, ptrs, scalars_u32,
            program_id=(pid, 0, 0), grid=(grid_x, 1, 1), core_id=0, done=0x10080,
        )
        patched = rt._patch_elf_with_segments(
            elf, [(0x10000, frame), (0x10080, b"\x00\x00\x00\x00"), (base, bytes(buf))]
        )
        rec, blocks = rt._run_patched_elf(patched, sim=rt._default_rtl_sim(), cycles=cycles)
        done = struct.unpack("<I", rt._read_from_blocks(blocks, 0x10080, 4))[0]
        if done != 1:
            raise RuntimeError(f"done={done} at pid={pid}")
        buf = bytearray(rt._read_from_blocks(blocks, base, len(buf)))
        cyc += rec["core_cycles"]
        ins += rec["retired_instructions"]
    return buf, cyc, ins


def make_wrapper_mod(td: pathlib.Path):
    wp = td / "fg_wrappers.py"
    wp.write_text("""
import triton
import triton.language as tl

@triton.jit
def wrap_unary_f32(x_ptr, y_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(y_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0)), mask=m)

@triton.jit
def wrap_binary_f32(x_ptr, y_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(out_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0),
                             tl.load(y_ptr + o, mask=m, other=0.0)), mask=m)

@triton.jit
def wrap_binary_alpha_f32(x_ptr, y_ptr, out_ptr, n, alpha, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(out_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0.0),
                             tl.load(y_ptr + o, mask=m, other=0.0), alpha), mask=m)

@triton.jit
def wrap_unary_i32(x_ptr, y_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(y_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0)), mask=m)

@triton.jit
def wrap_binary_i32(x_ptr, y_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    m = o < n
    tl.store(out_ptr + o, FN(tl.load(x_ptr + o, mask=m, other=0),
                             tl.load(y_ptr + o, mask=m, other=0)), mask=m)
""")
    import importlib.util
    spec = importlib.util.spec_from_file_location("fg_wrappers", wp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def short_err(exc: Exception) -> str:
    txt = str(exc)
    for line in txt.splitlines():
        s = line.strip()
        if any(k in s for k in ("error:", "NameError", "ValueError", "AssertionError", "Unsupported", "overflowed", "undefined symbol")):
            return s[:120]
    return f"{type(exc).__name__}: {txt.splitlines()[-1][:100] if txt else ''}"


def run_census(fg_dir: pathlib.Path, json_out: pathlib.Path | None):
    results = []

    def record(cat: str, name: str, fn):
        t0 = time.monotonic()
        try:
            elf, err, cyc, ins = fn()
            text_b, bss_b, vops = elf_stats(elf)
            results.append({
                "category": cat, "name": name, "status": "PASS",
                "text": text_b, "bss": bss_b, "elf": len(elf),
                "max_err": err, "cycles": cyc, "insns": ins,
                "vec_compute": vops, "sec": round(time.monotonic() - t0, 2),
            })
            print(f"[PASS] {cat:12s} | {name:38s} | text={text_b:5d}B bss={bss_b:4d}B | err={err:.1e} | cyc={cyc:6d} | vec={','.join(vops) or '-'}")
        except Exception as e:
            msg = short_err(e)
            results.append({
                "category": cat, "name": name, "status": "FAIL",
                "reason": msg, "sec": round(time.monotonic() - t0, 2),
            })
            print(f"[FAIL] {cat:12s} | {name:38s} | {msg}")

    # ========================================================================
    # 1. Official Triton Tutorials (7 kernels LIVE on coral-rvv-sim RTL!)
    # ========================================================================
    def t_off_vadd():
        fn = load_jits_from_file(TUT_DIR / "01-vector-add.py", ("add_kernel",))["add_kernel"]
        elf = compile_elf(fn, {"x_ptr":"*fp32","y_ptr":"*fp32","output_ptr":"*fp32","n_elements":"i32"}, {"BLOCK_SIZE":64})
        x = [i * 0.5 for i in range(37)]; y = [1.0 - i * 0.25 for i in range(37)]
        ref = [a + b for a, b in zip(x, y)]
        pay = f32_bytes(x) + bytes(0x100 - 4*37) + f32_bytes(y) + bytes(0x100 - 4*37) + bytes(0x100)
        res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100, 0x12200], scalars=[37], io_payload=pay)
        got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4*37), 37)
        err = max(abs(a-b) for a, b in zip(got, ref))
        assert res.done == 1 and err < 1e-6, err
        return elf, err, res.core_cycles, res.retired_instructions

    def t_off_softmax():
        fn = load_jits_from_file(TUT_DIR / "02-fused-softmax.py", ("softmax_kernel",))["softmax_kernel"]
        elf = compile_elf(fn, {"output_ptr":"*fp32","input_ptr":"*fp32","input_row_stride":"i32","output_row_stride":"i32","n_rows":"i32","n_cols":"i32"}, {"BLOCK_SIZE":64,"num_stages":1})
        rows, cols = 3, 17
        x = [((r*13 + c*7) % 19 - 9) * 0.25 for r in range(rows) for c in range(cols)]
        ref = []
        for r in range(rows):
            row = x[r*cols:(r+1)*cols]; m = max(row); ex = [math.exp(v - m) for v in row]; s = sum(ex)
            ref.extend(v / s for v in ex)
        pay = f32_bytes(x) + bytes(0x200 - 4*len(x)) + bytes(4*len(x))
        res = rt.run_abi_v2_elf(elf, bindings=[0x12200, 0x12000], scalars=[cols, cols, rows, cols], io_payload=pay, cycles=600000)
        got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4*len(x)), len(x))
        err = max(abs(a-b) for a, b in zip(got, ref))
        assert res.done == 1 and err < 1e-4, err
        return elf, err, res.core_cycles, res.retired_instructions

    def t_off_matmul():
        fn = load_jits_from_file(TUT_DIR / "03-matrix-multiplication.py", ("leaky_relu", "matmul_kernel"))["matmul_kernel"]
        elf = compile_elf(fn, {"a_ptr":"*fp32","b_ptr":"*fp32","c_ptr":"*fp32","M":"i32","N":"i32","K":"i32",
                               "stride_am":"i32","stride_ak":"i32","stride_bk":"i32","stride_bn":"i32",
                               "stride_cm":"i32","stride_cn":"i32"},
                          {"BLOCK_SIZE_M":16,"BLOCK_SIZE_N":16,"BLOCK_SIZE_K":16,"GROUP_SIZE_M":4,"ACTIVATION":""}, opt="z")
        M = N = K = 16
        A = [(((i*7 + k*3) % 11) - 5) * 0.25 for i in range(M) for k in range(K)]
        B = [(((k*5 + j*11) % 9) - 4) * 0.25 for k in range(K) for j in range(N)]
        ref = [sum(A[i*K+k]*B[k*N+j] for k in range(K)) for i in range(M) for j in range(N)]
        buf = bytearray(3 * 1024); buf[0:1024] = f32_bytes(A); buf[1024:2048] = f32_bytes(B)
        buf, cyc, ins = run_v3(elf, [0x14000, 0x14400, 0x14800], [M,N,K,K,1,N,1,N,1], buf, 1, base=0x14000)
        got = f32_unpack(buf[2048:3072], 256)
        err = max(abs(a-b) for a, b in zip(got, ref))
        assert err < 1e-4, err
        return elf, err, cyc, ins

    def t_off_dropout():
        fn = load_jits_from_file(TUT_DIR / "04-low-memory-dropout.py", ("_dropout",))["_dropout"]
        elf = compile_elf(fn, {"x_ptr":"*fp32","x_keep_ptr":"*i1","output_ptr":"*fp32","n_elements":"i32","p":"fp32"}, {"BLOCK_SIZE":64})
        n, p = 32, 0.5
        x = [i * 0.25 + 1.0 for i in range(n)]
        keep = [1 if i % 3 != 0 else 0 for i in range(n)]
        ref = [v / (1.0 - p) if k else 0.0 for v, k in zip(x, keep)]
        pay = f32_bytes(x) + bytes(0x100 - 4*n) + bytes(keep) + bytes(0x100 - n) + bytes(0x100)
        pu32 = struct.unpack("<I", struct.pack("<f", p))[0]
        res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100, 0x12200], scalars=[n, pu32], io_payload=pay)
        got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4*n), n)
        err = max(abs(a-b) for a, b in zip(got, ref))
        assert res.done == 1 and err < 1e-6, err
        return elf, err, res.core_cycles, res.retired_instructions

    def t_off_seeded_dropout():
        fn = load_jits_from_file(TUT_DIR / "04-low-memory-dropout.py", ("_seeded_dropout",))["_seeded_dropout"]
        elf = compile_elf(fn, {"x_ptr":"*fp32","output_ptr":"*fp32","n_elements":"i32","p":"fp32","seed":"i32"}, {"BLOCK_SIZE":64})
        n, p, seed = 32, 0.5, 123
        x = [10.0 for _ in range(n)]
        pay = f32_bytes(x) + bytes(0x100 - 4*n) + bytes(0x100)
        pu32 = struct.unpack("<I", struct.pack("<f", p))[0]
        res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[n, pu32, seed], io_payload=pay, cycles=400000)
        got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4*n), n)
        # Every kept entry must equal 10.0 / (1-0.5) = 20.0; dropped must equal 0.0; mix of both!
        assert res.done == 1 and all(v in (0.0, 20.0) for v in got) and 0 < got.count(20.0) < n, got[:8]
        return elf, 0.0, res.core_cycles, res.retired_instructions

    def t_off_layernorm():
        fn = load_jits_from_file(TUT_DIR / "05-layer-norm.py", ("_layer_norm_fwd_fused",))["_layer_norm_fwd_fused"]
        elf = compile_elf(fn, {"X":"*fp32","Y":"*fp32","W":"*fp32","B":"*fp32","Mean":"*fp32","Rstd":"*fp32","stride":"i32","N":"i32","eps":"fp32"}, {"BLOCK_SIZE":64})
        rows, cols, eps = 2, 16, 1e-5
        x = [((r*11 + c*5) % 13 - 6)*0.25 for r in range(rows) for c in range(cols)]
        w = [0.5 + 0.05*c for c in range(cols)]; b = [-0.2 + 0.02*c for c in range(cols)]
        yref = []
        for r in range(rows):
            row = x[r*cols:(r+1)*cols]; mu = sum(row)/cols; rstd = 1.0/math.sqrt(sum((v-mu)**2 for v in row)/cols + eps)
            yref.extend(((v-mu)*rstd)*w[c] + b[c] for c, v in enumerate(row))
        buf = bytearray(0x700); buf[0:4*len(x)] = f32_bytes(x); buf[0x400:0x400+4*cols] = f32_bytes(w); buf[0x500:0x500+4*cols] = f32_bytes(b)
        eps_u = struct.unpack("<I", struct.pack("<f", eps))[0]
        buf, cyc, ins = run_v3(elf, [0x12000,0x12200,0x12400,0x12500,0x12600,0x12680], [cols, cols, eps_u], buf, rows)
        got = f32_unpack(buf[0x200:0x200+4*len(x)], len(x))
        err = max(abs(a-b) for a, b in zip(got, yref))
        assert err < 1e-4, err
        return elf, err, cyc, ins

    def t_off_asin():
        fn = load_jits_from_file(TUT_DIR / "07-extern-functions.py", ("asin_kernel",))["asin_kernel"]
        elf = compile_elf(fn, {"x_ptr":"*fp32","y_ptr":"*fp32","n_elements":"i32"}, {"BLOCK_SIZE":64})
        x = [-0.9 + i * 0.05 for i in range(37)]
        ref = [math.asin(v) for v in x]
        pay = f32_bytes(x) + bytes(0x100 - 4*37) + bytes(4*37)
        res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[37], io_payload=pay)
        got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4*37), 37)
        err = max(abs(a-b) for a, b in zip(got, ref))
        assert res.done == 1 and err < 1e-4, err
        return elf, err, res.core_cycles, res.retired_instructions

    record("official", "01-vector-add::add_kernel", t_off_vadd)
    record("official", "02-fused-softmax::softmax_kernel", t_off_softmax)
    record("official", "03-matmul::matmul_kernel(16x16x16)", t_off_matmul)
    record("official", "04-dropout::_dropout", t_off_dropout)
    record("official", "04-dropout::_seeded_dropout", t_off_seeded_dropout)
    record("official", "05-layer-norm::_layer_norm_fwd_fused", t_off_layernorm)
    record("official", "07-extern::asin_kernel", t_off_asin)

    # ========================================================================
    # 2. Real Upstream FlagOpen/FlagGems operators (LIVE on coral-rvv-sim RTL!)
    # ========================================================================
    with tempfile.TemporaryDirectory() as td:
        wmod = make_wrapper_mod(pathlib.Path(td))
        n = 32
        xf = [((i * 7) % 19 - 9) * 0.25 for i in range(n)]
        xf_pos = [0.25 + (i % 17) * 0.2 for i in range(n)]
        xf_unit = [-0.85 + i * 0.05 for i in range(n)]
        yf = [((i * 5) % 11 - 5) * 0.2 + 0.35 for i in range(n)]
        xi = [((i * 13) % 31) - 10 for i in range(n)]
        yi = [((i * 7) % 17) + 1 for i in range(n)]

        def mk_unary_f32(fname, kname, ref_fn, inp=xf, tol=2e-4):
            def _run():
                fn = load_jits_from_file(fg_dir / fname, (kname,))[kname]
                elf = compile_elf(wmod.wrap_unary_f32, {"x_ptr":"*fp32","y_ptr":"*fp32","n":"i32"}, {"FN":fn,"BLOCK":64})
                pay = f32_bytes(inp) + bytes(0x100 - 4*n) + bytes(0x100)
                res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[n], io_payload=pay, cycles=500000)
                got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4*n), n)
                ref = [ref_fn(v) for v in inp]
                err = max(abs(a-b) for a, b in zip(got, ref))
                assert res.done == 1 and err < tol, (res.done, err)
                return elf, err, res.core_cycles, res.retired_instructions
            return _run

        def mk_binary_f32(fname, kname, ref_fn, tol=1e-4):
            def _run():
                fn = load_jits_from_file(fg_dir / fname, (kname,))[kname]
                elf = compile_elf(wmod.wrap_binary_f32, {"x_ptr":"*fp32","y_ptr":"*fp32","out_ptr":"*fp32","n":"i32"}, {"FN":fn,"BLOCK":64})
                pay = f32_bytes(xf) + bytes(0x100 - 4*n) + f32_bytes(yf) + bytes(0x100 - 4*n) + bytes(0x100)
                res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100, 0x12200], scalars=[n], io_payload=pay, cycles=500000)
                got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4*n), n)
                ref = [ref_fn(a, b) for a, b in zip(xf, yf)]
                err = max(abs(a-b) for a, b in zip(got, ref))
                assert res.done == 1 and err < tol, (res.done, err)
                return elf, err, res.core_cycles, res.retired_instructions
            return _run

        def mk_unary_i32(fname, kname, ref_fn):
            def _run():
                fn = load_jits_from_file(fg_dir / fname, (kname,))[kname]
                elf = compile_elf(wmod.wrap_unary_i32, {"x_ptr":"*i32","y_ptr":"*i32","n":"i32"}, {"FN":fn,"BLOCK":64})
                pay = i32_bytes(xi) + bytes(0x100 - 4*n) + bytes(0x100)
                res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[n], io_payload=pay, cycles=300000)
                got = i32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4*n), n)
                ref = [ref_fn(v) for v in xi]
                assert res.done == 1 and got == ref, (got[:4], ref[:4])
                return elf, 0.0, res.core_cycles, res.retired_instructions
            return _run

        def mk_binary_i32(fname, kname, ref_fn):
            def _run():
                fn = load_jits_from_file(fg_dir / fname, (kname,))[kname]
                elf = compile_elf(wmod.wrap_binary_i32, {"x_ptr":"*i32","y_ptr":"*i32","out_ptr":"*i32","n":"i32"}, {"FN":fn,"BLOCK":64})
                pay = i32_bytes(xi) + bytes(0x100 - 4*n) + i32_bytes(yi) + bytes(0x100 - 4*n) + bytes(0x100)
                res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100, 0x12200], scalars=[n], io_payload=pay, cycles=300000)
                got = i32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4*n), n)
                ref = [ref_fn(a, b) for a, b in zip(xi, yi)]
                assert res.done == 1 and got == ref, (got[:4], ref[:4])
                return elf, 0.0, res.core_cycles, res.retired_instructions
            return _run

        # Unary f32 upstream ops
        unary_f32_specs = [
            ("abs.py", "abs_func", abs, xf, 1e-6),
            ("asin.py", "asin_kernel", math.asin, xf_unit, 2e-4),
            ("ceil.py", "ceil_func", math.ceil, xf, 1e-6),
            ("cos.py", "cos_func", math.cos, xf, 3e-4),
            ("erf.py", "erf_func", math.erf, xf, 2e-4),
            ("exp.py", "exp_func", math.exp, xf, 2e-4),
            ("exp2.py", "exp2_func", lambda v: 2.0 ** v, xf, 2e-4),
            ("floor.py", "floor_func", math.floor, xf, 1e-6),
            ("gelu.py", "gelu_none", lambda v: 0.5*v*(1.0 + math.erf(v*0.7071067811)), xf, 2e-4),
            ("log.py", "log_func", math.log, xf_pos, 2e-4),
            ("log2.py", "log2_func", math.log2, xf_pos, 2e-4),
            ("neg.py", "neg_func", lambda v: -v, xf, 1e-6),
            ("relu.py", "relu_forward", lambda v: v if v > 0 else 0.0, xf, 1e-6),
            ("rsqrt.py", "rsqrt_func", lambda v: 1.0/math.sqrt(v), xf_pos, 2e-4),
            ("sigmoid.py", "sigmoid_forward", lambda v: 1.0/(1.0 + math.exp(-v)), xf, 2e-4),
            ("silu.py", "silu_forward", lambda v: v/(1.0 + math.exp(-v)), xf, 2e-4),
            ("sin.py", "sin_func", math.sin, xf, 3e-4),
            ("sqrt.py", "sqrt_func", math.sqrt, xf_pos, 2e-4),
            ("tanh.py", "tanh_forward", math.tanh, xf, 2e-4),
        ]
        for fname, kname, rfn, inp, tol in unary_f32_specs:
            # Resolve actual function name if slightly different
            p = fg_dir / fname
            if p.is_file() and not load_jits_from_file(p, (kname,)):
                # Fallback scan for any 1-arg @triton.jit function
                tree = ast.parse(p.read_text(), filename=str(p))
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and len(node.args.args) == 1 and any(
                        (isinstance(d, ast.Attribute) and d.attr == "jit") or
                        (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
                        for d in node.decorator_list
                    ):
                        kname = node.name
                        break
            record("flaggems_1u", f"{fname}::{kname}", mk_unary_f32(fname, kname, rfn, inp, tol))

        # Binary f32 + alpha add
        def t_fg_add():
            fn = load_jits_from_file(fg_dir / "add.py", ("add_func",))["add_func"]
            alpha = 2.5
            elf = compile_elf(wmod.wrap_binary_alpha_f32, {"x_ptr":"*fp32","y_ptr":"*fp32","out_ptr":"*fp32","n":"i32","alpha":"fp32"}, {"FN":fn,"BLOCK":64})
            pay = f32_bytes(xf) + bytes(0x100 - 4*n) + f32_bytes(yf) + bytes(0x100 - 4*n) + bytes(0x100)
            au = struct.unpack("<I", struct.pack("<f", alpha))[0]
            res = rt.run_abi_v2_elf(elf, bindings=[0x12000,0x12100,0x12200], scalars=[n, au], io_payload=pay)
            got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4*n), n)
            err = max(abs(a - (b + c * alpha)) for a, b, c in zip(got, xf, yf))
            assert res.done == 1 and err < 1e-5, err
            return elf, err, res.core_cycles, res.retired_instructions

        record("flaggems_2f", "add.py::add_func", t_fg_add)
        for fname, kname, rfn in [
            ("sub.py", "sub_func", lambda a, b: a - b),
            ("mul.py", "mul_func", lambda a, b: a * b),
            ("div.py", "div_func", lambda a, b: a / b),
            ("maximum.py", "maximum_func", max),
            ("minimum.py", "minimum_func", min),
        ]:
            p = fg_dir / fname
            if p.is_file() and not load_jits_from_file(p, (kname,)):
                tree = ast.parse(p.read_text(), filename=str(p))
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and len(node.args.args) == 2 and any(
                        (isinstance(d, ast.Attribute) and d.attr == "jit") or
                        (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
                        for d in node.decorator_list
                    ):
                        kname = node.name
                        break
            record("flaggems_2f", f"{fname}::{kname}", mk_binary_f32(fname, kname, rfn))

        # Integer bitwise ops
        record("flaggems_i32", "bitwise_not.py::bitwise_not_func", mk_unary_i32("bitwise_not.py", "bitwise_not_func", lambda a: ~a))
        record("flaggems_i32", "bitwise_and.py::bitwise_and_func", mk_binary_i32("bitwise_and.py", "bitwise_and_func", lambda a, b: a & b))
        record("flaggems_i32", "bitwise_or.py::bitwise_or_func", mk_binary_i32("bitwise_or.py", "bitwise_or_func", lambda a, b: a | b))
        record("flaggems_i32", "bitwise_xor.py::bitwise_xor_func", mk_binary_i32("bitwise_xor.py", "bitwise_xor_func", lambda a, b: a ^ b))

        # Full standalone upstream norm/softmax kernels
        def t_fg_rmsnorm():
            fn = load_jits_from_file(fg_dir / "rms_norm.py", ("rms_norm_kernel",))["rms_norm_kernel"]
            elf = compile_elf(fn, {"out_ptr":"*fp32","INV_RMS":"*fp32","in_ptr":"*fp32","w_ptr":"*fp32","y_stride_r":"i32","y_stride_c":"i32","x_stride_r":"i32","x_stride_c":"i32","N":"i32","eps":"fp32"}, {"BLOCK_SIZE":64})
            rows, cols, eps = 2, 16, 1e-5
            x = [((r*11 + c*5)%13 - 6)*0.25 for r in range(rows) for c in range(cols)]
            w = [0.5 + 0.05*c for c in range(cols)]
            ref = []
            for r in range(rows):
                row = x[r*cols:(r+1)*cols]; rrms = 1.0/math.sqrt(sum(v*v for v in row)/cols + eps)
                ref.extend(v*rrms*w[c] for c, v in enumerate(row))
            buf = bytearray(0x500); buf[0x200:0x200+4*len(x)] = f32_bytes(x); buf[0x400:0x400+4*cols] = f32_bytes(w)
            buf, cyc, ins = run_v3(elf, [0x12000,0x12100,0x12200,0x12400], [cols,1,cols,1,cols,struct.unpack("<I",struct.pack("<f",eps))[0]], buf, rows)
            got = f32_unpack(buf[0:4*len(x)], len(x))
            err = max(abs(a-b) for a, b in zip(got, ref))
            assert err < 1e-4, err
            return elf, err, cyc, ins

        def t_fg_layernorm():
            fn = load_jits_from_file(fg_dir / "layernorm.py", ("layer_norm_persistent_kernel",))["layer_norm_persistent_kernel"]
            elf = compile_elf(fn, {"in_ptr":"*fp32","out_ptr":"*fp32","weight_ptr":"*fp32","bias_ptr":"*fp32","out_mean_ptr":"*fp32","out_rstd_ptr":"*fp32","M":"i32","N":"i32","eps":"fp32"}, {"TILE_N":64})
            rows, cols, eps = 2, 16, 1e-5
            x = [((r*13 + c*3)%17 - 8)*0.25 for r in range(rows) for c in range(cols)]
            w = [0.6 + 0.04*c for c in range(cols)]; b = [-0.1 + 0.03*c for c in range(cols)]
            ref = []
            for r in range(rows):
                row = x[r*cols:(r+1)*cols]; mu = sum(row)/cols; rstd = 1.0/math.sqrt(sum((v-mu)**2 for v in row)/cols + eps)
                ref.extend(((v-mu)*rstd)*w[c] + b[c] for c, v in enumerate(row))
            buf = bytearray(0x700); buf[0:4*len(x)] = f32_bytes(x); buf[0x400:0x400+4*cols] = f32_bytes(w); buf[0x500:0x500+4*cols] = f32_bytes(b)
            buf, cyc, ins = run_v3(elf, [0x12000,0x12200,0x12400,0x12500,0x12600,0x12680], [rows, cols, struct.unpack("<I",struct.pack("<f",eps))[0]], buf, rows)
            got = f32_unpack(buf[0x200:0x200+4*len(x)], len(x))
            err = max(abs(a-b) for a, b in zip(got, ref))
            assert err < 1e-4, err
            return elf, err, cyc, ins

        def t_fg_softmax():
            fn = load_jits_from_file(fg_dir / "softmax.py", ("softmax_kernel_inner",))["softmax_kernel_inner"]
            elf = compile_elf(fn, {"output_ptr":"*fp32","input_ptr":"*fp32","M":"i32","N":"i32"}, {"TILE_N":64,"ONE_TILE_PER_CTA":True})
            rows, cols = 2, 17
            x = [((r*13 + c*7)%19 - 9)*0.25 for r in range(rows) for c in range(cols)]
            ref = []
            for r in range(rows):
                row = x[r*cols:(r+1)*cols]; m = max(row); ex = [math.exp(v - m) for v in row]; s = sum(ex)
                ref.extend(v / s for v in ex)
            buf = bytearray(0x400); buf[0x200:0x200+4*len(x)] = f32_bytes(x)
            cyc = ins = 0
            for r in range(rows):
                res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12200], scalars=[rows, cols], io_payload=bytes(buf), program_id=(r,0,0), num_programs=(rows,1,1), cycles=600000)
                assert res.done == 1
                buf = bytearray(rt._read_from_blocks(res.memory_blocks, 0x12000, 0x400))
                cyc += res.core_cycles; ins += res.retired_instructions
            got = f32_unpack(buf[0:4*len(x)], len(x))
            err = max(abs(a-b) for a, b in zip(got, ref))
            assert err < 1e-4, err
            return elf, err, cyc, ins

        record("flaggems_row", "rms_norm.py::rms_norm_kernel", t_fg_rmsnorm)
        record("flaggems_row", "layernorm.py::persistent", t_fg_layernorm)
        record("flaggems_row", "softmax.py::softmax_kernel_inner", t_fg_softmax)

    # Summary scoreboard
    print("\n================ OPERATOR CENSUS SUMMARY (coral-rvv-sim RTL) ================")
    cats = {}
    for r in results:
        c = cats.setdefault(r["category"], [0, 0])
        c[1] += 1
        if r["status"] == "PASS":
            c[0] += 1
    tot_p = sum(v[0] for v in cats.values())
    tot_n = sum(v[1] for v in cats.values())
    for cat, (p, n) in cats.items():
        print(f"  {cat:14s}: {p:2d} / {n:2d} PASS ({100.0*p/n:5.1f}%)")
    print(f"  {'TOTAL':14s}: {tot_p:2d} / {tot_n:2d} PASS ({100.0*tot_p/tot_n:5.1f}%)")
    if json_out:
        json_out.write_text(json.dumps({"summary": cats, "total": [tot_p, tot_n], "results": results}, indent=2))
        print(f"Wrote JSON report: {json_out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flaggems-ops", type=pathlib.Path, default=DEFAULT_FG)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()
    run_census(args.flaggems_ops, args.json)


if __name__ == "__main__":
    main()
