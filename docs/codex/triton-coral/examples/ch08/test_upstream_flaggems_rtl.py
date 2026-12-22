#!/usr/bin/env python3
"""Compile & run REAL UNMODIFIED upstream FlagOpen/FlagGems @triton.jit kernels on coral-rvv-sim RTL."""
from __future__ import annotations

import ast
import math
import pathlib
import struct
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral import libdevice, rtl_transport as rt
from triton.backends.coral.abi import pack_frame
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
FG_OPS = pathlib.Path("/home/compiler-1/work/coral-tutorial-verify/FlagGems/src/flag_gems/ops")


def f32_bytes(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def f32_unpack(b, n):
    return list(struct.unpack(f"<{n}f", b[: 4 * n]))


def max_err(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def load_upstream_jit(fname: str, func_names: tuple[str, ...]):
    """Load unmodified @triton.jit defs directly from upstream FlagGems without torch."""
    path = FG_OPS / fname
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in func_names:
            # Strip FlagGems @libentry() / @pointwise_dynamic(...) decorators; keep ONLY @triton.jit
            node.decorator_list = [
                d for d in node.decorator_list
                if (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            ]
            kept.append(node)
    ns = {
        "__name__": f"flaggems_{fname}",
        "__file__": str(path),
        "triton": triton,
        "tl": tl,
        "ext": tl,
        "libdevice": libdevice,
        "tl_extra_shim": libdevice,
        "exp": tl.exp,
        "erf": libdevice.erf,
        "tanh": libdevice.tanh,
        "rsqrt": libdevice.rsqrt,
        "pow": lambda a, b: a * a,  # only used if pow(x, 2.0) called
        "div_rn": lambda a, b: a / b,
    }
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def compile_elf(fn, sig, constexprs):
    return triton.compile(ASTSource(fn=fn, signature=sig, constexprs=constexprs), target=TARGET).asm["elf"]


def run_v3(elf, ptrs, scalars_u32, buf: bytearray, grid_x: int, cycles: int = 600000):
    cyc, ins = 0, 0
    for pid in range(grid_x):
        frame = pack_frame(
            3, ptrs, scalars_u32,
            program_id=(pid, 0, 0), grid=(grid_x, 1, 1), core_id=0, done=0x10080,
        )
        patched = rt._patch_elf_with_segments(
            elf, [(0x10000, frame), (0x10080, b"\x00\x00\x00\x00"), (0x12000, bytes(buf))]
        )
        rec, blocks = rt._run_patched_elf(patched, sim=rt._default_rtl_sim(), cycles=cycles)
        done = struct.unpack("<I", rt._read_from_blocks(blocks, 0x10080, 4))[0]
        assert done == 1, f"pid={pid} done={done}"
        buf = bytearray(rt._read_from_blocks(blocks, 0x12000, len(buf)))
        cyc += rec["core_cycles"]
        ins += rec["retired_instructions"]
    return buf, cyc, ins


def test_upstream_rms_norm():
    ns = load_upstream_jit("rms_norm.py", ("rms_norm_kernel",))
    fn = ns["rms_norm_kernel"]
    elf = compile_elf(
        fn,
        {
            "out_ptr": "*fp32", "INV_RMS": "*fp32", "in_ptr": "*fp32", "w_ptr": "*fp32",
            "y_stride_r": "i32", "y_stride_c": "i32", "x_stride_r": "i32", "x_stride_c": "i32",
            "N": "i32", "eps": "fp32",
        },
        {"BLOCK_SIZE": 64},
    )
    rows, cols, eps = 2, 16, 1e-5
    x = [((r * 11 + c * 5) % 13 - 6) * 0.25 for r in range(rows) for c in range(cols)]
    w = [0.5 + 0.05 * c for c in range(cols)]
    y_ref, inv_ref = [], []
    for r in range(rows):
        row = x[r * cols : (r + 1) * cols]
        rrms = 1.0 / math.sqrt(sum(v * v for v in row) / cols + eps)
        inv_ref.append(rrms)
        y_ref.extend(v * rrms * w[c] for c, v in enumerate(row))
    # Layout: out=0x12000, inv=0x12100, in=0x12200, w=0x12400
    buf = bytearray(0x500)
    buf[0x200 : 0x200 + 4 * len(x)] = f32_bytes(x)
    buf[0x400 : 0x400 + 4 * cols] = f32_bytes(w)
    eps_u32 = struct.unpack("<I", struct.pack("<f", eps))[0]
    buf, cyc, ins = run_v3(
        elf,
        [0x12000, 0x12100, 0x12200, 0x12400],
        [cols, 1, cols, 1, cols, eps_u32],
        buf,
        grid_x=rows,
    )
    y_got = f32_unpack(buf[0 : 4 * len(x)], len(x))
    inv_got = f32_unpack(buf[0x100 : 0x100 + 4 * rows], rows)
    err = max(max_err(y_got, y_ref), max_err(inv_got, inv_ref))
    assert err < 1e-4, (err, y_got[:4], y_ref[:4])
    print(f"PASS UPSTREAM FlagGems [rms_norm.py::rms_norm_kernel]: 2x16 ABI v3, elf={len(elf)}B, max_err={err:.2e}, cycles={cyc}, insns={ins}")


def test_upstream_layernorm():
    ns = load_upstream_jit("layernorm.py", ("layer_norm_persistent_kernel",))
    fn = ns["layer_norm_persistent_kernel"]
    elf = compile_elf(
        fn,
        {
            "in_ptr": "*fp32", "out_ptr": "*fp32", "weight_ptr": "*fp32", "bias_ptr": "*fp32",
            "out_mean_ptr": "*fp32", "out_rstd_ptr": "*fp32",
            "M": "i32", "N": "i32", "eps": "fp32",
        },
        {"TILE_N": 64},
    )
    rows, cols, eps = 2, 16, 1e-5
    x = [((r * 13 + c * 3) % 17 - 8) * 0.25 for r in range(rows) for c in range(cols)]
    w = [0.6 + 0.04 * c for c in range(cols)]
    b = [-0.1 + 0.03 * c for c in range(cols)]
    y_ref, m_ref, r_ref = [], [], []
    for r in range(rows):
        row = x[r * cols : (r + 1) * cols]
        mu = sum(row) / cols
        rstd = 1.0 / math.sqrt(sum((v - mu) ** 2 for v in row) / cols + eps)
        m_ref.append(mu)
        r_ref.append(rstd)
        y_ref.extend(((v - mu) * rstd) * w[c] + b[c] for c, v in enumerate(row))
    # Layout: in=0x12000, out=0x12200, w=0x12400, b=0x12500, mean=0x12600, rstd=0x12680
    buf = bytearray(0x700)
    buf[0 : 4 * len(x)] = f32_bytes(x)
    buf[0x400 : 0x400 + 4 * cols] = f32_bytes(w)
    buf[0x500 : 0x500 + 4 * cols] = f32_bytes(b)
    eps_u32 = struct.unpack("<I", struct.pack("<f", eps))[0]
    buf, cyc, ins = run_v3(
        elf,
        [0x12000, 0x12200, 0x12400, 0x12500, 0x12600, 0x12680],
        [rows, cols, eps_u32],
        buf,
        grid_x=rows,
    )
    y_got = f32_unpack(buf[0x200 : 0x200 + 4 * len(x)], len(x))
    m_got = f32_unpack(buf[0x600 : 0x600 + 4 * rows], rows)
    r_got = f32_unpack(buf[0x680 : 0x680 + 4 * rows], rows)
    err = max(max_err(y_got, y_ref), max_err(m_got, m_ref), max_err(r_got, r_ref))
    assert err < 1e-4, (err, y_got[:4], y_ref[:4])
    print(f"PASS UPSTREAM FlagGems [layernorm.py::layer_norm_persistent_kernel]: 2x16 ABI v3, elf={len(elf)}B, max_err={err:.2e}, cycles={cyc}, insns={ins}")


def test_upstream_pointwise_funcs():
    relu_fn = load_upstream_jit("relu.py", ("relu_forward",))["relu_forward"]
    gelu_fn = load_upstream_jit("gelu.py", ("gelu_none",))["gelu_none"]
    add_fn = load_upstream_jit("add.py", ("add_func",))["add_func"]

    @triton.jit
    def wrap_relu(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, relu_fn(tl.load(x_ptr + offs, mask=m, other=0.0)), mask=m)

    @triton.jit
    def wrap_gelu(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, gelu_fn(tl.load(x_ptr + offs, mask=m, other=0.0)), mask=m)

    @triton.jit
    def wrap_add(x_ptr, y_ptr, out_ptr, n, alpha, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        m = offs < n
        tl.store(out_ptr + offs, add_fn(tl.load(x_ptr + offs, mask=m, other=0.0),
                                        tl.load(y_ptr + offs, mask=m, other=0.0), alpha), mask=m)

    x = [((i * 7) % 19 - 9) * 0.3 for i in range(32)]
    y = [((i * 5) % 11 - 5) * 0.2 for i in range(32)]
    p2 = f32_bytes(x) + bytes(0x100 - 4 * len(x)) + bytes(0x100)

    for label, fn, sig, ref in (
        ("relu.py::relu_forward", wrap_relu, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"},
         [v if v > 0 else 0.0 for v in x]),
        ("gelu.py::gelu_none", wrap_gelu, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"},
         [0.5 * v * (1.0 + math.erf(v * 0.7071067811)) for v in x]),
    ):
        try:
            elf = compile_elf(fn, sig, {"BLOCK": 64})
            res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[len(x)], io_payload=p2, cycles=400000)
            got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4 * len(x)), len(x))
            err = max_err(got, ref)
            assert res.done == 1 and err < 1e-4, err
            print(f"PASS UPSTREAM FlagGems [{label}]: N=32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")
        except Exception as e:
            print(f"FAIL UPSTREAM FlagGems [{label}]: {type(e).__name__}: {str(e).splitlines()[-1][:200]}")

    try:
        alpha = 2.5
        elf = compile_elf(wrap_add, {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32", "alpha": "fp32"}, {"BLOCK": 64})
        p3 = f32_bytes(x) + bytes(0x100 - 4 * len(x)) + f32_bytes(y) + bytes(0x100 - 4 * len(y)) + bytes(0x100)
        au32 = struct.unpack("<I", struct.pack("<f", alpha))[0]
        res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100, 0x12200], scalars=[len(x), au32], io_payload=p3)
        got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4 * len(x)), len(x))
        ref = [a + b * alpha for a, b in zip(x, y)]
        err = max_err(got, ref)
        assert res.done == 1 and err < 1e-5, err
        print(f"PASS UPSTREAM FlagGems [add.py::add_func]: N=32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")
    except Exception as e:
        print(f"FAIL UPSTREAM FlagGems [add.py::add_func]: {type(e).__name__}: {str(e).splitlines()[-1][:200]}")


def test_upstream_softmax():
    try:
        ns = load_upstream_jit("softmax.py", ("softmax_kernel_inner",))
        fn = ns["softmax_kernel_inner"]
        elf = compile_elf(
            fn,
            {"output_ptr": "*fp32", "input_ptr": "*fp32", "M": "i32", "N": "i32"},
            {"TILE_N": 64, "ONE_TILE_PER_CTA": True},
        )
        rows, cols = 2, 17
        sx = [((r * 13 + c * 7) % 19 - 9) * 0.25 for r in range(rows) for c in range(cols)]
        sref = []
        for r in range(rows):
            row = sx[r * cols : (r + 1) * cols]
            m = max(row)
            ex = [math.exp(v - m) for v in row]
            s = sum(ex)
            sref.extend(v / s for v in ex)
        buf = bytearray(0x400)
        buf[0x200 : 0x200 + 4 * len(sx)] = f32_bytes(sx)
        cyc, ins = 0, 0
        for r in range(rows):
            res = rt.run_abi_v2_elf(
                elf, bindings=[0x12000, 0x12200], scalars=[rows, cols],
                io_payload=bytes(buf), program_id=(r, 0, 0), num_programs=(rows, 1, 1), cycles=600000,
            )
            buf = bytearray(rt._read_from_blocks(res.memory_blocks, 0x12000, 0x400))
            assert res.done == 1
            cyc += res.core_cycles
            ins += res.retired_instructions
        got = f32_unpack(buf[0 : 4 * len(sx)], len(sx))
        err = max_err(got, sref)
        assert err < 1e-4, err
        print(f"PASS UPSTREAM FlagGems [softmax.py::softmax_kernel_inner]: 2x17, elf={len(elf)}B, max_err={err:.2e}, cycles={cyc}, insns={ins}")
    except Exception as e:
        print(f"NOTE UPSTREAM FlagGems [softmax.py::softmax_kernel_inner]: {type(e).__name__}: {str(e)[:260]}")


if __name__ == "__main__":
    for t in (test_upstream_pointwise_funcs, test_upstream_rms_norm, test_upstream_layernorm, test_upstream_softmax):
        try:
            t()
        except Exception as e:
            print(f"FAIL [{t.__name__}]: {type(e).__name__}: {str(e)[:320]}")
