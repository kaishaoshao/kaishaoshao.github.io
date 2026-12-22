#!/usr/bin/env python3
"""Live coral-rvv-sim RTL verification of Official Triton 01/02/04/05/07 + FlagGems-style kernels."""
from __future__ import annotations

import ast
import math
import pathlib
import struct
import sys
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral import libdevice, rtl_transport as rt
from triton.backends.coral.abi import pack_frame
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
REPO = pathlib.Path(__file__).resolve().parents[4]
TUT_DIR = REPO / "python" / "tutorials"


def f32_bytes(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def f32_unpack(b, n):
    return list(struct.unpack(f"<{n}f", b[: 4 * n]))


def max_err(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def load_jits(fname, extra_names=()):
    src = (TUT_DIR / fname).read_text()
    ns = {"__name__": "tut_probe", "__file__": str(TUT_DIR / fname), "triton": triton, "tl": tl}
    if "libdevice" in src:
        ns["libdevice"] = libdevice
    tree = ast.parse(src, filename=fname)
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (
            node.name in extra_names
            or any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
        ):
            node.decorator_list = [
                d for d in node.decorator_list if isinstance(d, ast.Attribute) and d.attr == "jit"
            ]
            kept.append(node)
    sub = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(sub)
    exec(compile(sub, str(TUT_DIR / fname), "exec"), ns)
    return ns


def compile_elf(fn, sig, constexprs):
    c = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=constexprs), target=TARGET)
    return c.asm["elf"]


def run_v3(elf, ptrs, scalars_u32, buf: bytearray, grid_x: int, cycles: int = 400000):
    total_cycles = 0
    total_insns = 0
    for pid_x in range(grid_x):
        frame = pack_frame(
            3, ptrs, scalars_u32,
            program_id=(pid_x, 0, 0), grid=(grid_x, 1, 1), core_id=0, done=0x10080,
        )
        patched = rt._patch_elf_with_segments(elf, [(0x10000, frame), (0x10080, b"\x00\x00\x00\x00"), (0x12000, bytes(buf))])
        rec, blocks = rt._run_patched_elf(patched, sim=rt._default_rtl_sim(), cycles=cycles)
        done = struct.unpack("<I", rt._read_from_blocks(blocks, 0x10080, 4))[0]
        assert done == 1, f"pid={pid_x} done={done}"
        buf = bytearray(rt._read_from_blocks(blocks, 0x12000, len(buf)))
        total_cycles += rec["core_cycles"]
        total_insns += rec["retired_instructions"]
    return buf, total_cycles, total_insns


def run_official():
    print("=== PART A: Official Triton Tutorials (01, 02, 04, 05, 07) LIVE ON RTL ===")
    # 01-vector-add
    ns1 = load_jits("01-vector-add.py")
    elf1 = compile_elf(
        ns1["add_kernel"],
        {"x_ptr": "*fp32", "y_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        {"BLOCK_SIZE": 64},
    )
    x = [i * 0.5 for i in range(37)]
    y = [1.0 - i * 0.25 for i in range(37)]
    ref = [a + b for a, b in zip(x, y)]
    payload = f32_bytes(x) + bytes(0x100 - 4 * len(x)) + f32_bytes(y) + bytes(0x100 - 4 * len(y)) + bytes(0x100)
    res = rt.run_abi_v2_elf(elf1, bindings=[0x12000, 0x12100, 0x12200], scalars=[len(x)], io_payload=payload)
    got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4 * len(x)), len(x))
    assert res.done == 1 and max_err(got, ref) == 0.0
    print(f"PASS official [01-vector-add]: N=37, elf={len(elf1)}B, cycles={res.core_cycles}, insns={res.retired_instructions}")

    # 02-fused-softmax
    ns2 = load_jits("02-fused-softmax.py")
    elf2 = compile_elf(
        ns2["softmax_kernel"],
        {"output_ptr": "*fp32", "input_ptr": "*fp32", "input_row_stride": "i32",
         "output_row_stride": "i32", "n_rows": "i32", "n_cols": "i32"},
        {"BLOCK_SIZE": 64, "num_stages": 1},
    )
    rows, cols = 3, 17
    sx = [((r * 13 + c * 7) % 19 - 9) * 0.25 for r in range(rows) for c in range(cols)]
    sref = []
    for r in range(rows):
        row = sx[r * cols : (r + 1) * cols]
        m = max(row)
        ex = [math.exp(v - m) for v in row]
        s = sum(ex)
        sref.extend(v / s for v in ex)
    payload = f32_bytes(sx) + bytes(0x200 - 4 * len(sx)) + bytes(4 * len(sx))
    res = rt.run_abi_v2_elf(elf2, bindings=[0x12200, 0x12000], scalars=[cols, cols, rows, cols],
                            io_payload=payload, cycles=600000)
    sgot = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4 * len(sx)), len(sx))
    err = max_err(sgot, sref)
    assert res.done == 1 and err < 1e-4, (err, sgot[:4], sref[:4])
    print(f"PASS official [02-fused-softmax]: 3x17, elf={len(elf2)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")

    # 04-low-memory-dropout (_seeded_dropout compile check)
    ns4 = load_jits("04-low-memory-dropout.py")
    elf4s = compile_elf(
        ns4["_seeded_dropout"],
        {"x_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32", "p": "fp32", "seed": "i32"},
        {"BLOCK_SIZE": 64},
    )
    print(f"PASS official [04-seeded-dropout]: COMPILE elf={len(elf4s)}B")

    # 05-layer-norm (_layer_norm_fwd_fused, ABI v3, 6 ptrs + 3 scalars)
    ns5 = load_jits("05-layer-norm.py")
    elf5 = compile_elf(
        ns5["_layer_norm_fwd_fused"],
        {"X": "*fp32", "Y": "*fp32", "W": "*fp32", "B": "*fp32",
         "Mean": "*fp32", "Rstd": "*fp32", "stride": "i32", "N": "i32", "eps": "fp32"},
        {"BLOCK_SIZE": 64},
    )
    rows, cols, eps = 2, 16, 1e-5
    lx = [((r * 11 + c * 5) % 13 - 6) * 0.25 for r in range(rows) for c in range(cols)]
    lw = [0.5 + 0.05 * c for c in range(cols)]
    lb = [-0.2 + 0.02 * c for c in range(cols)]
    ly_ref, lm_ref, lr_ref = [], [], []
    for r in range(rows):
        row = lx[r * cols : (r + 1) * cols]
        mu = sum(row) / cols
        var = sum((v - mu) ** 2 for v in row) / cols
        rstd = 1.0 / math.sqrt(var + eps)
        lm_ref.append(mu)
        lr_ref.append(rstd)
        ly_ref.extend(((v - mu) * rstd) * lw[c] + lb[c] for c, v in enumerate(row))
    buf = bytearray(0x700)
    buf[0 : 4 * len(lx)] = f32_bytes(lx)
    buf[0x400 : 0x400 + 4 * cols] = f32_bytes(lw)
    buf[0x500 : 0x500 + 4 * cols] = f32_bytes(lb)
    eps_u32 = struct.unpack("<I", struct.pack("<f", eps))[0]
    buf, cyc, ins = run_v3(
        elf5,
        [0x12000, 0x12200, 0x12400, 0x12500, 0x12600, 0x12680],
        [cols, cols, eps_u32],
        buf,
        grid_x=rows,
        cycles=600000,
    )
    ly_got = f32_unpack(buf[0x200 : 0x200 + 4 * len(lx)], len(lx))
    lm_got = f32_unpack(buf[0x600 : 0x600 + 4 * rows], rows)
    lr_got = f32_unpack(buf[0x680 : 0x680 + 4 * rows], rows)
    err = max(max_err(ly_got, ly_ref), max_err(lm_got, lm_ref), max_err(lr_got, lr_ref))
    assert err < 1e-4, (err, ly_got[:4], ly_ref[:4])
    print(f"PASS official [05-layer-norm-fwd]: 2x16 ABI v3, elf={len(elf5)}B, max_err={err:.2e}, cycles={cyc}, insns={ins}")

    # 07-extern-functions (asin_kernel)
    ns7 = load_jits("07-extern-functions.py")
    elf7 = compile_elf(
        ns7["asin_kernel"],
        {"x_ptr": "*fp32", "y_ptr": "*fp32", "n_elements": "i32"},
        {"BLOCK_SIZE": 64},
    )
    ax = [-0.9 + i * 0.05 for i in range(37)]
    aref = [math.asin(v) for v in ax]
    payload = f32_bytes(ax) + bytes(0x100 - 4 * len(ax)) + bytes(4 * len(ax))
    res = rt.run_abi_v2_elf(elf7, bindings=[0x12000, 0x12100], scalars=[len(ax)], io_payload=payload)
    agot = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4 * len(ax)), len(ax))
    err = max_err(agot, aref)
    assert res.done == 1 and err < 1e-4
    print(f"PASS official [07-extern:asin_kernel]: N=37, elf={len(elf7)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")


# ============================================================================
# PART B: FlagGems-style Triton operator kernels LIVE ON coral-rvv-sim RTL
# ============================================================================
@triton.jit
def fg_relu_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x > 0.0, x, 0.0)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def fg_silu_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = x / (1.0 + tl.exp(-x))
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def fg_gelu_erf_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = 0.5 * x * (1.0 + libdevice.erf(x * 0.7071067811865476))
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def fg_rms_norm_kernel(x_ptr, w_ptr, y_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    var = tl.sum(x * x, axis=0) / n_cols
    rrms = libdevice.rsqrt(var + eps)
    y = x * rrms * w
    tl.store(y_ptr + row * n_cols + offs, y, mask=mask)


@triton.jit
def fg_vector_norm_l2_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    nrm = tl.sqrt(tl.sum(x * x, axis=0))
    tl.store(out_ptr, nrm)


def run_flaggems():
    print("\n=== PART B: FlagGems-style Triton Operators LIVE ON RTL ===")
    x = [((i * 7) % 19 - 9) * 0.3 for i in range(32)]
    payload_2 = f32_bytes(x) + bytes(0x100 - 4 * len(x)) + bytes(0x100)

    # 1. relu
    elf = compile_elf(fg_relu_kernel, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n_elements": "i32"}, {"BLOCK": 64})
    ref = [v if v > 0.0 else 0.0 for v in x]
    res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[len(x)], io_payload=payload_2)
    got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4 * len(x)), len(x))
    err = max_err(got, ref)
    assert res.done == 1 and err < 1e-6, err
    print(f"PASS FlagGems [relu]: N=32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")

    # 2. silu
    elf = compile_elf(fg_silu_kernel, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n_elements": "i32"}, {"BLOCK": 64})
    ref = [v / (1.0 + math.exp(-v)) for v in x]
    res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[len(x)], io_payload=payload_2, cycles=400000)
    got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4 * len(x)), len(x))
    err = max_err(got, ref)
    assert res.done == 1 and err < 1e-4, err
    print(f"PASS FlagGems [silu]: N=32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")

    # 3. gelu (erf)
    elf = compile_elf(fg_gelu_erf_kernel, {"x_ptr": "*fp32", "y_ptr": "*fp32", "n_elements": "i32"}, {"BLOCK": 64})
    ref = [0.5 * v * (1.0 + math.erf(v * 0.7071067811865476)) for v in x]
    res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[len(x)], io_payload=payload_2, cycles=400000)
    got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4 * len(x)), len(x))
    err = max_err(got, ref)
    assert res.done == 1 and err < 1e-4, err
    print(f"PASS FlagGems [gelu_erf]: N=32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")

    # 4. rms_norm
    eps = 1e-5
    w = [0.75 + 0.02 * i for i in range(len(x))]
    elf = compile_elf(
        fg_rms_norm_kernel,
        {"x_ptr": "*fp32", "w_ptr": "*fp32", "y_ptr": "*fp32", "n_cols": "i32", "eps": "fp32"},
        {"BLOCK": 64},
    )
    rrms = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    ref = [v * rrms * wt for v, wt in zip(x, w)]
    payload_3 = f32_bytes(x) + bytes(0x100 - 4 * len(x)) + f32_bytes(w) + bytes(0x100 - 4 * len(w)) + bytes(0x100)
    eps_u32 = struct.unpack("<I", struct.pack("<f", eps))[0]
    res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100, 0x12200], scalars=[len(x), eps_u32],
                            io_payload=payload_3, cycles=400000)
    got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12200, 4 * len(x)), len(x))
    err = max_err(got, ref)
    assert res.done == 1 and err < 1e-4, err
    print(f"PASS FlagGems [rms_norm]: 1x32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")

    # 5. vector_norm (L2)
    elf = compile_elf(fg_vector_norm_l2_kernel, {"x_ptr": "*fp32", "out_ptr": "*fp32", "n_elements": "i32"}, {"BLOCK": 64})
    ref = [math.sqrt(sum(v * v for v in x))]
    res = rt.run_abi_v2_elf(elf, bindings=[0x12000, 0x12100], scalars=[len(x)], io_payload=payload_2, cycles=400000)
    got = f32_unpack(rt._read_from_blocks(res.memory_blocks, 0x12100, 4), 1)
    err = max_err(got, ref)
    assert res.done == 1 and err < 1e-4, (got, ref, err)
    print(f"PASS FlagGems [vector_norm_l2]: N=32, elf={len(elf)}B, max_err={err:.2e}, cycles={res.core_cycles}, insns={res.retired_instructions}")


if __name__ == "__main__":
    run_official()
    run_flaggems()
    print("\nALL OFFICIAL + FLAGGEMS OPERATORS PASSED LIVE ON coral-rvv-sim RTL!")
