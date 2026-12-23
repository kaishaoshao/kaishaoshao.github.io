#!/usr/bin/env python3
"""Run Triton official tutorials 01-10 on CoralNPU Verilator RTL with zero env vars.

Loads the REAL unmodified @triton.jit kernels directly from python/tutorials/*.py
for 01, 02, 03, 04, 05, 07, plus Coral-sized FP32 equivalents for 06 (attention)
and 08 (grouped-gemm). Explicitly reports 09/10 as hardware/ISA-unsupported
(Hopper/Blackwell TMA, FP4/MXFP8 tl.dot_scaled, triton.profiler/proton).

Usage:
    .venv/bin/python third_party/coral/unittest/L04/run_tutorials_01_to_10.py
    .venv/bin/python third_party/coral/unittest/L04/run_tutorials_01_to_10.py 03
    .venv/bin/python third_party/coral/unittest/L04/run_tutorials_01_to_10.py 01 02 05
"""
from __future__ import annotations

import ast
import math
import pathlib
import sys
import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()
TUT_DIR = pathlib.Path(__file__).resolve().parents[4] / "python" / "tutorials"


def _load_jit(fname: str, names: tuple[str, ...], extra_ns: dict | None = None) -> dict:
    path = TUT_DIR / fname
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            # Keep only @triton.jit (strip GPU @triton.autotune / CDNA configs)
            node.decorator_list = [
                d for d in node.decorator_list
                if (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            ]
            kept.append(node)
    ns = {"__name__": f"coral_{fname}", "__file__": str(path), "triton": triton, "tl": tl}
    if extra_ns:
        ns.update(extra_ns)
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def _cyc() -> int:
    return int(triton.runtime.driver.active.session.transport.last_cycles())


def tut_01():
    fn = _load_jit("01-vector-add.py", ("add_kernel",))["add_kernel"]
    torch.manual_seed(0)
    n = 1024
    x = torch.rand(n, device=DEVICE)
    y = torch.rand(n, device=DEVICE)
    out = torch.empty_like(x)
    fn[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK_SIZE=1024)
    err = torch.max(torch.abs(out - (x + y))).item()
    assert err == 0.0, err
    return "PASS (official)", f"n={n}, BLOCK=1024, max_err={err:.1e}, cycles={_cyc()}"


def tut_02():
    fn = _load_jit("02-fused-softmax.py", ("softmax_kernel",))["softmax_kernel"]
    torch.manual_seed(0)
    rows, cols = 4, 17
    x = torch.randn(rows, cols, device=DEVICE)
    y = torch.empty_like(x)
    fn[(rows,)](y, x, x.stride(0), y.stride(0), rows, cols, BLOCK_SIZE=32, num_stages=1)
    ref = torch.softmax(x, dim=1)
    err = torch.max(torch.abs(y - ref)).item()
    assert err < 1e-5, err
    return "PASS (official)", f"{rows}x{cols}, BLOCK=32, max_err={err:.2e}, last_row_cycles={_cyc()}"


def tut_03():
    ns = _load_jit("03-matrix-multiplication.py", ("leaky_relu", "matmul_kernel"))
    fn = ns["matmul_kernel"]
    torch.manual_seed(0)
    M, N, K = 16, 16, 16
    a = (torch.randint(-4, 5, (M, K), device=DEVICE).float()) * 0.25
    b = (torch.randint(-4, 5, (K, N), device=DEVICE).float()) * 0.25
    c = torch.zeros((M, N), device=DEVICE, dtype=torch.float32)
    fn[(1,)](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=16, GROUP_SIZE_M=1, ACTIVATION="",
    )
    ref = a @ b
    err = torch.max(torch.abs(c - ref)).item()
    assert err < 1e-4, err
    return "PASS (official)", f"{M}x{N}x{K} fp32 tl.dot, max_err={err:.2e}, cycles={_cyc()}"


def tut_04():
    fn = _load_jit("04-low-memory-dropout.py", ("_seeded_dropout",))["_seeded_dropout"]
    torch.manual_seed(0)
    x = torch.randn(10, device=DEVICE)
    o1 = torch.empty_like(x)
    o2 = torch.empty_like(x)
    o3 = torch.empty_like(x)
    fn[(1,)](x, o1, 10, 0.5, 123, BLOCK_SIZE=16)
    fn[(1,)](x, o2, 10, 0.5, 123, BLOCK_SIZE=16)
    fn[(1,)](x, o3, 10, 0.5, 512, BLOCK_SIZE=16)
    assert torch.equal(o1, o2), "same seed mismatch"
    assert not torch.equal(o1, o3), "different seeds produced identical output"
    return "PASS (official)", f"n=10, seed-deterministic, diff_seed_ok, cycles={_cyc()}"


def tut_05():
    fn = _load_jit("05-layer-norm.py", ("_layer_norm_fwd_fused",))["_layer_norm_fwd_fused"]
    torch.manual_seed(0)
    M, N, eps = 2, 16, 1e-5
    x = torch.randn(M, N, device=DEVICE)
    w = torch.randn(N, device=DEVICE)
    b = torch.randn(N, device=DEVICE)
    y = torch.empty_like(x)
    mean = torch.empty(M, device=DEVICE)
    rstd = torch.empty(M, device=DEVICE)
    fn[(M,)](x, y, w, b, mean, rstd, x.stride(0), N, eps, BLOCK_SIZE=16)
    ref = torch.nn.functional.layer_norm(x, (N,), w, b, eps)
    err = torch.max(torch.abs(y - ref)).item()
    assert err < 1e-4, err
    return "PASS (official)", f"{M}x{N} fp32 fwd, max_err={err:.2e}, last_row_cycles={_cyc()}"


@triton.jit
def _coral_attn_row_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    seq_len, head_dim, scale,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Coral-sized FP32 online-softmax attention (1 query row per program)."""
    row = tl.program_id(0)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim
    q = tl.load(q_ptr + row * head_dim + d_offs, mask=d_mask, other=0.0)

    # First pass: dot(q, k_j) * scale -> scores[0..BLOCK_N]
    scores = tl.zeros((BLOCK_N,), dtype=tl.float32) - float("inf")
    n_offs = tl.arange(0, BLOCK_N)
    for j in range(0, seq_len):
        kj = tl.load(k_ptr + j * head_dim + d_offs, mask=d_mask, other=0.0)
        s = tl.sum(q * kj, axis=0) * scale
        scores = tl.where(n_offs == j, s, scores)

    m = tl.max(scores, axis=0)
    p = tl.exp(scores - m)
    p = tl.where(n_offs < seq_len, p, 0.0)
    denom = tl.sum(p, axis=0)
    w = p / denom

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for j in range(0, seq_len):
        wj = tl.sum(tl.where(n_offs == j, w, 0.0), axis=0)
        vj = tl.load(v_ptr + j * head_dim + d_offs, mask=d_mask, other=0.0)
        acc += wj * vj
    tl.store(o_ptr + row * head_dim + d_offs, acc, mask=d_mask)


def tut_06():
    torch.manual_seed(0)
    S, D = 8, 16
    scale = 1.0 / math.sqrt(D)
    q = torch.randn(S, D, device=DEVICE) * 0.5
    k = torch.randn(S, D, device=DEVICE) * 0.5
    v = torch.randn(S, D, device=DEVICE) * 0.5
    o = torch.empty_like(q)
    _coral_attn_row_kernel[(S,)](q, k, v, o, S, D, scale, BLOCK_D=16, BLOCK_N=16)
    ref = torch.softmax((q @ k.T) * scale, dim=-1) @ v
    err = torch.max(torch.abs(o - ref)).item()
    assert err < 1e-4, err
    return "PASS (coral-fp32)", f"S={S},D={D} fp32 attn (upstream 06 uses FP8/TMA), max_err={err:.2e}, last_row_cycles={_cyc()}"


def tut_07():
    from triton.language.extra import libdevice
    fn = _load_jit("07-extern-functions.py", ("asin_kernel",), {"libdevice": libdevice})["asin_kernel"]
    torch.manual_seed(0)
    n = 37
    x = torch.rand(n, device=DEVICE)
    y = torch.zeros(n, device=DEVICE)
    fn[(1,)](x, y, n, BLOCK_SIZE=64)
    ref = torch.asin(x)
    err = torch.max(torch.abs(y - ref)).item()
    assert err < 1e-4, err
    return "PASS (official)", f"n={n}, libdevice.asin BLOCK=64, max_err={err:.2e}, cycles={_cyc()}"


def tut_08():
    # Reuse official matmul_kernel across 2 independent groups (real tl.dot on Coral RTL!)
    ns = _load_jit("03-matrix-multiplication.py", ("leaky_relu", "matmul_kernel"))
    fn = ns["matmul_kernel"]
    torch.manual_seed(0)
    groups = [(16, 16, 16), (16, 16, 16)]
    worst, tot_cyc = 0.0, 0
    for M, N, K in groups:
        a = torch.randint(-4, 5, (M, K), device=DEVICE).float() * 0.25
        b = torch.randint(-4, 5, (K, N), device=DEVICE).float() * 0.25
        c = torch.zeros((M, N), device=DEVICE)
        fn[(1,)](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=16, GROUP_SIZE_M=1, ACTIVATION="",
        )
        err = torch.max(torch.abs(c - (a @ b))).item()
        worst = max(worst, err)
        tot_cyc += _cyc()
    assert worst < 1e-4, worst
    return "PASS (coral-fp32)", f"{len(groups)} groups 16x16x16 (upstream 08 uses 128x128 fp16+ptr<i64>), max_err={worst:.2e}, total_cycles={tot_cyc}"


def tut_09():
    return "SKIP (hw/pkg)", "requires triton.profiler (proton) + Hopper/Blackwell TMA persistent descriptors"


def tut_10():
    return "SKIP (hw/pkg)", "requires triton.profiler (proton) + Blackwell FP4/MXFP8 tl.dot_scaled hardware"


CASES = {
    "01": ("01-vector-add", tut_01),
    "02": ("02-fused-softmax", tut_02),
    "03": ("03-matrix-multiplication", tut_03),
    "04": ("04-low-memory-dropout", tut_04),
    "05": ("05-layer-norm-fwd", tut_05),
    "06": ("06-fused-attention", tut_06),
    "07": ("07-extern-functions", tut_07),
    "08": ("08-grouped-gemm", tut_08),
    "09": ("09-persistent-matmul", tut_09),
    "10": ("10-block-scaled-matmul", tut_10),
}


def main(argv: list[str]) -> int:
    keys = [k.zfill(2) for k in argv] if argv else list(CASES.keys())
    failed = 0
    print(f"=== CoralNPU Official Tutorials 01-10 (DEVICE={DEVICE}, zero env vars) ===")
    for k in keys:
        if k not in CASES:
            print(f"[UNKNOWN] {k} (valid: {', '.join(CASES)})")
            failed += 1
            continue
        name, fn = CASES[k]
        try:
            status, detail = fn()
            print(f"[{status:17s}] {name:26s} | {detail}")
        except Exception as e:
            failed += 1
            print(f"[FAIL             ] {name:26s} | {type(e).__name__}: {str(e).splitlines()[-1][:140]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
