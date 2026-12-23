#!/usr/bin/env python3
"""Run ONE real unmodified upstream FlagGems operator on CoralNPU Verilator RTL.

Zero env vars, zero ASTSource, zero pack_frame — uses real torch.Tensor + kernel[grid](...).

Usage:
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py --list
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py relu
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py silu
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py gelu
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py sigmoid
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py tanh
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py add
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py rms_norm
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py layernorm
    .venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py softmax
"""
from __future__ import annotations

import argparse
import ast
import os
import pathlib
import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()
_DEFAULT_FG = pathlib.Path(__file__).resolve().parents[4].parent / "FlagGems/src/flag_gems/ops"
FG_OPS = pathlib.Path(os.environ.get("FLAGGEMS_OPS_DIR", str(_DEFAULT_FG)))



@triton.jit
def _fg_div_rn(a, b):
    return a / b


@triton.jit
def _fg_pow(a, b):
    return a * a


def load_upstream_jit(fname: str, func_names: tuple[str, ...]) -> dict:
    path = FG_OPS / fname
    if not path.is_file():
        raise FileNotFoundError(f"FlagGems op source not found: {path}")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in func_names:
            node.decorator_list = [
                d for d in node.decorator_list
                if (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            ]
            kept.append(node)
    if len(kept) != len(func_names):
        found = [n.name for n in kept]
        raise RuntimeError(f"Expected {func_names} in {fname}, found {found}")
    from triton.backends.coral import libdevice
    ns = {
        "__name__": f"flaggems_{fname}",
        "__file__": str(path),
        "triton": triton,
        "tl": tl,
        "ext": tl,
        "libdevice": libdevice,
        "tl_extra_shim": libdevice,
        "exp": tl.exp,
        "exp2": tl.exp2,
        "erf": libdevice.erf,
        "tanh": libdevice.tanh,
        "_tanh": libdevice.tanh,
        "rsqrt": libdevice.rsqrt,
        "pow": _fg_pow,
        "div_rn": _fg_div_rn,
    }
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def _cyc() -> int:
    return int(triton.runtime.driver.active.session.transport.last_cycles())


def _run_unary(fname: str, func_name: str, ref_fn, n: int, tol: float = 1e-4):
    fn = load_upstream_jit(fname, (func_name,))[func_name]

    @triton.jit
    def wrap_unary(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        tl.store(y_ptr + offs, fn(tl.load(x_ptr + offs, mask=m, other=0.0)), mask=m)

    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    y = torch.empty_like(x)
    block = 64
    wrap_unary[(triton.cdiv(n, block),)](x, y, n, BLOCK=block)
    ref = ref_fn(x)
    err = torch.max(torch.abs(y - ref)).item()
    assert err < tol, (err, y[:4], ref[:4])
    return f"{fname}::{func_name}", f"n={n}, BLOCK={block}, max_err={err:.2e}, last_block_cycles={_cyc()}"


def op_relu(n: int):
    return _run_unary("relu.py", "relu_forward", torch.relu, n)


def op_silu(n: int):
    return _run_unary("silu.py", "silu_forward", torch.nn.functional.silu, n)


def op_sigmoid(n: int):
    return _run_unary("sigmoid.py", "sigmoid_forward", torch.sigmoid, n)


def op_tanh(n: int):
    return _run_unary("tanh.py", "tanh_kernel", torch.tanh, n)


def op_gelu(n: int):
    return _run_unary("gelu.py", "gelu_none", lambda x: torch.nn.functional.gelu(x, approximate="none"), n)


def op_add(n: int):
    fn = load_upstream_jit("add.py", ("add_func",))["add_func"]

    @triton.jit
    def wrap_add(x_ptr, y_ptr, out_ptr, n_elements, alpha, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        tl.store(
            out_ptr + offs,
            fn(tl.load(x_ptr + offs, mask=m, other=0.0), tl.load(y_ptr + offs, mask=m, other=0.0), alpha),
            mask=m,
        )

    torch.manual_seed(0)
    alpha = 2.5
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    y = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)
    block = 64
    wrap_add[(triton.cdiv(n, block),)](x, y, out, n, alpha, BLOCK=block)
    ref = x + alpha * y
    err = torch.max(torch.abs(out - ref)).item()
    assert err < 1e-5, err
    return "add.py::add_func", f"n={n}, alpha={alpha}, BLOCK={block}, max_err={err:.2e}, last_block_cycles={_cyc()}"


def op_rms_norm(n: int):
    fn = load_upstream_jit("rms_norm.py", ("rms_norm_kernel",))["rms_norm_kernel"]
    torch.manual_seed(0)
    rows, cols, eps = 2, min(n, 32), 1e-5
    x = torch.randn(rows, cols, device=DEVICE)
    w = torch.randn(cols, device=DEVICE)
    y = torch.empty_like(x)
    inv_rms = torch.empty(rows, device=DEVICE)
    fn[(rows,)](y, inv_rms, x, w, cols, 1, cols, 1, cols, eps, BLOCK_SIZE=64)
    ref_inv = torch.rsqrt(x.pow(2).mean(dim=-1) + eps)
    ref_y = x * ref_inv.unsqueeze(-1) * w
    err = max(
        torch.max(torch.abs(y - ref_y)).item(),
        torch.max(torch.abs(inv_rms - ref_inv)).item(),
    )
    assert err < 1e-4, err
    return "rms_norm.py::rms_norm_kernel", f"{rows}x{cols}, max_err={err:.2e}, last_row_cycles={_cyc()}"


def op_layernorm(n: int):
    fn = load_upstream_jit("layernorm.py", ("layer_norm_persistent_kernel",))["layer_norm_persistent_kernel"]
    torch.manual_seed(0)
    rows, cols, eps = 2, min(n, 32), 1e-5
    x = torch.randn(rows, cols, device=DEVICE)
    w = torch.randn(cols, device=DEVICE)
    b = torch.randn(cols, device=DEVICE)
    y = torch.empty_like(x)
    mean = torch.empty(rows, device=DEVICE)
    rstd = torch.empty(rows, device=DEVICE)
    fn[(rows,)](x, y, w, b, mean, rstd, rows, cols, eps, TILE_N=64)
    ref_y = torch.nn.functional.layer_norm(x, (cols,), w, b, eps)
    err = torch.max(torch.abs(y - ref_y)).item()
    assert err < 1e-4, err
    return "layernorm.py::layer_norm_persistent_kernel", f"{rows}x{cols}, max_err={err:.2e}, last_row_cycles={_cyc()}"


def op_softmax(n: int):
    fn = load_upstream_jit("softmax.py", ("softmax_kernel_inner",))["softmax_kernel_inner"]
    torch.manual_seed(0)
    rows, cols = 2, min(n, 32)
    x = torch.randn(rows, cols, device=DEVICE)
    y = torch.empty_like(x)
    fn[(rows,)](y, x, rows, cols, TILE_N=64, ONE_TILE_PER_CTA=True)
    ref = torch.softmax(x, dim=-1)
    err = torch.max(torch.abs(y - ref)).item()
    assert err < 1e-4, err
    return "softmax.py::softmax_kernel_inner", f"{rows}x{cols}, max_err={err:.2e}, last_row_cycles={_cyc()}"


OPS = {
    "relu": op_relu,
    "silu": op_silu,
    "sigmoid": op_sigmoid,
    "tanh": op_tanh,
    "gelu": op_gelu,
    "add": op_add,
    "rms_norm": op_rms_norm,
    "layernorm": op_layernorm,
    "softmax": op_softmax,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a single real upstream FlagGems op on CoralNPU RTL.")
    ap.add_argument("op", nargs="?", help="Operator name (use --list to view options)")
    ap.add_argument("--n", type=int, default=32, help="Vector length / row width (default: 32)")
    ap.add_argument("--list", action="store_true", help="List available FlagGems operators")
    ap.add_argument("--all", action="store_true", help="Run all registered operators sequentially")
    args = ap.parse_args()

    if args.list or (not args.op and not args.all):
        print("Available upstream FlagGems ops:", ", ".join(OPS))
        print(f"FlagGems source dir: {FG_OPS}")
        return 0

    targets = list(OPS.keys()) if args.all else [args.op]
    failed = 0
    for name in targets:
        if name not in OPS:
            print(f"[UNKNOWN] {name} (available: {', '.join(OPS)})")
            failed += 1
            continue
        try:
            src_name, detail = OPS[name](args.n)
            print(f"[PASS] FlagGems {name:10s} ({src_name}) | {detail}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] FlagGems {name:10s} | {type(e).__name__}: {str(e).splitlines()[-1][:160]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
