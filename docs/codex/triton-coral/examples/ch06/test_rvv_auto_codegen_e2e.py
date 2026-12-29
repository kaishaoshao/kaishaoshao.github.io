#!/usr/bin/env python3
"""Ch06 End-to-End RVV Auto-Codegen & Live RTL Gate Test (zero env vars).

Verifies:
  1. 1D affine vec_add (structured) -> LLVM LoopVectorize emits vsetvli/vle32.v/vfadd.vv/vse32.v
  2. Triton tl.sum/tl.max/tl.min (f32) -> BlockLowering -> collectives.c -> vfredosum.vs/vfredmax.vs/vfredmin.vs LIVE on RTL
  3. Triton tl.sum/tl.max/tl.min (i32) -> BlockLowering -> collectives.c -> vredsum.vs/vredmax.vs/vredmin.vs LIVE on RTL
  4. libtriton.so CoralReduceToRvvPass + CoralRV32VectorToLLVMPass: linalg.reduce -> vector.reduction -> vredsum.vs/vfredosum.vs
  5. Zero illegal CoralNPU RvvDecode widening-float (vfw*) instructions across ALL generated ELFs.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton._C.libtriton import coral, ir, llvm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

DEVICE = triton.runtime.driver.active.get_active_torch_device()
REPO = Path(__file__).resolve().parents[4]
SDK_CANDIDATES = [
    Path(os.environ["CORAL_LLVM_ROOT"]) if os.environ.get("CORAL_LLVM_ROOT") else None,
    Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install",
    REPO.parent / "llvm-zvt/install",
]
SDK = next((p for p in SDK_CANDIDATES if p is not None and (p / "bin/llvm-objdump").is_file()), SDK_CANDIDATES[1])
OBJDUMP = str(SDK / "bin/llvm-objdump")
LLC = str(SDK / "bin/llc")
RVV_MATTR = "+m,+f,+zicsr,+zve32f,+zvl128b"


def _disasm(elf: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as f:
        f.write(elf)
        path = Path(f.name)
    try:
        return subprocess.check_output([OBJDUMP, "-d", f"--mattr={RVV_MATTR}", str(path)], text=True)
    finally:
        path.unlink(missing_ok=True)


def _check_rvv_gate(label: str, elf: bytes, required: tuple[str, ...]) -> None:
    dis = _disasm(elf)
    missing = [op for op in required if not re.search(rf"\b{re.escape(op)}\b", dis)]
    assert not missing, f"[{label}] missing RVV opcodes: {missing}"
    # Guard against CoralNPU RvvDecode illegal widening float ops (vfw*)
    illegal = sorted(set(re.findall(r"\b(vfw(?:add|sub|mul|macc|nmacc|msac|nmsac)[a-z0-9.]*)\b", dis)))
    assert not illegal, f"[{label}] emitted ILLEGAL CoralNPU vfw* opcodes: {illegal}"


def _cyc() -> int:
    return int(triton.runtime.driver.active.session.transport.last_cycles())


@triton.jit
def vec_add_k(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


@triton.jit
def red_sum_f32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(o_ptr, tl.sum(x, axis=0))


@triton.jit
def red_max_f32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=-float("inf"))
    tl.store(o_ptr, tl.max(x, axis=0))


@triton.jit
def red_min_f32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=float("inf"))
    tl.store(o_ptr, tl.min(x, axis=0))


@triton.jit
def red_sum_i32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0)
    tl.store(o_ptr, tl.sum(x, axis=0))


@triton.jit
def red_max_i32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=-2147483648)
    tl.store(o_ptr, tl.max(x, axis=0))


@triton.jit
def red_min_i32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=2147483647)
    tl.store(o_ptr, tl.min(x, axis=0))


def test_1_vec_add_structured():
    torch.manual_seed(0)
    n = 37
    x = torch.randn(n, device=DEVICE)
    y = torch.randn(n, device=DEVICE)
    o = torch.empty_like(x)
    k = vec_add_k[(1,)](x, y, o, n, BLOCK=64)
    err = torch.max(torch.abs(o - (x + y))).item()
    assert err == 0.0, err
    _check_rvv_gate("vec_add_structured", k.asm["elf"], ("vsetvli", "vle32.v", "vfadd.vv", "vse32.v"))
    print(f"PASS 1/4: vec_add (structured) -> vsetvli/vle32.v/vfadd.vv/vse32.v, err={err:.1e}, cycles={_cyc()}, 0 illegal vfw*")


def test_2_triton_reduce_f32():
    torch.manual_seed(0)
    n = 37
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    cases = [
        ("tl.sum(f32)", red_sum_f32_k, x.sum().item(), "vfredosum.vs", 1e-4),
        ("tl.max(f32)", red_max_f32_k, x.max().item(), "vfredmax.vs", 0.0),
        ("tl.min(f32)", red_min_f32_k, x.min().item(), "vfredmin.vs", 0.0),
    ]
    for label, fn, ref, opcode, tol in cases:
        o = torch.empty(1, device=DEVICE, dtype=torch.float32)
        k = fn[(1,)](x, o, n, BLOCK=64)
        err = abs(o.item() - ref)
        assert err <= tol, (label, o.item(), ref, err)
        _check_rvv_gate(label, k.asm["elf"], ("vsetvli", "vle32.v", opcode))
        print(f"PASS 2/4 [{label}]: opcode={opcode}, err={err:.2e}, cycles={_cyc()}, elf={len(k.asm['elf'])}B, 0 illegal vfw*")


def test_3_triton_reduce_i32():
    torch.manual_seed(0)
    n = 37
    x = torch.randint(-100, 101, (n,), device=DEVICE, dtype=torch.int32)
    cases = [
        ("tl.sum(i32)", red_sum_i32_k, int(x.sum().item()), "vredsum.vs"),
        ("tl.max(i32)", red_max_i32_k, int(x.max().item()), "vredmax.vs"),
        ("tl.min(i32)", red_min_i32_k, int(x.min().item()), "vredmin.vs"),
    ]
    for label, fn, ref, opcode in cases:
        o = torch.empty(1, device=DEVICE, dtype=torch.int32)
        k = fn[(1,)](x, o, n, BLOCK=64)
        assert int(o.item()) == ref, (label, o.item(), ref)
        _check_rvv_gate(label, k.asm["elf"], ("vsetvli", "vle32.v", opcode))
        print(f"PASS 3/4 [{label}]: opcode={opcode}, exact={ref}, cycles={_cyc()}, elf={len(k.asm['elf'])}B, 0 illegal vfw*")


def test_4_mlir_reduce_to_rvv_pass():
    mlir_src = """
module {
  func.func @red_sum_i32(%in: memref<64xi32>, %out: memref<i32>) {
    linalg.reduce ins(%in : memref<64xi32>) outs(%out : memref<i32>) dimensions = [0]
      (%a: i32, %b: i32) {
        %r = arith.addi %a, %b : i32
        linalg.yield %r : i32
      }
    return
  }
  func.func @red_sum_f32(%in: memref<64xf32>, %out: memref<f32>) {
    linalg.reduce ins(%in : memref<64xf32>) outs(%out : memref<f32>) dimensions = [0]
      (%a: f32, %b: f32) {
        %r = arith.addf %a, %b : f32
        linalg.yield %r : f32
      }
    return
  }
}
"""
    with tempfile.TemporaryDirectory(prefix="coral-rvv-mlir-") as td:
        p = Path(td) / "red.mlir"
        p.write_text(mlir_src)
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(p), ctx)
        pm = ir.pass_manager(ctx)
        coral.passes.add_coral_reduce_to_rvv(pm, vlen_bits=128, lmul=2)
        coral.passes.add_coral_vector_to_rvv_llvm(pm, vlen_bits=128, use_scalable=False)
        pm.run(mod, "coral_reduce_rvv")
        ir_str = str(mod)
        assert "unrealized_conversion_cast" not in ir_str, ir_str
        ll_ctx = llvm.context()
        ll_str = str(llvm.to_module(mod, ll_ctx))
        ll_path = Path(td) / "red.ll"
        s_path = Path(td) / "red.s"
        ll_path.write_text(ll_str)
        subprocess.run([
            LLC, "-mtriple=riscv32-unknown-elf",
            "-mattr=+m,+f,+zicsr,+zve32f,+zvl128b",
            "-O2", str(ll_path), "-o", str(s_path),
        ], check=True)
        asm = s_path.read_text()
        assert re.search(r"\bvset(?:i)?vli\b", asm), asm[:600]
        for op in ("vle32.v", "vredsum.vs", "vfredosum.vs"):
            assert re.search(rf"\b{re.escape(op)}\b", asm), f"missing {op} in:\n{asm[:1200]}"
        illegal = sorted(set(re.findall(r"\b(vfw(?:add|sub|mul|macc|nmacc|msac|nmsac)[a-z0-9.]*)\b", asm)))
        assert not illegal, illegal
        print("PASS 4/4: libtriton.so CoralReduceToRvvPass + CoralRV32VectorToLLVMPass -> vsetivli/vle32.v/vadd.vv/vredsum.vs/vfredosum.vs (0 casts, 0 vfw*)")


def main():
    test_1_vec_add_structured()
    test_2_triton_reduce_f32()
    test_3_triton_reduce_i32()
    test_4_mlir_reduce_to_rvv_pass()
    print("=== ALL 4/4 CH06 RVV AUTO-CODEGEN & LIVE RTL GATE TESTS PASSED ===")


if __name__ == "__main__":
    main()
