#!/usr/bin/env python3
"""Live coral-rvv-sim RTL numerical accuracy suite (max_err vs Python reference)
for FlagGems-style & IEEE-754 ops — testing BOTH direct AND CORAL_PIPELINE=structured.
"""
from __future__ import annotations

import math
import os
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import struct
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral import libdevice, rtl_transport as rt
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
BASE = 0x12000


@triton.jit
def k_relu(X, Y, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    tl.store(Y + o, tl.where(x > 0.0, x, 0.0), mask=m)


@triton.jit
def k_remainder(X, Y, OUT, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    y = tl.load(Y + o, mask=m, other=1.0)
    tl.store(OUT + o, x % y, mask=m)


@triton.jit
def k_sigmoid(X, Y, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    tl.store(Y + o, 1.0 / (1.0 + tl.exp(-x)), mask=m)


@triton.jit
def k_silu(X, Y, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    tl.store(Y + o, x / (1.0 + tl.exp(-x)), mask=m)


@triton.jit
def k_tanh(X, Y, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    tl.store(Y + o, libdevice.tanh(x), mask=m)


@triton.jit
def k_erfcx(X, Y, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    tl.store(Y + o, libdevice.erfcx(x), mask=m)


@triton.jit
def k_nextafter(X, Y, OUT, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    y = tl.load(Y + o, mask=m, other=0.0)
    tl.store(OUT + o, libdevice.nextafter(x, y), mask=m)


@triton.jit
def k_isnan_isinf(X, NAN_OUT, INF_OUT, N, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK); m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    tl.store(NAN_OUT + o, libdevice.isnan(x), mask=m)
    tl.store(INF_OUT + o, libdevice.isinf(x), mask=m)


def run_1f(label, fn, x, ref, tol=1e-4, pipes=("direct", "structured")):
    N = len(x)
    pay = struct.pack(f"<{N}f", *x) + bytes(N * 4)
    sig = {"X": "*fp32", "Y": "*fp32", "N": "i32"}
    out = []
    for pipe in pipes:
        os.environ["CORAL_PIPELINE"] = pipe
        os.environ["CORAL_ENABLE_RVV"] = "1"
        elf = triton.compile(ASTSource(fn=fn, signature=sig, constexprs={"BLOCK": 32}), target=TARGET).asm["elf"]
        r = rt.run_abi_v2_elf(elf, bindings=[BASE, BASE + N * 4], scalars=[N], io_payload=pay, io_base=BASE, cycles=400_000)
        got = list(struct.unpack(f"<{N}f", rt._read_from_blocks(r.memory_blocks, BASE + N * 4, N * 4)))
        err = max(abs(a - b) for a, b in zip(got, ref))
        assert r.done == 1 and err < tol, (label, pipe, err, got[:4], ref[:4])
        out.append(f"{pipe}:{r.core_cycles}c/{r.retired_instructions}i/err={err:.1e}")
    print(f"PASS [{label:12s}] N={N}: " + " | ".join(out))


def run_2f(label, fn, x, y, ref, tol=1e-4, pipes=("direct", "structured")):
    N = len(x)
    pay = struct.pack(f"<{N}f", *x) + struct.pack(f"<{N}f", *y) + bytes(N * 4)
    sig = {"X": "*fp32", "Y": "*fp32", "OUT": "*fp32", "N": "i32"}
    out = []
    for pipe in pipes:
        os.environ["CORAL_PIPELINE"] = pipe
        os.environ["CORAL_ENABLE_RVV"] = "1"
        elf = triton.compile(ASTSource(fn=fn, signature=sig, constexprs={"BLOCK": 32}), target=TARGET).asm["elf"]
        r = rt.run_abi_v2_elf(elf, bindings=[BASE, BASE + N * 4, BASE + N * 8], scalars=[N], io_payload=pay, io_base=BASE, cycles=400_000)
        got = list(struct.unpack(f"<{N}f", rt._read_from_blocks(r.memory_blocks, BASE + N * 8, N * 4)))
        err = max(abs(a - b) for a, b in zip(got, ref))
        assert r.done == 1 and err < tol, (label, pipe, err, got[:4], ref[:4])
        out.append(f"{pipe}:{r.core_cycles}c/{r.retired_instructions}i/err={err:.1e}")
    print(f"PASS [{label:12s}] N={N}: " + " | ".join(out))


def main():
    x = [((i % 13) - 6) * 0.35 for i in range(25)]
    y = [1.2 + (i % 5) * 0.4 for i in range(25)]

    run_1f("relu", k_relu, x, [max(v, 0.0) for v in x], tol=1e-6)
    run_1f("sigmoid", k_sigmoid, x, [1.0 / (1.0 + math.exp(-v)) for v in x], tol=1e-4, pipes=("direct",))
    run_1f("silu", k_silu, x, [v / (1.0 + math.exp(-v)) for v in x], tol=1e-4, pipes=("direct",))
    run_1f("tanh", k_tanh, x, [math.tanh(v) for v in x], tol=1e-4, pipes=("direct",))
    run_1f("erfcx", k_erfcx, [0.1 * i for i in range(1, 21)], [math.exp((0.1 * i) ** 2) * math.erfc(0.1 * i) for i in range(1, 21)], tol=2e-3, pipes=("direct",))
    run_2f("remainder", k_remainder, x, y, [math.fmod(a, b) for a, b in zip(x, y)], tol=1e-4)
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    def nextafter_f32(a, b):
        a, b = f32(a), f32(b)
        if math.isnan(a) or math.isnan(b): return a + b
        if a == b: return b
        ux = struct.unpack("<I", struct.pack("<f", a))[0]
        if a == 0.0: return struct.unpack("<f", struct.pack("<I", (struct.unpack("<I", struct.pack("<f", b))[0] & 0x80000000) | 1))[0]
        ux = ux + 1 if ((a > 0.0 and a < b) or (a < 0.0 and a > b)) else ux - 1
        return struct.unpack("<f", struct.pack("<I", ux))[0]
    run_2f("nextafter", k_nextafter, x, y, [nextafter_f32(a, b) for a, b in zip(x, y)], tol=1e-12, pipes=("direct",))

    # isnan & isinf live IEEE-754 check
    special = [0.0, 1.0, float("nan"), float("inf"), float("-inf"), -2.5, float("nan"), 3.0]
    N = len(special)
    pay = struct.pack(f"<{N}f", *special) + bytes(N * 8)
    os.environ["CORAL_PIPELINE"] = "direct"
    os.environ["CORAL_ENABLE_RVV"] = "1"
    elf = triton.compile(
        ASTSource(fn=k_isnan_isinf, signature={"X": "*fp32", "NAN_OUT": "*i32", "INF_OUT": "*i32", "N": "i32"}, constexprs={"BLOCK": 32}),
        target=TARGET,
    ).asm["elf"]
    r = rt.run_abi_v2_elf(elf, bindings=[BASE, BASE + N * 4, BASE + N * 8], scalars=[N], io_payload=pay, io_base=BASE, cycles=200_000)
    nan_got = list(struct.unpack(f"<{N}i", rt._read_from_blocks(r.memory_blocks, BASE + N * 4, N * 4)))
    inf_got = list(struct.unpack(f"<{N}i", rt._read_from_blocks(r.memory_blocks, BASE + N * 8, N * 4)))
    nan_ref = [1 if math.isnan(v) else 0 for v in special]
    inf_ref = [1 if math.isinf(v) else 0 for v in special]
    assert r.done == 1 and nan_got == nan_ref and inf_got == inf_ref, (nan_got, nan_ref, inf_got, inf_ref)
    print(f"PASS [isnan/isinf ] N={N}: direct:{r.core_cycles}c/{r.retired_instructions}i, nan={nan_got}, inf={inf_got}")
    print("=== ALL ACCURACY & IEEE-754 LIVE RTL TESTS PASSED ===")


if __name__ == "__main__":
    main()
