#!/usr/bin/env python3
"""End-to-end test of CORAL_PIPELINE=structured on real @triton.jit kernels LIVE on coral-rvv-sim RTL.

Verifies the full mid-end pipeline:
  TTIR -> tts.{make_tptr,load,store} + linalg.generic
       -> StructuredToMemref -> Canonicalize/CSE
       -> CoralOpt (QDQ / ElementwiseFusion / DTCMTiling / ZvtPacking / LoopInterchange)
       -> OneShotBufferize -> StaticMemoryPlanner -> SoftwarePipelining
       -> StandardLLVM (32-bit index) -> BarePtr Coral ABI wrapper -> RV32V ELF -> RTL!

Compares direct vs structured side-by-side on real RTL cycles, instructions, and ELF bytes.
"""
from __future__ import annotations

import os
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import struct
import triton
import triton.language as tl
from triton._C.libtriton import coral, ir
from triton.backends.compiler import GPUTarget
from triton.backends.coral import rtl_transport as rt
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
BASE = 0x12000


@triton.jit
def vec_add_s(X, Y, Z, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    tl.store(Z + offs, tl.load(X + offs, mask=m) + tl.load(Y + offs, mask=m), mask=m)


@triton.jit
def fused_chain_s(A, B, C, OUT, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    a = tl.load(A + offs, mask=m, other=0.0)
    b = tl.load(B + offs, mask=m, other=0.0)
    c = tl.load(C + offs, mask=m, other=0.0)
    v = a * b + c
    z = tl.where(v > 0.0, v, 0.0)
    tl.store(OUT + offs, z, mask=m)


def compile_with_pipeline(fn, sig, cexpr, pipeline: str, enable_rvv: str = "1"):
    os.environ["CORAL_PIPELINE"] = pipeline
    os.environ["CORAL_ENABLE_RVV"] = enable_rvv
    return triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cexpr), target=TARGET)


def check_midend_ir():
    """Inspect real TTIR -> tts -> linalg.generic -> fused IR counts."""
    os.environ["CORAL_PIPELINE"] = "direct"
    c = triton.compile(
        ASTSource(
            fn=fused_chain_s,
            signature={"A": "*fp32", "B": "*fp32", "C": "*fp32", "OUT": "*fp32", "N": "i32"},
            constexprs={"BLOCK": 32},
        ),
        target=TARGET,
    )
    ttir_text = c.asm["ttir"]
    import tempfile
    from pathlib import Path
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as tf:
        tf.write(ttir_text)
        p = Path(tf.name)
    try:
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)

        mod1 = ir.parse_mlir_module(str(p), ctx)
        pm1 = ir.pass_manager(ctx)
        coral.passes.add_coral_triton_to_structured(pm1)
        pm1.run(mod1, "tts_only")
        s1 = str(mod1)
        assert "tts.make_tptr" in s1 and "tts.load" in s1 and "tts.store" in s1, s1
        before_gen = s1.count("linalg.generic")

        mod2 = ir.parse_mlir_module(str(p), ctx)
        pm2 = ir.pass_manager(ctx)
        coral.passes.add_coral_triton_to_structured(pm2)
        coral.passes.add_coral_structured_to_memref(pm2)
        coral.passes.add_coral_elementwise_fusion(pm2, 16, 16)
        pm2.run(mod2, "tts_fused")
        s2 = str(mod2)
        after_gen = s2.count("linalg.generic")
        assert after_gen < before_gen, f"expected fusion ({before_gen} -> {after_gen}):\n{s2}"
        print(f"PASS IR fusion check on REAL @triton.jit fused_chain_s: tts={{make_tptr,load,store}} OK, linalg.generic {before_gen} -> {after_gen}")
    finally:
        p.unlink(missing_ok=True)


def run_vec_add_compare(N: int, BLOCK: int):
    x = [((i % 13) - 6) * 0.5 for i in range(N)]
    y = [((i % 7) - 3) * 0.25 for i in range(N)]
    ref = [a + b for a, b in zip(x, y)]
    pay = struct.pack(f"<{N}f", *x) + struct.pack(f"<{N}f", *y) + bytes(N * 4)
    binds = [BASE, BASE + N * 4, BASE + N * 8]
    sig = {"X": "*fp32", "Y": "*fp32", "Z": "*fp32", "N": "i32"}
    res_map = {}
    for pipe in ("direct", "structured"):
        comp = compile_with_pipeline(vec_add_s, sig, {"BLOCK": BLOCK}, pipe, "1")
        elf = comp.asm["elf"]
        r = rt.run_abi_v2_elf(elf, bindings=binds, scalars=[N], io_payload=pay, io_base=BASE, cycles=400_000)
        got = list(struct.unpack(f"<{N}f", rt._read_from_blocks(r.memory_blocks, BASE + N * 8, N * 4)))
        err = max(abs(a - b) for a, b in zip(got, ref))
        assert r.done == 1 and err < 1e-6, (pipe, r.done, err)
        res_map[pipe] = (r.core_cycles, r.retired_instructions, len(elf), err)
    dc, di, de, _ = res_map["direct"]
    sc, si, se, serr = res_map["structured"]
    print(f"PASS vec_add_s (N={N}, BLOCK={BLOCK}): direct cyc={dc}/ins={di}/elf={de}B | structured cyc={sc}/ins={si}/elf={se}B ({dc/sc:.2f}x), err={serr:.1e}")


def run_fused_chain_compare(N: int, BLOCK: int):
    a = [((i % 17) - 8) * 0.25 for i in range(N)]
    b = [((i % 11) - 5) * 0.5 for i in range(N)]
    c = [((i % 7) - 3) * 0.125 for i in range(N)]
    ref = [max(ai * bi + ci, 0.0) for ai, bi, ci in zip(a, b, c)]
    pay = struct.pack(f"<{N}f", *a) + struct.pack(f"<{N}f", *b) + struct.pack(f"<{N}f", *c) + bytes(N * 4)
    binds = [BASE, BASE + N * 4, BASE + N * 8, BASE + N * 12]
    sig = {"A": "*fp32", "B": "*fp32", "C": "*fp32", "OUT": "*fp32", "N": "i32"}
    from triton.backends.coral.abi import pack_frame
    res_map = {}
    for pipe in ("direct", "structured"):
        comp = compile_with_pipeline(fused_chain_s, sig, {"BLOCK": BLOCK}, pipe, "1")
        elf = comp.asm["elf"]
        frame = pack_frame(3, binds, [N], program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=0x10080)
        patched = rt._patch_elf_with_segments(elf, [(0x10000, frame), (0x10080, b"\x00\x00\x00\x00"), (BASE, pay)])
        rec, blocks = rt._run_patched_elf(patched, sim=rt._default_rtl_sim(), cycles=400_000)
        done = struct.unpack("<I", rt._read_from_blocks(blocks, 0x10080, 4))[0]
        got = list(struct.unpack(f"<{N}f", rt._read_from_blocks(blocks, BASE + N * 12, N * 4)))
        err = max(abs(x - y) for x, y in zip(got, ref))
        assert done == 1 and err < 1e-5, (pipe, done, err)
        res_map[pipe] = (rec["core_cycles"], rec["retired_instructions"], len(elf), err)
    dc, di, de, _ = res_map["direct"]
    sc, si, se, serr = res_map["structured"]
    print(f"PASS fused_chain_s (N={N}, BLOCK={BLOCK}): direct cyc={dc}/ins={di}/elf={de}B | structured cyc={sc}/ins={si}/elf={se}B ({dc/sc:.2f}x), err={serr:.1e}")


def main():
    check_midend_ir()
    run_vec_add_compare(37, 64)
    run_vec_add_compare(100, 128)
    run_fused_chain_compare(100, 128)
    print("=== ALL END-TO-END STRUCTURED PIPELINE LIVE RTL TESTS PASSED ===")


if __name__ == "__main__":
    main()
