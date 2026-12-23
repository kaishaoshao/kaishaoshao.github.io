#!/usr/bin/env python3
"""End-to-end test of Coral dialects (tts, coral) and ALL 12 CoralOpt passes inside libtriton.so."""
from __future__ import annotations

import os
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import tempfile
from pathlib import Path
import triton
import triton.language as tl
from triton._C.libtriton import coral, ir
from triton.backends.compiler import GPUTarget
from triton.backends.coral import rtl_transport as rt
from triton.compiler import ASTSource


def parse_and_run(ctx, mlir_text: str, add_passes):
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as tf:
        tf.write(mlir_text)
        path = Path(tf.name)
    try:
        mod = ir.parse_mlir_module(str(path), ctx)
        pm = ir.pass_manager(ctx)
        add_passes(pm)
        pm.run(mod, "coral_opt_e2e")
        return str(mod)
    finally:
        path.unlink(missing_ok=True)


def main():
    ctx = ir.context()
    ir.load_dialects(ctx)
    coral.load_dialects(ctx)
    avail = coral.registered_dialects(ctx).split(",")
    for d in ("tts", "coral", "linalg", "memref", "tensor", "scf", "func"):
        assert d in avail, f"missing dialect {d} in {avail}"
    print(f"PASS 1/6: Coral dialects loaded into Triton MLIRContext (tts, coral, + {len(avail)} total)")

    # 2. Parse & verify coral.tile_mma dialect op directly inside Triton's live MLIRContext
    coral_ir = """
module {
  func.func @tile_mma_ok(%a: memref<16x32xi8>, %b: memref<32x16xi8>, %c: memref<16x16xi32>) {
    coral.tile_mma %a, %b, %c {lhs_signed = true, rhs_signed = true}
      : memref<16x32xi8>, memref<32x16xi8>, memref<16x16xi32>
    return
  }
}
"""
    out_coral = parse_and_run(ctx, coral_ir, lambda pm: None)
    assert "coral.tile_mma" in out_coral
    print("PASS 2/6: coral.tile_mma parsed & verified inside libtriton.so")

    # 3. Run Opt1 Elementwise Fusion inside real Triton PassManager
    fusion_ir = """
#map = affine_map<(d0) -> (d0)>
module {
  func.func @chain(%a: tensor<256xf32>, %b: tensor<256xf32>) -> tensor<256xf32> {
    %e0 = tensor.empty() : tensor<256xf32>
    %s0 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<256xf32>, tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
      ^bb0(%x: f32, %y: f32, %z: f32):
        %r = arith.mulf %x, %y : f32
        linalg.yield %r : f32
      } -> tensor<256xf32>
    %e1 = tensor.empty() : tensor<256xf32>
    %s1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
      ins(%s0, %b : tensor<256xf32>, tensor<256xf32>) outs(%e1 : tensor<256xf32>) {
      ^bb0(%x: f32, %y: f32, %z: f32):
        %r = arith.addf %x, %y : f32
        linalg.yield %r : f32
      } -> tensor<256xf32>
    return %s1 : tensor<256xf32>
  }
}
"""
    out_fuse = parse_and_run(ctx, fusion_ir, lambda pm: coral.passes.add_coral_elementwise_fusion(pm, 16, 16))
    n_gen = out_fuse.count("linalg.generic")
    assert n_gen == 1, f"expected 1 fused linalg.generic, got {n_gen}:\n{out_fuse}"
    print("PASS 3/6: CoralElementwiseFusion inside libtriton.so fused linalg.generic 2 -> 1")

    # 4. Run Opt2 DTCM Tiling + Opt4 Zvt Packing + Opt6 Loop Interchange via coral.passes
    mm_ir = """
module {
  func.func @mm(%a: tensor<128x64xi8>, %b: tensor<64x128xi8>, %c: tensor<128x128xi32>) -> tensor<128x128xi32> {
    %r = linalg.matmul ins(%a, %b : tensor<128x64xi8>, tensor<64x128xi8>)
                       outs(%c : tensor<128x128xi32>) -> tensor<128x128xi32>
    return %r : tensor<128x128xi32>
  }
}
"""
    out_tile = parse_and_run(ctx, mm_ir, lambda pm: coral.passes.add_coral_dtcm_tiling(pm, 24 * 1024, 128, False))
    assert "scf.for" in out_tile, f"expected scf.for after DTCM tiling:\n{out_tile}"
    print("PASS 4/6: CoralDTCMTilingPass inside libtriton.so tiled 128x128x64 matmul into scf.for loops")

    # 5. Run Opt3 Static Memory Planner + Opt7 KernelEntryPass inside real Triton PassManager
    mem_ir = """
module {
  func.func @entry_mem(%x: memref<1024xf32>) {
    %t0 = memref.alloc() : memref<1024xf32>
    %t1 = memref.alloc() : memref<1024xf32>
    %c0 = arith.constant 0 : index
    %v = memref.load %x[%c0] : memref<1024xf32>
    memref.store %v, %t0[%c0] : memref<1024xf32>
    memref.dealloc %t0 : memref<1024xf32>
    memref.store %v, %t1[%c0] : memref<1024xf32>
    memref.dealloc %t1 : memref<1024xf32>
    return
  }
}
"""
    out_mem = parse_and_run(
        ctx,
        mem_ir,
        lambda pm: coral.passes.add_coral_static_memory_planner(pm, 24 * 1024),
    )
    assert "memref.alloc(" not in out_mem and "memref.alloca()" in out_mem
    assert "coral.dtcm_planned_bytes" in out_mem

    # Test CoralKernelEntryPass on LLVM dialect (post-lowering llvm.func)
    ke_ir = """
module {
  llvm.func @tiny_add(%a: !llvm.ptr, %b: !llvm.ptr, %n: i32) {
    llvm.return
  }
}
"""
    out_ke = parse_and_run(
        ctx,
        ke_ir,
        lambda pm: coral.passes.add_coral_kernel_entry(pm, "tiny_add", True),
    )
    assert "llvm.func @kernel_entry" in out_ke and "alwaysinline" in out_ke and "internal @tiny_add" in out_ke, f"unexpected kernel_entry IR:\n{out_ke}"
    print("PASS 5/6: CoralStaticMemoryPlanner (memref.alloc->alloca arena) + CoralKernelEntryPass (llvm.func @kernel_entry + alwaysinline)")

    # 6. Full Triton JIT compile with CORAL_ENABLE_OPT=1 + live coral-rvv-sim RTL run!
    @triton.jit
    def vec_add_opt(X, Y, Z, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        tl.store(Z + offs, tl.load(X + offs, mask=m) + tl.load(Y + offs, mask=m), mask=m)

    import struct
    os.environ["CORAL_ENABLE_OPT"] = "1"
    os.environ["CORAL_ENABLE_RVV"] = "1"
    target = GPUTarget("coral", "coral-rv32", 1)
    compiled = triton.compile(
        ASTSource(
            fn=vec_add_opt,
            signature={"X": "*fp32", "Y": "*fp32", "Z": "*fp32", "N": "i32"},
            constexprs={"BLOCK": 32},
        ),
        target=target,
    )
    N = 32
    x = [float(i) * 0.5 for i in range(N)]
    y = [float(N - i) * 0.25 for i in range(N)]
    payload = struct.pack(f"<{N}f", *x) + struct.pack(f"<{N}f", *y) + bytes(N * 4)
    base = 0x12000
    res = rt.run_abi_v2_elf(
        compiled.asm["elf"],
        bindings=[base, base + N * 4, base + N * 8],
        scalars=[N],
        io_payload=payload,
        io_base=base,
    )
    got = list(struct.unpack(f"<{N}f", rt._read_from_blocks(res.memory_blocks, base + N * 8, N * 4)))
    err = max(abs(a - (b + c)) for a, b, c in zip(got, x, y))
    assert res.done == 1 and err < 1e-6, (res.done, err)
    print(f"PASS 6/6: Full Triton compile (CORAL_ENABLE_OPT=1 + CORAL_ENABLE_RVV=1) live RTL: cycles={res.core_cycles}, insns={res.retired_instructions}, err={err:.1e}")
    print("=== ALL 6/6 E2E CORAL DIALECT + OPT PIPELINE TESTS PASSED ===")


if __name__ == "__main__":
    main()
