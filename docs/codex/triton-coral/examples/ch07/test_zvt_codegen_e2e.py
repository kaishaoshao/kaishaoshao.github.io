#!/usr/bin/env python3
"""Ch07 End-to-End Full Zvt Codegen & All-Dtype Lowering Gate Test.

Verifies on locked llvm-zvt:
  1. coral_zvt.S + coral_zvt_host.c -> real RV32+Zvt ELF (all compute variants + vtmv.t.v preload)
  2. CoralZvtIntrinsicsPass (Route B) -> ALL 18/18 Zve32f-legal Zvt opcodes verified via llvm-objdump:
       msetmtype, msettm, msettn, msettk, vtzero, vtdiscard,
       vtmv.v.t, vtmv.t.v,
       vtle8, vtle16, vtle32, vtse8, vtse16, vtse32,
       vtmms.tvv, vtmmu.tvv, vtfmm.tvv, vtfmm.alt.tvv
  3. Host K-major pack reference exact diff=0 across ALL 5 dtypes: i8, u8, f32, f16, bf16
  4. libtriton.so MLIR lowering for ALL 5 dtypes:
       linalg.matmul -> coral.tile_mma -> call @coral_zvt_accumulate_{i8,u8,f32,f16,bf16}
  5. CoralBackend CORAL_ENABLE_ZVT=1 compiled & linked RV32+Zvt ELF
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import triton
import triton.language as tl
from triton._C.libtriton import coral, ir, llvm
from triton.compiler import ASTSource

REPO = Path(__file__).resolve().parents[4]
SDK_CANDIDATES = [
    Path(os.environ["CORAL_LLVM_ROOT"]) if os.environ.get("CORAL_LLVM_ROOT") else None,
    Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install",
    REPO.parent / "llvm-zvt/install",
]
SDK = next((p for p in SDK_CANDIDATES if p is not None and (p / "bin/clang").is_file()), SDK_CANDIDATES[1])
CLANG = str(SDK / "bin/clang")
LLC = str(SDK / "bin/llc")
LLD = str(SDK / "bin/ld.lld")
OBJDUMP = str(SDK / "bin/llvm-objdump")
RT = REPO / "third_party/coral/backend/runtime"
ZVT_MARCH = "rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm"
ZVT_MATTR = "+m,+f,+zicsr,+zve32f,+zvl128b,+zvtbase,+zvt8e,+zvt16e,+zvti8i32mm,+zvtf16f32mm,+zvtf32f32mm"

ALL_18_ZVT_OPCODES = (
    "msetmtype", "msettm", "msettn", "msettk", "vtzero", "vtdiscard",
    "vtmv.v.t", "vtmv.t.v",
    "vtle8", "vtle16", "vtle32", "vtse8", "vtse16", "vtse32",
    "vtmms.tvv", "vtmmu.tvv", "vtfmm.tvv", "vtfmm.alt.tvv",
)


def _check_opcodes(label: str, dis: str, required: tuple[str, ...]) -> None:
    missing = [op for op in required if not re.search(rf"\b{re.escape(op)}\b", dis)]
    assert not missing, f"[{label}] missing Zvt opcodes: {missing}\n{dis[:1200]}"


def test_1_asm_microkernels_elf():
    with tempfile.TemporaryDirectory(prefix="coral-zvt-asm-") as td:
        td = Path(td)
        zvt_o = td / "coral_zvt.o"
        host_o = td / "coral_zvt_host.o"
        main_c = td / "main.c"
        main_o = td / "main.o"
        elf = td / "zvt_all.elf"
        main_c.write_text(
            "#include <stdint.h>\n"
            "extern void coral_zvt_accumulate_i8(const int8_t*, const int8_t*, int32_t*);\n"
            "extern void coral_zvt_accumulate_u8(const uint8_t*, const uint8_t*, int32_t*);\n"
            "extern void coral_zvt_accumulate_f32(const float*, const float*, float*);\n"
            "extern void coral_zvt_accumulate_f16(const uint16_t*, const uint16_t*, float*);\n"
            "extern void coral_zvt_accumulate_bf16(const uint16_t*, const uint16_t*, float*);\n"
            "extern void coral_zvt_tile_preload_f32_16x16x4(const float*, const float*, float*);\n"
            "int8_t ga[512], gb[512]; int32_t gc[256]; float fa[256], fb[256], fc[256]; uint16_t ha[256], hb[256];\n"
            "void _start(void) {\n"
            "  coral_zvt_accumulate_i8(ga, gb, gc);\n"
            "  coral_zvt_accumulate_u8((uint8_t*)ga, (uint8_t*)gb, gc);\n"
            "  coral_zvt_accumulate_f32(fa, fb, fc);\n"
            "  coral_zvt_accumulate_f16(ha, hb, fc);\n"
            "  coral_zvt_accumulate_bf16(ha, hb, fc);\n"
            "  coral_zvt_tile_preload_f32_16x16x4(fa, fb, fc);\n"
            "}\n"
        )
        subprocess.run([CLANG, "-target", "riscv32-unknown-elf", f"-march={ZVT_MARCH}", "-mabi=ilp32", "-c", str(RT / "coral_zvt.S"), "-o", str(zvt_o)], check=True)
        subprocess.run([CLANG, "-target", "riscv32-unknown-elf", f"-march={ZVT_MARCH}", "-mabi=ilp32", "-O2", "-ffreestanding", "-c", str(RT / "coral_zvt_host.c"), "-o", str(host_o)], check=True)
        subprocess.run([CLANG, "-target", "riscv32-unknown-elf", f"-march={ZVT_MARCH}", "-mabi=ilp32", "-O2", "-ffreestanding", "-c", str(main_c), "-o", str(main_o)], check=True)
        subprocess.run([LLD, "-m", "elf32lriscv", "-static", "-e", "_start", str(main_o), str(host_o), str(zvt_o), "-o", str(elf)], check=True)
        dis = subprocess.check_output([OBJDUMP, "-d", f"--mattr={ZVT_MATTR}", str(elf)], text=True)
        _check_opcodes("asm_microkernels", dis, (
            "msetmtype", "msettn", "vtzero", "vtdiscard",
            "vtmv.v.t", "vtmv.t.v", "vtmms.tvv", "vtmmu.tvv", "vtfmm.tvv", "vtfmm.alt.tvv",
        ))
        print(f"PASS 1/5: coral_zvt.S all-dtype ELF linked ({elf.stat().st_size}B) — i8/u8/f32/f16/bf16 + vtmv.t.v preload!")


def test_2_route_b_all_18_zvt_intrinsics():
    mlir_src = """
module {
  llvm.func @coral_zvt_intr_config(i32, i32, i32) -> i32
  llvm.func @coral_zvt_intr_tile_io(!llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_zvt_intr_vtmv_roundtrip(!llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_zvt_intr_mm_all(!llvm.ptr, !llvm.ptr)
}
"""
    with tempfile.TemporaryDirectory(prefix="coral-zvt-intr-") as td:
        td = Path(td)
        p = td / "zvt_intr.mlir"
        p.write_text(mlir_src)
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(p), ctx)
        pm = ir.pass_manager(ctx)
        coral.passes.add_coral_zvt_intrinsics(pm)
        pm.run(mod, "coral_zvt_intr")
        ll_ctx = llvm.context()
        ll_p = td / "zvt_intr.ll"
        o_p = td / "zvt_intr.o"
        ll_p.write_text(str(llvm.to_module(mod, ll_ctx)))
        subprocess.run([
            LLC, "-mtriple=riscv32-unknown-elf", f"-mattr={ZVT_MATTR}",
            "-O2", "-filetype=obj", str(ll_p), "-o", str(o_p),
        ], check=True)
        dis = subprocess.check_output([OBJDUMP, "-d", f"--mattr={ZVT_MATTR}", str(o_p)], text=True)
        _check_opcodes("route_b_all_18", dis, ALL_18_ZVT_OPCODES)
        print(f"PASS 2/5: CoralZvtIntrinsicsPass (Route B) emitted ALL 18/18 Zve32f-legal Zvt opcodes ({o_p.stat().st_size}B obj)!")


def test_3_host_ref_all_5_dtypes():
    with tempfile.TemporaryDirectory(prefix="coral-zvt-ref-") as td:
        exe = Path(td) / "host_ref"
        subprocess.run(["cc", "-O2", "-DCORAL_ZVT_HOST_REF", str(RT / "coral_zvt_host.c"), "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True).strip()
        assert "PASS HOST REF" in out, out
        print(f"PASS 3/5: {out}")


def test_4_mlir_lowering_all_5_dtypes():
    cases = [
        ("i8_signed", "memref<16x32xi8>", "memref<32x16xi8>", "memref<16x16xi32>", "cast_signed", "coral_zvt_accumulate_i8"),
        ("u8_unsigned", "memref<16x32xi8>", "memref<32x16xi8>", "memref<16x16xi32>", "cast_unsigned", "coral_zvt_accumulate_u8"),
        ("f32", "memref<16x16xf32>", "memref<16x16xf32>", "memref<16x16xf32>", "cast_signed", "coral_zvt_accumulate_f32"),
        ("f16", "memref<16x16xf16>", "memref<16x16xf16>", "memref<16x16xf32>", "cast_signed", "coral_zvt_accumulate_f16"),
        ("bf16", "memref<16x16xbf16>", "memref<16x16xbf16>", "memref<16x16xf32>", "cast_signed", "coral_zvt_accumulate_bf16"),
    ]
    with tempfile.TemporaryDirectory(prefix="coral-zvt-mlir5-") as td:
        for label, ta, tb, tc, cast_attr, expect_callee in cases:
            src = f"""
module {{
  func.func @mm_{label}(%a: {ta}, %b: {tb}, %c: {tc}) {{
    linalg.matmul {{cast = #linalg.type_fn<{cast_attr}>}} ins(%a, %b : {ta}, {tb}) outs(%c : {tc})
    return
  }}
}}
"""
            p = Path(td) / f"{label}.mlir"
            p.write_text(src)
            ctx = ir.context()
            ir.load_dialects(ctx)
            coral.load_dialects(ctx)
            mod = ir.parse_mlir_module(str(p), ctx)
            pm = ir.pass_manager(ctx)
            coral.passes.add_coral_linalg_to_tile(pm)
            coral.passes.add_coral_tile_to_device_call(pm)
            pm.run(mod, f"zvt_{label}")
            out_ir = str(mod)
            assert f"call @{expect_callee}" in out_ir, f"[{label}] missing @{expect_callee}:\n{out_ir}"
    print("PASS 4/5: libtriton.so lowered ALL 5 dtypes (i8/u8/f32/f16/bf16) linalg.matmul -> coral.tile_mma -> call @coral_zvt_accumulate_*!")


def test_5_backend_enable_zvt_elf():
    @triton.jit
    def add_k(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)

    old = os.environ.get("CORAL_ENABLE_ZVT")
    os.environ["CORAL_ENABLE_ZVT"] = "1"
    try:
        tgt = triton.runtime.driver.active.get_current_target()
        src = ASTSource(fn=add_k, signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "n": "i32"}, constexprs={"BLOCK": 16})
        compiled = triton.compile(src, target=tgt, options={})
        elf_len = len(compiled.asm["elf"])
        assert elf_len > 0 and getattr(compiled.metadata, "coral_zvt_enabled", False) is True
        print(f"PASS 5/5: CoralBackend CORAL_ENABLE_ZVT=1 compiled & linked ELF ({elf_len}B, coral_zvt_enabled=True)")
    finally:
        if old is None:
            os.environ.pop("CORAL_ENABLE_ZVT", None)
        else:
            os.environ["CORAL_ENABLE_ZVT"] = old


def main():
    test_1_asm_microkernels_elf()
    test_2_route_b_all_18_zvt_intrinsics()
    test_3_host_ref_all_5_dtypes()
    test_4_mlir_lowering_all_5_dtypes()
    test_5_backend_enable_zvt_elf()
    print("=== ALL 5/5 FULL 18-OPCODE / 5-DTYPE ZVT CODEGEN GATES PASSED ===")


if __name__ == "__main__":
    main()
