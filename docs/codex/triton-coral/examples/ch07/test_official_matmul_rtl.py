#!/usr/bin/env python3
"""Compile & run REAL OFFICIAL Triton 03-matrix-multiplication.py (matmul_kernel) LIVE on coral-rvv-sim RTL."""
from __future__ import annotations

import ast
import math
import pathlib
import struct
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral import rtl_transport as rt
from triton.backends.coral.abi import pack_frame
from triton.compiler import ASTSource

TARGET = GPUTarget("coral", "coral-rv32", 1)
TUT_FILE = pathlib.Path(__file__).resolve().parents[4] / "python" / "tutorials" / "03-matrix-multiplication.py"


def load_matmul():
    src = TUT_FILE.read_text()
    tree = ast.parse(src, filename=str(TUT_FILE))
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (
            node.name == "leaky_relu"
            or any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
        ):
            node.decorator_list = [
                d for d in node.decorator_list if isinstance(d, ast.Attribute) and d.attr == "jit"
            ]
            kept.append(node)
    ns = {"__name__": "tut03", "__file__": str(TUT_FILE), "triton": triton, "tl": tl}
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(TUT_FILE), "exec"), ns)
    return ns["matmul_kernel"]


def run_case(elf, M: int, N: int, K: int, label: str):
    A = [(((i * 7 + k * 3) % 11) - 5) * 0.25 for i in range(M) for k in range(K)]
    B = [(((k * 5 + j * 11) % 9) - 4) * 0.25 for k in range(K) for j in range(N)]
    C_ref = [
        sum(A[i * K + k] * B[k * N + j] for k in range(K))
        for i in range(M) for j in range(N)
    ]
    # Place buffers right after .bss safely inside [0x10100, 0x17000)
    # Check ELF end address so we don't overlap .bss!
    base = 0x13800
    a_off = 0
    b_off = (M * K * 4 + 15) & ~15
    c_off = b_off + ((K * N * 4 + 15) & ~15)
    total = c_off + M * N * 4
    assert base + total <= 0x17000, f"DTCM overflow: 0x{base+total:x}"
    buf = bytearray(total)
    buf[a_off : a_off + M * K * 4] = struct.pack(f"<{M*K}f", *A)
    buf[b_off : b_off + K * N * 4] = struct.pack(f"<{K*N}f", *B)

    grid_x = math.ceil(M / 16) * math.ceil(N / 16)
    cyc, ins = 0, 0
    for pid in range(grid_x):
        frame = pack_frame(
            3,
            [base + a_off, base + b_off, base + c_off],
            [M, N, K, K, 1, N, 1, N, 1],
            program_id=(pid, 0, 0),
            grid=(grid_x, 1, 1),
            core_id=0,
            done=0x10080,
        )
        patched = rt._patch_elf_with_segments(
            elf, [(0x10000, frame), (0x10080, b"\x00\x00\x00\x00"), (base, bytes(buf))]
        )
        rec, blocks = rt._run_patched_elf(patched, sim=rt._default_rtl_sim(), cycles=800000)
        done = struct.unpack("<I", rt._read_from_blocks(blocks, 0x10080, 4))[0]
        assert done == 1, f"{label} pid={pid} done={done}"
        buf = bytearray(rt._read_from_blocks(blocks, base, total))
        cyc += rec["core_cycles"]
        ins += rec["retired_instructions"]

    C_got = list(struct.unpack(f"<{M*N}f", buf[c_off : c_off + M * N * 4]))
    max_err = max(abs(x - y) for x, y in zip(C_got, C_ref))
    # 03-matmul rounds final accumulator through FP16 (~1e-3 tol for sums around ±5)
    assert max_err < 1e-2, (label, max_err, C_got[:6], C_ref[:6])
    print(f"PASS official [03-matmul:{label}] {M}x{K}x{N} (grid={grid_x}): elf={len(elf)}B, max_err={max_err:.2e}, cycles={cyc}, insns={ins}")


def main():
    fn = load_matmul()
    elf = triton.compile(
        ASTSource(
            fn=fn,
            signature={
                "a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32",
                "M": "i32", "N": "i32", "K": "i32",
                "stride_am": "i32", "stride_ak": "i32",
                "stride_bk": "i32", "stride_bn": "i32",
                "stride_cm": "i32", "stride_cn": "i32",
            },
            constexprs={
                "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 16,
                "GROUP_SIZE_M": 4, "ACTIVATION": "",
            },
        ),
        target=TARGET,
    ).asm["elf"]
    print(f"COMPILED official 03-matmul ELF: {len(elf)}B")
    run_case(elf, 16, 16, 16, "single-tile")
    run_case(elf, 20, 18, 35, "multi-tile-tail")
    print("ALL OFFICIAL 03-MATRIX-MULTIPLICATION CASES PASSED LIVE ON coral-rvv-sim RTL!")


if __name__ == "__main__":
    main()
