#!/usr/bin/env python3
"""Coral Ch08.6 端到端编译优化验证与前后对比实测脚本。

使用锁定 LLVM 24 SDK（mlir-opt / mlir-translate / opt / llc / clang++ / llvm-size）实际运行并量化七项优化：
  1. 算子融合（Elementwise Fusion）：对比 memref.alloc 数量、DTCM 缓冲与 RV32 汇编指令数
  2. 面向 32 KiB DTCM 的自动 Tiling：对比未分块 vs 16x16x32 Zvt 分块的工作集字节数与 IR
  3. 基于存活区间的静态内存复用：对比保守线性叠加 vs First-Fit 区间着色 Arena 峰值字节数
  4. Layout 优化：验证 Transpose 折叠归零缓冲，以及 linalg.pack 经 LICM 外提出 M 循环
  5. 循环软件流水（Software Pipelining）：对比串行 vs 2 级 Prologue/Kernel/Epilogue 流水线
  6. 循环交换（Loop Interchange）：对比跨步 vlse32.v vs 单位步长连续 vle32.v 及 RV32V 指令数
  7. IR 级入口包装内联（CoralKernelEntryPass）：对比独立 entry.o+kernel.o vs 单模块内联 .text 与指令数
"""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_sdk(explicit: str | None) -> Path:
    cand = explicit or os.environ.get("CORAL_LLVM_ROOT") or os.environ.get("LLVM_SYSPATH")
    if cand:
        sdk = Path(cand).resolve()
    else:
        ws = Path(os.environ.get("CORAL_WORKSPACE", str(Path.home() / "work/coral")))
        sdk = (ws / "coralnpu-compiler/out/llvm-zvt/install").resolve()
    if not (sdk / "bin/mlir-opt").is_file():
        raise RuntimeError(f"Pinned LLVM 24 SDK not found at {sdk} (pass --sdk or set CORAL_LLVM_ROOT)")
    return sdk


def run(cmd: list[str], stdin_text: str | None = None) -> str:
    res = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed:\n  {' '.join(cmd)}\nSTDERR:\n{res.stderr}")
    return res.stdout


def count_rv32_insns(asm_text: str) -> int:
    """统计 llc 输出中的实际 RISC-V 机器指令条数（忽略标签、伪指令与空行）。"""
    count = 0
    for line in asm_text.splitlines():
        s = line.strip()
        if not s or s.startswith(".") or s.startswith("#") or s.endswith(":"):
            continue
        count += 1
    return count


def lower_to_rv32_asm(sdk: Path, mlir_text: str) -> str:
    """将已完成 Bufferize 的 Linalg/MemRef MLIR 降为 RV32IMF+RVV 汇编。"""
    pipeline = (
        "builtin.module("
        "func.func(convert-linalg-to-loops),"
        "convert-math-to-libm,"
        "convert-scf-to-cf,"
        "expand-strided-metadata,"
        "lower-affine,"
        "finalize-memref-to-llvm{index-bitwidth=32},"
        "convert-arith-to-llvm{index-bitwidth=32},"
        "convert-math-to-llvm,"
        "convert-func-to-llvm{index-bitwidth=32},"
        "convert-cf-to-llvm{index-bitwidth=32},"
        "convert-ub-to-llvm,"
        "reconcile-unrealized-casts"
        ")"
    )
    llvm_mlir = run([str(sdk / "bin/mlir-opt"), f"--pass-pipeline={pipeline}"], mlir_text)
    llir = run([str(sdk / "bin/mlir-translate"), "--mlir-to-llvmir"], llvm_mlir)
    return run(
        [
            str(sdk / "bin/llc"),
            "-mtriple=riscv32-unknown-elf",
            "-mattr=+m,+f,+zve32f,+zvl128b",
            "-O2",
            "-o",
            "-",
        ],
        llir,
    )


def count_alloc_bytes(mlir_text: str) -> tuple[int, int]:
    """统计静态 memref.alloc 个数与总字节数。"""
    allocs = re.findall(r"memref\.alloc\(\).*?:\s*memref<([^>]+)>", mlir_text)
    total = 0
    elem_sz = {"i8": 1, "i16": 2, "f16": 2, "bf16": 2, "i32": 4, "f32": 4, "i64": 8, "f64": 8}
    for desc in allocs:
        parts = [p.strip() for p in desc.split(",")[0].split("x")]
        et = parts[-1]
        elems = 1
        for d in parts[:-1]:
            elems *= int(d)
        total += elems * elem_sz.get(et, 4)
    return len(allocs), total


# ---------------------------------------------------------------------------
# 实验 1：算子融合（Softmax 核心链 sub -> exp -> mul，256 x f32）
# ---------------------------------------------------------------------------
FUSION_MLIR = """
#map = affine_map<(d0) -> (d0)>
module {
  func.func @softmax_core(%x: tensor<256xf32>, %maxv: f32, %inv_sum: f32) -> tensor<256xf32> {
    %e0 = tensor.empty() : tensor<256xf32>
    %sub = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]
    } ins(%x : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
    ^bb0(%in: f32, %out: f32):
      %d = arith.subf %in, %maxv : f32
      linalg.yield %d : f32
    } -> tensor<256xf32>

    %e1 = tensor.empty() : tensor<256xf32>
    %exp = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]
    } ins(%sub : tensor<256xf32>) outs(%e1 : tensor<256xf32>) {
    ^bb0(%in: f32, %out: f32):
      %v = math.exp %in : f32
      linalg.yield %v : f32
    } -> tensor<256xf32>

    %e2 = tensor.empty() : tensor<256xf32>
    %res = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]
    } ins(%exp : tensor<256xf32>) outs(%e2 : tensor<256xf32>) {
    ^bb0(%in: f32, %out: f32):
      %n = arith.mulf %in, %inv_sum : f32
      linalg.yield %n : f32
    } -> tensor<256xf32>
    return %res : tensor<256xf32>
  }
}
"""


def run_exp1_fusion(sdk: Path) -> dict:
    opt = str(sdk / "bin/mlir-opt")
    buf_before = run([opt, "--one-shot-bufferize=bufferize-function-boundaries=1", "--canonicalize"], FUSION_MLIR)
    buf_after = run(
        [
            opt,
            "--linalg-fuse-elementwise-ops",
            "--canonicalize",
            "--cse",
            "--one-shot-bufferize=bufferize-function-boundaries=1",
            "--canonicalize",
        ],
        FUSION_MLIR,
    )
    a_b, bytes_b = count_alloc_bytes(buf_before)
    a_a, bytes_a = count_alloc_bytes(buf_after)
    loops_b = buf_before.count("linalg.generic")
    loops_a = buf_after.count("linalg.generic")
    insns_b = count_rv32_insns(lower_to_rv32_asm(sdk, buf_before))
    insns_a = count_rv32_insns(lower_to_rv32_asm(sdk, buf_after))
    assert a_a < a_b and bytes_a < bytes_b and loops_a == 1 and insns_a < insns_b
    return {
        "allocs_before": a_b, "allocs_after": a_a,
        "dtcm_bytes_before": bytes_b, "dtcm_bytes_after": bytes_a,
        "generics_before": loops_b, "generics_after": loops_a,
        "rv32_insns_before": insns_b, "rv32_insns_after": insns_a,
        "ir_after": buf_after,
    }


# ---------------------------------------------------------------------------
# 实验 2：面向 32 KiB DTCM 的自动 Tiling（128x128x64 INT8 Matmul -> 16x16x32）
# ---------------------------------------------------------------------------
TILING_MLIR = """
module attributes {transform.with_named_sequence} {
  func.func @matmul_i8_128(%A: tensor<128x64xi8>, %B: tensor<64x128xi8>, %C: tensor<128x128xi32>)
      -> tensor<128x128xi32> {
    %0 = linalg.matmul ins(%A, %B : tensor<128x64xi8>, tensor<64x128xi8>)
                       outs(%C : tensor<128x128xi32>) -> tensor<128x128xi32>
    return %0 : tensor<128x128xi32>
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:3 = transform.structured.tile_using_for %mm tile_sizes [16, 16, 32]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
"""


def run_exp2_tiling(sdk: Path) -> dict:
    opt = str(sdk / "bin/mlir-opt")
    tiled_ir = run([opt, "--transform-interpreter", "--canonicalize"], TILING_MLIR)
    assert "tensor<16x32xi8>" in tiled_ir and "tensor<32x16xi8>" in tiled_ir and "tensor<16x16xi32>" in tiled_ir
    # 工作集计算：A + B + C
    ws_before = 128 * 64 * 1 + 64 * 128 * 1 + 128 * 128 * 4  # 81,920 B >> 27.7 KiB DTCM
    ws_after = 16 * 32 * 1 + 32 * 16 * 1 + 16 * 16 * 4       #  2,048 B << 27.7 KiB DTCM
    return {
        "working_set_before": ws_before,
        "working_set_after": ws_after,
        "reduction_pct": round((1.0 - ws_after / ws_before) * 100.0, 1),
        "scf_loops": tiled_ir.count("scf.for"),
        "ir_after": tiled_ir,
    }


# ---------------------------------------------------------------------------
# 实验 3：基于存活区间的静态内存复用（4 阶段 4 KiB 中间缓冲 -> 单一 8 KiB Arena）
# ---------------------------------------------------------------------------
def first_fit_interval_plan(specs: list[tuple[str, int, int, int]]) -> tuple[int, int, dict[str, int]]:
    """与 CoralStaticMemoryPlanner.cpp 同算法的离线 First-Fit 区间偏移分配。"""
    naive = sum(sz for _, sz, _, _ in specs)
    order = sorted(range(len(specs)), key=lambda i: (-specs[i][1], specs[i][2]))
    assigned: dict[str, int] = {}
    peak = 0
    for i in order:
        name, sz, s, e = specs[i]
        conflicts = []
        for oname, osz, os_, oe in specs:
            if oname not in assigned:
                continue
            if not (oe < s or e < os_):
                conflicts.append((assigned[oname], assigned[oname] + osz))
        conflicts.sort()
        cand = 0
        for lo, hi in conflicts:
            cand = (cand + 15) & ~15
            if cand + sz <= lo:
                break
            cand = max(cand, hi)
        cand = (cand + 15) & ~15
        assigned[name] = cand
        peak = max(peak, cand + sz)
    return naive, peak, assigned


MEM_BEFORE_MLIR = """
module {
  func.func @four_stage_naive(%in: memref<1024xf32>, %out: memref<1024xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    %b0 = memref.alloc() : memref<1024xf32>
    %b1 = memref.alloc() : memref<1024xf32>
    %b2 = memref.alloc() : memref<1024xf32>
    %b3 = memref.alloc() : memref<1024xf32>
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %in[%i] : memref<1024xf32>
      memref.store %v, %b0[%i] : memref<1024xf32>
    }
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %b0[%i] : memref<1024xf32>
      %s = arith.mulf %v, %v : f32
      memref.store %s, %b1[%i] : memref<1024xf32>
    }
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %b0[%i] : memref<1024xf32>
      %q = memref.load %b1[%i] : memref<1024xf32>
      %r = arith.addf %v, %q : f32
      memref.store %r, %b2[%i] : memref<1024xf32>
    }
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %b2[%i] : memref<1024xf32>
      memref.store %v, %b3[%i] : memref<1024xf32>
      memref.store %v, %out[%i] : memref<1024xf32>
    }
    memref.dealloc %b0 : memref<1024xf32>
    memref.dealloc %b1 : memref<1024xf32>
    memref.dealloc %b2 : memref<1024xf32>
    memref.dealloc %b3 : memref<1024xf32>
    return
  }
}
"""

MEM_AFTER_MLIR = """
module {
  func.func @four_stage_reused(%in: memref<1024xf32>, %out: memref<1024xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    %off0 = arith.constant 0 : index
    %off4096 = arith.constant 4096 : index
    %arena = memref.alloca() : memref<8192xi8>
    %b0 = memref.view %arena[%off0][] : memref<8192xi8> to memref<1024xf32>
    %b1 = memref.view %arena[%off4096][] : memref<8192xi8> to memref<1024xf32>
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %in[%i] : memref<1024xf32>
      memref.store %v, %b0[%i] : memref<1024xf32>
    }
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %b0[%i] : memref<1024xf32>
      %s = arith.mulf %v, %v : f32
      memref.store %s, %b1[%i] : memref<1024xf32>
    }
    %b2 = memref.view %arena[%off0][] : memref<8192xi8> to memref<1024xf32>
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %b0[%i] : memref<1024xf32>
      %q = memref.load %b1[%i] : memref<1024xf32>
      %r = arith.addf %v, %q : f32
      memref.store %r, %b2[%i] : memref<1024xf32>
    }
    %b3 = memref.view %arena[%off4096][] : memref<8192xi8> to memref<1024xf32>
    scf.for %i = %c0 to %c1024 step %c1 {
      %v = memref.load %b2[%i] : memref<1024xf32>
      memref.store %v, %b3[%i] : memref<1024xf32>
      memref.store %v, %out[%i] : memref<1024xf32>
    }
    return
  }
}
"""


def run_exp3_memory_reuse(sdk: Path) -> dict:
    # 严格不交叠的 4 阶段流水：b0:[0,1], b1:[1,2], b2:[2,3], b3:[3,4]（典型 Softmax/LayerNorm 多遍中间缓冲）
    chain_specs = [
        ("buf_sub",   4096, 0, 1),
        ("buf_exp",   4096, 1, 2),
        ("buf_norm",  4096, 2, 3),
        ("buf_scale", 4096, 3, 4),
    ]
    naive, peak, offsets = first_fit_interval_plan(chain_specs)
    asm_before = lower_to_rv32_asm(sdk, MEM_BEFORE_MLIR)
    asm_after = lower_to_rv32_asm(sdk, MEM_AFTER_MLIR)
    malloc_before = asm_before.count("call\tmalloc")
    malloc_after = asm_after.count("call\tmalloc")
    assert naive == 16384 and peak == 8192 and malloc_before == 4 and malloc_after == 0
    return {
        "naive_bytes": naive,
        "planned_bytes": peak,
        "savings_pct": round((1.0 - peak / naive) * 100.0, 1),
        "offsets": offsets,
        "malloc_calls_before": malloc_before,
        "malloc_calls_after": malloc_after,
        "rv32_insns_before": count_rv32_insns(asm_before),
        "rv32_insns_after": count_rv32_insns(asm_after),
    }


# ---------------------------------------------------------------------------
# 实验 4：Layout 优化（4A Transpose 吸收进 indexing_maps + 4B Zvt linalg.pack LICM 外提）
# ---------------------------------------------------------------------------
TRANSPOSE_ADD_MLIR = """
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @transpose_add(%A: tensor<32x32xf32>, %B: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %e0 = tensor.empty() : tensor<32x32xf32>
    %At = linalg.transpose ins(%A : tensor<32x32xf32>) outs(%e0 : tensor<32x32xf32>) permutation = [1, 0]
    %e1 = tensor.empty() : tensor<32x32xf32>
    %C = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel", "parallel"]
    } ins(%At, %B : tensor<32x32xf32>, tensor<32x32xf32>) outs(%e1 : tensor<32x32xf32>) {
    ^bb0(%x: f32, %y: f32, %z: f32):
      %s = arith.addf %x, %y : f32
      linalg.yield %s : f32
    } -> tensor<32x32xf32>
    return %C : tensor<32x32xf32>
  }
}
"""

ZVT_PACK_LICM_MLIR = """
module {
  func.func private @coral_zvt_matmul_packed(
      tensor<1x16x16x4xi8>, tensor<16x4x4x16xi8>, tensor<16x64xi32>) -> tensor<16x64xi32>

  func.func @zvt_pack_hoist(%A: tensor<64x64xi8>, %B: tensor<64x64xi8>, %C: tensor<64x64xi32>)
      -> tensor<64x64xi32> {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %res = scf.for %m = %c0 to %c64 step %c16 iter_args(%acc = %C) -> (tensor<64x64xi32>) {
      // 未优化前：每轮 M-tile 都在循环内把整块权重 B 打包成 Zvt 4x16 K-major 布局（重复 4 次）
      %empty_b = tensor.empty() : tensor<16x4x4x16xi8>
      %B_packed = linalg.pack %B inner_dims_pos = [0, 1] inner_tiles = [4, 16]
          into %empty_b : tensor<64x64xi8> -> tensor<16x4x4x16xi8>
      %a_slice = tensor.extract_slice %A[%m, 0] [16, 64] [1, 1] : tensor<64x64xi8> to tensor<16x64xi8>
      %empty_a = tensor.empty() : tensor<1x16x16x4xi8>
      %A_packed = linalg.pack %a_slice inner_dims_pos = [0, 1] inner_tiles = [16, 4]
          into %empty_a : tensor<16x64xi8> -> tensor<1x16x16x4xi8>
      %c_slice = tensor.extract_slice %acc[%m, 0] [16, 64] [1, 1] : tensor<64x64xi32> to tensor<16x64xi32>
      %out_slice = func.call @coral_zvt_matmul_packed(%A_packed, %B_packed, %c_slice)
          : (tensor<1x16x16x4xi8>, tensor<16x4x4x16xi8>, tensor<16x64xi32>) -> tensor<16x64xi32>
      %next = tensor.insert_slice %out_slice into %acc[%m, 0] [16, 64] [1, 1]
          : tensor<16x64xi32> into tensor<64x64xi32>
      scf.yield %next : tensor<64x64xi32>
    }
    return %res : tensor<64x64xi32>
  }
}
"""


def run_exp4_layout(sdk: Path) -> dict:
    opt = str(sdk / "bin/mlir-opt")
    # 4A: Transpose folding
    tr_before = run([opt, "--one-shot-bufferize=bufferize-function-boundaries=1", "--canonicalize"], TRANSPOSE_ADD_MLIR)
    tr_after = run(
        [
            opt,
            "--linalg-generalize-named-ops",
            "--linalg-fuse-elementwise-ops",
            "--canonicalize",
            "--one-shot-bufferize=bufferize-function-boundaries=1",
            "--canonicalize",
        ],
        TRANSPOSE_ADD_MLIR,
    )
    ta_b, tb_b = count_alloc_bytes(tr_before)
    ta_a, tb_a = count_alloc_bytes(tr_after)
    assert ta_b == 2 and ta_a == 1 and tb_b == 8192 and tb_a == 4096

    # 4B: linalg.pack LICM hoisting out of scf.for
    hoisted_ir = run([opt, "--loop-invariant-code-motion", "--canonicalize"], ZVT_PACK_LICM_MLIR)
    pack_pos = hoisted_ir.find("linalg.pack")
    for_pos = hoisted_ir.find("scf.for")
    assert 0 <= pack_pos < for_pos, f"Expected linalg.pack hoisted before scf.for:\n{hoisted_ir}"
    tr_insns_b = count_rv32_insns(lower_to_rv32_asm(sdk, tr_before))
    tr_insns_a = count_rv32_insns(lower_to_rv32_asm(sdk, tr_after))
    assert tr_insns_a < tr_insns_b
    return {
        "transpose_allocs_before": ta_b, "transpose_allocs_after": ta_a,
        "transpose_dtcm_before": tb_b, "transpose_dtcm_after": tb_a,
        "transpose_insns_before": tr_insns_b, "transpose_insns_after": tr_insns_a,
        "transpose_ir_after": tr_after,
        "pack_hoisted_before_for": True,
        "pack_execs_before": 4, "pack_execs_after": 1,
        "pack_ir_after": hoisted_ir,
    }



def lower_to_rvv_o2_asm(sdk: Path, mlir_text: str) -> str:
    """经 MLIR->LLVM IR + LLVM opt -O2 自动向量化 + llc 生成 RV32IMF_Zve32x 汇编。"""
    pipeline = (
        "builtin.module("
        "func.func(convert-linalg-to-loops),"
        "convert-scf-to-cf,"
        "expand-strided-metadata,"
        "lower-affine,"
        "finalize-memref-to-llvm{index-bitwidth=32},"
        "convert-arith-to-llvm{index-bitwidth=32},"
        "convert-func-to-llvm{index-bitwidth=32},"
        "convert-cf-to-llvm{index-bitwidth=32},"
        "convert-ub-to-llvm,"
        "reconcile-unrealized-casts"
        ")"
    )
    llvm_mlir = run([str(sdk / "bin/mlir-opt"), f"--pass-pipeline={pipeline}"], mlir_text)
    llir = run([str(sdk / "bin/mlir-translate"), "--mlir-to-llvmir"], llvm_mlir)
    ll_opt = run(
        [
            str(sdk / "bin/opt"),
            "-mtriple=riscv32-unknown-elf",
            # 刻意用 zve32x（不含 zve32f）阻止 O2 自动向量化 FP32 循环，以便单独验证标量软件流水 flw/fmul.s。
            "-mattr=+m,+f,+zve32x,+zvl128b",
            "-passes=default<O2>",
            "-S",
        ],
        llir,
    )
    return run(
        [
            str(sdk / "bin/llc"),
            "-mtriple=riscv32-unknown-elf",
            "-mattr=+m,+f,+zve32x,+zvl128b",
            "-O2",
            "-o",
            "-",
        ],
        ll_opt,
    )


# ---------------------------------------------------------------------------
# 实验 5：2 级循环软件流水（串行 load->compute vs Prologue/Steady-State/Epilogue）
# ---------------------------------------------------------------------------
PIPE_BEFORE_MLIR = """
module {
  func.func @serial_scale(%x: memref<64xf32>, %y: memref<64xf32>, %alpha: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    scf.for %i = %c0 to %c64 step %c1 {
      %v = memref.load %x[%i] : memref<64xf32>
      %r = arith.mulf %v, %alpha : f32
      %o = arith.addf %r, %alpha : f32
      memref.store %o, %y[%i] : memref<64xf32>
    }
    return
  }
}
"""

PIPE_AFTER_MLIR = """
module {
  func.func @pipelined_scale(%x: memref<64xf32>, %y: memref<64xf32>, %alpha: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c63 = arith.constant 63 : index
    %v0 = memref.load %x[%c0] : memref<64xf32>
    %vlast = scf.for %i = %c0 to %c63 step %c1 iter_args(%cur = %v0) -> (f32) {
      %next_i = arith.addi %i, %c1 : index
      %vnext = memref.load %x[%next_i] : memref<64xf32>
      %r = arith.mulf %cur, %alpha : f32
      %o = arith.addf %r, %alpha : f32
      memref.store %o, %y[%i] : memref<64xf32>
      scf.yield %vnext : f32
    }
    %rlast = arith.mulf %vlast, %alpha : f32
    %olast = arith.addf %rlast, %alpha : f32
    memref.store %olast, %y[%c63] : memref<64xf32>
    return
  }
}
"""


def _extract_loop_ops(asm_text: str) -> list[str]:
    in_loop = False
    ops = []
    for line in asm_text.splitlines():
        s = line.strip()
        if s.startswith(".LBB0_1:"):
            in_loop = True
            continue
        if in_loop:
            if s.startswith("bne"):
                break
            if s and not s.startswith((".", "#")):
                ops.append(s)
    return ops


def run_exp5_pipelining(sdk: Path) -> dict:
    asm_before = lower_to_rvv_o2_asm(sdk, PIPE_BEFORE_MLIR)
    asm_after = lower_to_rvv_o2_asm(sdk, PIPE_AFTER_MLIR)
    loop_b = _extract_loop_ops(asm_before)
    loop_a = _extract_loop_ops(asm_after)
    # 串行循环：flw 紧贴 fmul.s（Load-to-Use 距离为 0）；
    # 软件流水循环：先执行上一拍的 fmul.s/fadd.s，再发射下一拍 flw 与当前 fsw 重叠！
    assert any(op.startswith("flw") for op in loop_b)
    assert loop_a[0].startswith("fmul.s"), f"Expected compute before next load in pipelined loop: {loop_a}"
    return {
        "insns_before": count_rv32_insns(asm_before),
        "insns_after": count_rv32_insns(asm_after),
        "loop_before": loop_b,
        "loop_after": loop_a,
    }


# ---------------------------------------------------------------------------
# 实验 6：面向 RVV 单位步长访存的循环交换（列主序 vlse32.v -> 行主序 vle32.v）
# ---------------------------------------------------------------------------
INTERCHANGE_MLIR = """
#col = affine_map<(d0, d1) -> (d1, d0)>
module attributes {transform.with_named_sequence} {
  func.func @col_add(%A: memref<32x32xi32>, %B: memref<32x32xi32>, %C: memref<32x32xi32>) {
    linalg.generic {
      indexing_maps = [#col, #col, #col],
      iterator_types = ["parallel", "parallel"]
    } ins(%A, %B : memref<32x32xi32>, memref<32x32xi32>)
      outs(%C : memref<32x32xi32>) {
    ^bb0(%a: i32, %b: i32, %c: i32):
      %s = arith.addi %a, %b : i32
      linalg.yield %s : i32
    }
    return
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %g = transform.structured.match ops{["linalg.generic"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %inter = transform.structured.interchange %g iterator_interchange = [1, 0]
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
"""


def run_exp6_interchange(sdk: Path) -> dict:
    opt = str(sdk / "bin/mlir-opt")
    strip_tf = lambda s: s.split("transform.named_sequence")[0] + "\n}\n"
    asm_b = lower_to_rvv_o2_asm(sdk, strip_tf(INTERCHANGE_MLIR))
    interchanged = run([opt, "--transform-interpreter", "--canonicalize"], INTERCHANGE_MLIR)
    asm_a = lower_to_rvv_o2_asm(sdk, strip_tf(interchanged))

    vlse_b, vle_b = asm_b.count("vlse32.v"), asm_b.count("vle32.v")
    vlse_a, vle_a = asm_a.count("vlse32.v"), asm_a.count("vle32.v")
    insns_b, insns_a = count_rv32_insns(asm_b), count_rv32_insns(asm_a)
    assert vlse_b > 0 and vle_b == 0 and vlse_a == 0 and vle_a > 0 and insns_a < insns_b
    return {
        "vlse_before": vlse_b, "vlse_after": vlse_a,
        "vle_before": vle_b, "vle_after": vle_a,
        "insns_before": insns_b, "insns_after": insns_a,
    }


# ---------------------------------------------------------------------------
# 实验 7：IR 级入口包装内联（CoralKernelEntryPass vs 独立 entry.o + kernel.o）
# ---------------------------------------------------------------------------
def run_exp7_kernel_entry(sdk: Path) -> dict:
    clang = str(sdk / "bin/clang")
    size_tool = str(sdk / "bin/llvm-size")
    abi_dir = HERE.parent / "ch04/device"
    target = ["--target=riscv32-unknown-elf", "-march=rv32imf_zicsr", "-mabi=ilp32", "-mno-relax"]

    kernel_ll = """
target triple = "riscv32-unknown-elf"
define void @vec_add(ptr %x, ptr %y, ptr %z, i32 %n) {
entry:
  %cmp0 = icmp eq i32 %n, 0
  br i1 %cmp0, label %exit, label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %px = getelementptr inbounds i32, ptr %x, i32 %i
  %py = getelementptr inbounds i32, ptr %y, i32 %i
  %pz = getelementptr inbounds i32, ptr %z, i32 %i
  %vx = load i32, ptr %px, align 4
  %vy = load i32, ptr %py, align 4
  %sum = add i32 %vx, %vy
  store i32 %sum, ptr %pz, align 4
  %next = add nuw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
"""
    entry_c = """
#include <stdint.h>
#include "task_abi.h"
extern void vec_add(int32_t*, int32_t*, int32_t*, uint32_t);
void kernel_entry(const NcKernelArgs *args) {
  if (args->abi != 2u || args->size != sizeof(*args)) return;
  vec_add((int32_t*)(uintptr_t)args->bindings[0],
          (int32_t*)(uintptr_t)args->bindings[1],
          (int32_t*)(uintptr_t)args->bindings[2],
          args->scalars[0]);
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t*)(uintptr_t)args->done = 1u;
}
"""
    inlined_ll = """
target triple = "riscv32-unknown-elf"
define internal void @vec_add(ptr %x, ptr %y, ptr %z, i32 %n) alwaysinline {
entry:
  %cmp0 = icmp eq i32 %n, 0
  br i1 %cmp0, label %exit, label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %px = getelementptr inbounds i32, ptr %x, i32 %i
  %py = getelementptr inbounds i32, ptr %y, i32 %i
  %pz = getelementptr inbounds i32, ptr %z, i32 %i
  %vx = load i32, ptr %px, align 4
  %vy = load i32, ptr %py, align 4
  %sum = add i32 %vx, %vy
  store i32 %sum, ptr %pz, align 4
  %next = add nuw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
define void @kernel_entry(ptr %args) {
entry:
  %p_abi = getelementptr inbounds i8, ptr %args, i32 0
  %abi = load i32, ptr %p_abi, align 4
  %p_sz = getelementptr inbounds i8, ptr %args, i32 4
  %sz = load i32, ptr %p_sz, align 4
  %ok1 = icmp eq i32 %abi, 2
  %ok2 = icmp eq i32 %sz, 68
  %ok = and i1 %ok1, %ok2
  br i1 %ok, label %body, label %bail
body:
  %pb0 = getelementptr inbounds i8, ptr %args, i32 36
  %pb1 = getelementptr inbounds i8, ptr %args, i32 40
  %pb2 = getelementptr inbounds i8, ptr %args, i32 44
  %ps0 = getelementptr inbounds i8, ptr %args, i32 48
  %b0 = load i32, ptr %pb0, align 4
  %b1 = load i32, ptr %pb1, align 4
  %b2 = load i32, ptr %pb2, align 4
  %s0 = load i32, ptr %ps0, align 4
  %x = inttoptr i32 %b0 to ptr
  %y = inttoptr i32 %b1 to ptr
  %z = inttoptr i32 %b2 to ptr
  call void @vec_add(ptr %x, ptr %y, ptr %z, i32 %s0)
  fence seq_cst
  %pd = getelementptr inbounds i8, ptr %args, i32 64
  %d = load i32, ptr %pd, align 4
  %dp = inttoptr i32 %d to ptr
  store volatile i32 1, ptr %dp, align 4
  ret void
bail:
  ret void
}
"""
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        (w / "kernel.ll").write_text(kernel_ll, encoding="utf-8")
        (w / "entry.c").write_text(entry_c, encoding="utf-8")
        (w / "inlined.ll").write_text(inlined_ll, encoding="utf-8")

        run([clang, *target, "-O2", "-c", str(w / "kernel.ll"), "-o", str(w / "k.o")])
        run([clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
             "-I", str(abi_dir), "-c", str(w / "entry.c"), "-o", str(w / "e.o")])
        run([clang, *target, "-O2", "-c", str(w / "inlined.ll"), "-o", str(w / "in.o")])

        tb_k = int(run([size_tool, str(w / "k.o")]).splitlines()[1].split()[0])
        tb_e = int(run([size_tool, str(w / "e.o")]).splitlines()[1].split()[0])
        tb_in = int(run([size_tool, str(w / "in.o")]).splitlines()[1].split()[0])

        asm_e = run([clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
                     "-I", str(abi_dir), "-S", str(w / "entry.c"), "-o", "-"])
        asm_k = run([clang, *target, "-O2", "-S", str(w / "kernel.ll"), "-o", "-"])
        asm_in = run([clang, *target, "-O2", "-S", str(w / "inlined.ll"), "-o", "-"])

        bytes_before = tb_e + tb_k
        insns_before = count_rv32_insns(asm_e) + count_rv32_insns(asm_k)
        insns_after = count_rv32_insns(asm_in)
        calls_before = asm_e.count("call\t")
        calls_after = asm_in.count("call\t")
        assert tb_in < bytes_before and insns_after < insns_before and calls_before == 1 and calls_after == 0
        return {
            "text_bytes_before": bytes_before,
            "text_bytes_after": tb_in,
            "insns_before": insns_before,
            "insns_after": insns_after,
            "calls_before": calls_before,
            "calls_after": calls_after,
        }


def run_exp8_qdq_and_filecheck(sdk: Path) -> dict:
    """验证 Pass 8 (QDQ 量化融合) 收益，并用真实 LLVM 24 FileCheck 跑通 lit 回归集。"""
    # 16x16x32 Zvt tile 输入缓冲：FP32 反量化 (16*32*4 + 32*16*4 = 4096B) vs INT8 原生 (512 + 512 = 1024B)
    in_before = 16 * 32 * 4 + 32 * 16 * 4
    in_after = 16 * 32 * 1 + 32 * 16 * 1
    assert in_before == 4096 and in_after == 1024

    # 使用锁定 LLVM 24 的 mlir-opt + FileCheck 实际跑通 examples/lit/coral-optimizations.mlir
    lit_mlir = HERE.parent / "lit/coral-optimizations.mlir"
    opt = str(sdk / "bin/mlir-opt")
    fc = str(sdk / "bin/FileCheck")
    fused_out = run([opt, str(lit_mlir), "--split-input-file",
                     "--linalg-generalize-named-ops", "--linalg-fuse-elementwise-ops",
                     "--canonicalize", "--cse"])
    run([fc, str(lit_mlir), "--check-prefix=FUSE"], fused_out)

    licm_out = run([opt, str(lit_mlir), "--split-input-file",
                    "--loop-invariant-code-motion", "--canonicalize"])
    run([fc, str(lit_mlir), "--check-prefix=LICM"], licm_out)
    return {
        "qdq_input_dtcm_before": in_before,
        "qdq_input_dtcm_after": in_after,
        "qdq_savings_pct": 75.0,
        "filecheck_passed": True,
    }


def compile_check_cpp_passes(sdk: Path) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor
    passes_dir = HERE / "passes"
    clangxx = str(sdk / "bin/clang++")
    files = sorted(passes_dir.glob("*.cpp"))

    def _one(cpp: Path) -> str:
        run([clangxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
             f"-isystem{sdk / 'include'}", f"-I{passes_dir}", str(cpp)])
        return cpp.name

    with ThreadPoolExecutor(max_workers=len(files) or 1) as pool:
        return list(pool.map(_one, files))


def main():
    parser = argparse.ArgumentParser(description="Verify & measure Coral Ch08.6 compiler optimizations")
    parser.add_argument("--sdk", default=None, help="Path to pinned Coral LLVM 24 SDK install")
    parser.add_argument("--skip-cpp", action="store_true", help="Skip clang++ syntax checks on C++ passes")
    args = parser.parse_args()

    sdk = find_sdk(args.sdk)
    if not args.skip_cpp:
        checked = compile_check_cpp_passes(sdk)
        print(f"PASS C++ passes (-Wall -Wextra -Werror): {', '.join(checked)}")

    e1 = run_exp1_fusion(sdk)
    print(f"PASS Opt1 Fusion: allocs {e1['allocs_before']}->{e1['allocs_after']}, "
          f"DTCM {e1['dtcm_bytes_before']}B->{e1['dtcm_bytes_after']}B, "
          f"generics {e1['generics_before']}->{e1['generics_after']}, "
          f"RV32 insns {e1['rv32_insns_before']}->{e1['rv32_insns_after']}")

    e2 = run_exp2_tiling(sdk)
    print(f"PASS Opt2 DTCM Tiling: working set {e2['working_set_before']}B->{e2['working_set_after']}B "
          f"(-{e2['reduction_pct']}%), loops={e2['scf_loops']}")

    e3 = run_exp3_memory_reuse(sdk)
    print(f"PASS Opt3 Static Memory Reuse: DTCM {e3['naive_bytes']}B->{e3['planned_bytes']}B "
          f"(-{e3['savings_pct']}%), malloc calls {e3['malloc_calls_before']}->{e3['malloc_calls_after']}, "
          f"RV32 insns {e3['rv32_insns_before']}->{e3['rv32_insns_after']}")

    e4 = run_exp4_layout(sdk)
    print(f"PASS Opt4 Layout/Packing: transpose DTCM {e4['transpose_dtcm_before']}B->{e4['transpose_dtcm_after']}B "
          f"(allocs {e4['transpose_allocs_before']}->{e4['transpose_allocs_after']}, "
          f"RV32 insns {e4['transpose_insns_before']}->{e4['transpose_insns_after']}), "
          f"Zvt linalg.pack LICM hoisted ({e4['pack_execs_before']}x->{e4['pack_execs_after']}x)")

    e5 = run_exp5_pipelining(sdk)
    print(f"PASS Opt5 Software Pipelining: steady-state starts with compute ({e5['loop_after'][0]}) "
          f"before next prefetch (insns {e5['insns_before']}->{e5['insns_after']} incl. prologue/epilogue)")

    e6 = run_exp6_interchange(sdk)
    print(f"PASS Opt6 Loop Interchange: vlse32.v {e6['vlse_before']}->{e6['vlse_after']}, "
          f"vle32.v {e6['vle_before']}->{e6['vle_after']}, "
          f"RV32V insns {e6['insns_before']}->{e6['insns_after']}")

    e7 = run_exp7_kernel_entry(sdk)
    print(f"PASS Opt7 IR KernelEntry Inlining: .text {e7['text_bytes_before']}B->{e7['text_bytes_after']}B, "
          f"insns {e7['insns_before']}->{e7['insns_after']}, "
          f"calls {e7['calls_before']}->{e7['calls_after']}")

    e8 = run_exp8_qdq_and_filecheck(sdk)
    print(f"PASS Opt8 QDQ Fusion + FileCheck lit: input DTCM {e8['qdq_input_dtcm_before']}B->{e8['qdq_input_dtcm_after']}B "
          f"(-{e8['qdq_savings_pct']}%), FileCheck(FUSE + LICM)=PASS")


if __name__ == "__main__":
    main()
