#!/usr/bin/env python3
"""Static CoralNPU Cost Model & Roofline Autotune Pruner (inspired by triton-ascend/costmodel).

Avoids slow brute-force @triton.autotune sweeps on Verilator RTL (coral-rvv-sim) by
statically predicting DTCM footprint, DMA vs compute cycles, Roofline bottleneck
(Memory-bound vs Compute-bound), and pruning candidate tile configs down to Top-K!
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CoralHardwareConfig:
    """CoralNPU fixed microarchitecture parameters (matches Ch01-Ch12 specs)."""
    itcm_bytes: int = 8 * 1024
    dtcm_bytes: int = 32 * 1024
    stack_and_abi_reserve: int = 8 * 1024     # 4 KiB stack + 256B ABI + .data/.bss safety margin
    vlen_bits: int = 128
    rvv_f32_flops_per_cycle: float = 8.0      # 4 lanes * 2 (FMA) @ VLEN=128
    zvt_i8_ops_per_cycle: float = 512.0       # 16x16x32 MAC = 8192 ops / 16 cycles
    dma_bytes_per_cycle: float = 16.0         # 128-bit AXI DMA bus
    num_cores: int = 4

    @property
    def usable_dtcm_bytes(self) -> int:
        return self.dtcm_bytes - self.stack_and_abi_reserve


@dataclass(frozen=True)
class RooflineReport:
    tile: tuple[int, ...]
    double_buffered: bool
    fits_dtcm: bool
    dtcm_bytes: int
    total_ops: int
    total_bytes: int
    arithmetic_intensity: float
    compute_cycles: float
    dma_cycles: float
    estimated_total_cycles: float
    bottleneck: str  # "OOM_DTCM" | "memory-bound" | "compute-bound"


def estimate_matmul_i8_roofline(
    m: int, n: int, k: int,
    tile_m: int, tile_n: int, tile_k: int,
    *,
    double_buffered: bool = False,
    hw: CoralHardwareConfig = CoralHardwareConfig(),
) -> RooflineReport:
    """Roofline estimate for Zvt INT8xINT8->INT32 tiled matmul on CoralNPU."""
    slots = 2 if double_buffered else 1
    # Working set in DTCM: A(tile_m x tile_k x 1B) + B(tile_k x tile_n x 1B) * slots + C(tile_m x tile_n x 4B)
    dtcm = slots * (tile_m * tile_k + tile_k * tile_n) + tile_m * tile_n * 4
    total_ops = 2 * m * n * k
    num_m = math.ceil(m / tile_m)
    num_n = math.ceil(n / tile_n)
    num_k = math.ceil(k / tile_k)
    # Each output tile loads A and B across K, then stores C once.
    total_bytes = num_m * num_n * (num_k * (tile_m * tile_k + tile_k * tile_n) + tile_m * tile_n * 4)
    ai = total_ops / max(1, total_bytes)

    if dtcm > hw.usable_dtcm_bytes or tile_m % 16 or tile_n % 16 or tile_k % 32:
        return RooflineReport(
            tile=(tile_m, tile_n, tile_k), double_buffered=double_buffered,
            fits_dtcm=False, dtcm_bytes=dtcm, total_ops=total_ops, total_bytes=total_bytes,
            arithmetic_intensity=ai, compute_cycles=math.inf, dma_cycles=math.inf,
            estimated_total_cycles=math.inf, bottleneck="OOM_DTCM",
        )

    compute_cyc = total_ops / (hw.zvt_i8_ops_per_cycle * min(hw.num_cores, num_m * num_n))
    dma_cyc = total_bytes / hw.dma_bytes_per_cycle
    # Single-buffer serializes DMA + compute; double-buffer overlaps cross-core DMA with compute!
    est = max(compute_cyc, dma_cyc) if double_buffered else (compute_cyc + dma_cyc)
    bottleneck = "memory-bound" if dma_cyc > compute_cyc else "compute-bound"
    return RooflineReport(
        tile=(tile_m, tile_n, tile_k), double_buffered=double_buffered,
        fits_dtcm=True, dtcm_bytes=dtcm, total_ops=total_ops, total_bytes=total_bytes,
        arithmetic_intensity=ai, compute_cycles=compute_cyc, dma_cycles=dma_cyc,
        estimated_total_cycles=est, bottleneck=bottleneck,
    )


def estimate_softmax_f32_roofline(
    rows: int, cols: int, block_n: int,
    *,
    hw: CoralHardwareConfig = CoralHardwareConfig(),
) -> RooflineReport:
    """Roofline estimate for 1D-per-row FP32 Fused Softmax (2 live FP32 tiles: x + exp)."""
    dtcm = 2 * block_n * 4
    total_ops = rows * cols * 8          # max, sub, exp (~4), sum, div
    total_bytes = rows * cols * 4 * 2    # 1 read + 1 write (fused, zero intermediate DRAM!)
    ai = total_ops / max(1, total_bytes)
    if dtcm > hw.usable_dtcm_bytes or block_n <= 0 or (block_n & (block_n - 1)):
        return RooflineReport(
            tile=(block_n,), double_buffered=False, fits_dtcm=False, dtcm_bytes=dtcm,
            total_ops=total_ops, total_bytes=total_bytes, arithmetic_intensity=ai,
            compute_cycles=math.inf, dma_cycles=math.inf,
            estimated_total_cycles=math.inf, bottleneck="OOM_DTCM",
        )
    compute_cyc = total_ops / hw.rvv_f32_flops_per_cycle
    dma_cyc = total_bytes / hw.dma_bytes_per_cycle
    est = compute_cyc + dma_cyc
    bottleneck = "memory-bound" if dma_cyc > compute_cyc else "compute-bound"
    return RooflineReport(
        tile=(block_n,), double_buffered=False, fits_dtcm=True, dtcm_bytes=dtcm,
        total_ops=total_ops, total_bytes=total_bytes, arithmetic_intensity=ai,
        compute_cycles=compute_cyc, dma_cycles=dma_cyc,
        estimated_total_cycles=est, bottleneck=bottleneck,
    )


def prune_matmul_autotune(
    m: int, n: int, k: int,
    candidates: list[tuple[int, int, int, bool]],
    *,
    top_k: int = 2,
    hw: CoralHardwareConfig = CoralHardwareConfig(),
) -> list[RooflineReport]:
    """Prune OOM / suboptimal candidates via static Roofline, returning only Top-K for RTL."""
    reports = [
        estimate_matmul_i8_roofline(m, n, k, tm, tn, tk, double_buffered=db, hw=hw)
        for tm, tn, tk, db in candidates
    ]
    feasible = [r for r in reports if r.fits_dtcm]
    feasible.sort(key=lambda r: r.estimated_total_cycles)
    return feasible[:top_k]


def _self_test() -> None:
    hw = CoralHardwareConfig()

    # 1. Matmul 256x256x256 INT8: prune 10 candidates (incl. OOM double-buf 64x64x64 & 128x128x64) -> Top-2!
    candidates = [
        (16, 16, 32, False), (16, 16, 32, True),
        (32, 32, 32, False), (32, 32, 32, True),
        (32, 32, 64, False), (32, 32, 64, True),
        (64, 64, 32, False), (64, 64, 32, True),    # Fits 24 KiB DTCM (24576B) with Ping-Pong!
        (64, 64, 64, True),  (128, 128, 64, False), # OOM (> 24 KiB usable DTCM)
    ]
    top2 = prune_matmul_autotune(256, 256, 256, candidates, top_k=2, hw=hw)
    assert len(top2) == 2
    best = top2[0]
    assert best.fits_dtcm and best.double_buffered and best.dtcm_bytes <= hw.usable_dtcm_bytes
    assert best.tile == (64, 64, 32), best
    oom = estimate_matmul_i8_roofline(256, 256, 256, 64, 64, 64, double_buffered=True, hw=hw)
    assert not oom.fits_dtcm and oom.bottleneck == "OOM_DTCM"

    # 2. Softmax FP32: 4096-element block OOMs DTCM; 256-element block fits cleanly
    sm_oom = estimate_softmax_f32_roofline(32, 4096, block_n=4096, hw=hw)
    sm_ok = estimate_softmax_f32_roofline(32, 256, block_n=256, hw=hw)
    assert not sm_oom.fits_dtcm and sm_ok.fits_dtcm and sm_ok.dtcm_bytes == 2048

    print(
        f"PASS coral_costmodel: pruned 10->2 Zvt INT8 configs "
        f"(best={best.tile}, db={best.double_buffered}, DTCM={best.dtcm_bytes}B/{hw.usable_dtcm_bytes}B, "
        f"est={best.estimated_total_cycles:.0f} cyc, {best.bottleneck}); "
        f"Softmax OOM(4096) rejected, block=256 OK ({sm_ok.dtcm_bytes}B)"
    )


if __name__ == "__main__":
    _self_test()
