#!/usr/bin/env python3
"""Host-only unit test for Ch03 (3.1 1D vector_add block loop & 3.2 mask/grid bounds)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1]
sys.path.insert(0, str(DOCS / "examples"))
sys.path.insert(0, str(DOCS / "examples" / "ch04"))

import abi  # noqa: E402


def _masked_vector_add(x: list[int], y: list[int], n: int, block: int, grid_x: int) -> list[int]:
    out = [-999] * len(x)
    for pid in range(grid_x):
        for lane in range(block):
            idx = pid * block + lane
            if idx < n:
                out[idx] = x[idx] + y[idx]
    return out


def _masked_other_copy(x: list[int], n: int, block: int, other: int = 7) -> list[int]:
    return [x[i] if i < n else other for i in range(block)]


def _validate_launch(addrs: list[tuple[int, int]], byte_count: int) -> None:
    lo_hi = []
    for addr, cap in addrs:
        if type(addr) is not int or type(cap) is not int or cap < byte_count:
            raise ValueError("NC_LAUNCH_BOUNDS")
        lo_hi.append((addr, addr + byte_count))
    # Reject partial overlap (exact alias allowed)
    for i in range(len(lo_hi)):
        for j in range(i + 1, len(lo_hi)):
            a0, a1 = lo_hi[i]
            b0, b1 = lo_hi[j]
            if (a0, a1) != (b0, b1) and max(a0, b0) < min(a1, b1):
                raise ValueError("NC_LAUNCH_ALIAS")


def main() -> None:
    # 1. 1D tail + N=0 guard (no sentinel clobber)
    x = [i * 3 - 5 for i in range(40)]
    y = [i + 2 for i in range(40)]
    n = 37
    got = _masked_vector_add(x, y, n, block=16, grid_x=3)
    assert got[:n] == [a + b for a, b in zip(x[:n], y[:n])]
    assert got[n:] == [-999] * 3
    zero_out = _masked_vector_add(x, y, 0, block=16, grid_x=1)
    assert zero_out == [-999] * 40

    # 2. masked load other=7
    mo = _masked_other_copy([10, 20, 30], n=3, block=8, other=7)
    assert mo == [10, 20, 30, 7, 7, 7, 7, 7]

    # 3. 3D grid / program_id ABI v2 words 2..7
    pid = (4, 2, 1)
    grid = (5, 3, 5)
    frame = abi.pack_frame(2, [0x12000], [n], program_id=pid, grid=grid, core_id=0, done=0x10080)
    unpacked = abi.unpack_frame(frame)
    assert tuple(unpacked["program_id"]) == pid
    assert tuple(unpacked["grid"]) == grid

    # 4. Launch preflight bounds & partial-alias rejection (exact in-place allowed)
    _validate_launch([(0x12000, 256), (0x12000, 256)], 128)  # exact in-place OK
    for bad in (
        ([(0x12000, 64)], 128),                       # capacity too small
        ([(0x12000, 256), (0x12040, 256)], 128),      # partial overlap
    ):
        try:
            _validate_launch(*bad)
            raise AssertionError(f"expected rejection for {bad}")
        except ValueError:
            pass

    print("PASS ch03 block/mask test: tail + N=0 guard + other=7 + 3D pid/grid + bounds/alias preflight verified")


if __name__ == "__main__":
    main()
