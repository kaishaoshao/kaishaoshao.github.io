#!/usr/bin/env python3
"""NORMAL Triton user experience on CoralNPU Verilator RTL:
  - NO ASTSource
  - NO pack_frame / io_base
  - NO manual activate_coral()
  - NO manual allocate_f32()
Just write @triton.jit and call add_kernel[grid](x, y, out, n, BLOCK_SIZE=64)!

Works natively with torch.Tensor (when torch is installed), numpy.ndarray,
or any tensor-like object implementing data_ptr() / numel() / element_size() / dtype.
"""
from __future__ import annotations

import ctypes
import os
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import struct
import triton
import triton.language as tl


class HostTensor:
    """Minimal torch.Tensor-compatible CPU buffer (replace with torch.tensor when torch is installed)."""

    def __init__(self, values, dtype: str = "float32"):
        self.dtype = dtype
        self._fmt = "f" if dtype == "float32" else "i"
        self._es = 4
        raw = struct.pack(f"<{len(values)}{self._fmt}", *values)
        self._buf = ctypes.create_string_buffer(raw, len(raw))
        self._n = len(values)

    def data_ptr(self) -> int:
        return ctypes.addressof(self._buf)

    def numel(self) -> int:
        return self._n

    def element_size(self) -> int:
        return self._es

    def tolist(self):
        return list(struct.unpack(f"<{self._n}{self._fmt}", self._buf.raw))


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main():
    # 1. Single block with tail — NO activate_coral(), NO allocate_f32(), NO ASTSource!
    n1 = 37
    x1 = HostTensor([float(i) * 0.5 for i in range(n1)])
    y1 = HostTensor([float(n1 - i) * 0.25 for i in range(n1)])
    o1 = HostTensor([0.0] * n1)
    add_kernel[(triton.cdiv(n1, 64),)](x1, y1, o1, n1, BLOCK_SIZE=64)
    exp1 = [a + b for a, b in zip(x1.tolist(), y1.tolist())]
    err1 = max(abs(a - b) for a, b in zip(o1.tolist(), exp1))
    assert err1 < 1e-6, err1
    print(f"PASS 1/4: normal add_kernel[(1,)](x, y, out, 37, BLOCK_SIZE=64) max_err={err1:.1e}")

    # 2. Multi-block grid=(4,) with tail
    n2 = 200
    x2 = HostTensor([((i % 13) - 6) * 0.5 for i in range(n2)])
    y2 = HostTensor([((i % 7) - 3) * 0.25 for i in range(n2)])
    o2 = HostTensor([0.0] * n2)
    grid2 = (triton.cdiv(n2, 64),)
    add_kernel[grid2](x2, y2, o2, n2, BLOCK_SIZE=64)
    exp2 = [a + b for a, b in zip(x2.tolist(), y2.tolist())]
    err2 = max(abs(a - b) for a, b in zip(o2.tolist(), exp2))
    assert err2 < 1e-6, err2
    print(f"PASS 2/4: multi-block add_kernel[{grid2}](x, y, out, 200, BLOCK_SIZE=64) max_err={err2:.1e}")

    # 3. In-place aliasing (x += y) — same host pointer deduplicated in DTCM
    n3 = 100
    x3_init = [float(i) for i in range(n3)]
    x3 = HostTensor(x3_init)
    y3 = HostTensor([2.5] * n3)
    add_kernel[(triton.cdiv(n3, 64),)](x3, y3, x3, n3, BLOCK_SIZE=64)
    exp3 = [a + 2.5 for a in x3_init]
    err3 = max(abs(a - b) for a, b in zip(x3.tolist(), exp3))
    assert err3 < 1e-6, err3
    print(f"PASS 3/4: in-place alias add_kernel[(2,)](x, y, x, 100, BLOCK_SIZE=64) max_err={err3:.1e}")

    # 4. Repeated launches reuse DTCM cleanly (zero bump-allocator leak)
    for step in range(3):
        add_kernel[(triton.cdiv(n3, 64),)](x3, y3, x3, n3, BLOCK_SIZE=64)
    exp4 = [a + 10.0 for a in x3_init]
    err4 = max(abs(a - b) for a, b in zip(x3.tolist(), exp4))
    assert err4 < 1e-6, err4
    print(f"PASS 4/4: 3x repeated launches reclaimed DTCM cleanly (max_err={err4:.1e})")
    print("=== ALL 4/4 NORMAL TRITON UX TESTS PASSED LIVE ON coral-rvv-sim RTL ===")


if __name__ == "__main__":
    main()
