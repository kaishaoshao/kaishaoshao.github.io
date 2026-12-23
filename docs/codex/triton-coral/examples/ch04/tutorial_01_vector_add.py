#!/usr/bin/env python3
"""Official Triton 01-vector-add.py running verbatim on CoralNPU Verilator RTL.

Zero env vars, zero ASTSource, zero pack_frame, zero activate_coral().
Only difference from python/tutorials/01-vector-add.py:
  - size = 1600 (3 * 1600 * 4 = 19,200 B <= 20,480 B physical DTCM I/O window on
    default core_mini_axi_sim: 8 KiB ITCM + 32 KiB DTCM, no DRAM).
  - Omits the 2**12..2**27 matplotlib benchmark sweep.
"""
import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output


def main():
    torch.manual_seed(0)
    size = 1600
    x = torch.rand(size, device=DEVICE)
    y = torch.rand(size, device=DEVICE)
    output_torch = x + y
    output_triton = add(x, y)
    max_diff = torch.max(torch.abs(output_torch - output_triton)).item()
    print(f"DEVICE = {DEVICE}, size = {size} (3*{size}*4={3*size*4}B <= 20480B DTCM IO)")
    print(f"output_torch[:8]  = {output_torch[:8].tolist()}")
    print(f"output_triton[:8] = {output_triton[:8].tolist()}")
    print(f"The maximum difference between torch and triton is {max_diff}")
    assert max_diff == 0.0, max_diff
    print("PASS: official 01-vector-add add_kernel (torch.Tensor) bit-exact on coral-rvv-sim RTL!")


if __name__ == "__main__":
    main()
