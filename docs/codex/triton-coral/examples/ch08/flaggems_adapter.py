"""Coral NPU adapter helpers for FlagTree / FlagGems operator libraries.

核心职责（纯编译器与运行时侧适配，不改动底层硬件设计）：
1. 根据固定 Coral 目标的 DTCM 容量（32 KiB）自动裁剪 GPU 风格的 BLOCK_SIZE，
   并强制 num_warps=1（Coral warp_size=1）。
2. 自动在 ABI v2 (<=3 ptr, <=4 scalar)、v3 (<=8 ptr, <=12 scalar) 与 v4 (变长参数表)
   之间选择最小合法协议，消除 LayerNorm backward 等 9+ 指针算子的参数上限。
3. 提供 FlagTree 风格的 Coral 调优候选配置表，替换 GPU 默认大 tile 配置。
"""
from __future__ import annotations

from dataclasses import dataclass

_PTR_KINDS = {"*i1", "*i8", "*i16", "*i32", "*i64", "*f16", "*bf16", "*f32", "*fp32"}
_SCALAR_KINDS = {"i1", "i8", "i16", "i32", "f32", "fp32"}


@dataclass(frozen=True)
class CoralTargetConfig:
    """描述目标设备的固定内存与向量参数，供编译器自动裁剪 BLOCK_SIZE。"""
    itcm_bytes: int = 8 * 1024
    dtcm_bytes: int = 32 * 1024
    stack_reserve_bytes: int = 4 * 1024
    abi_reserve_bytes: int = 256
    vlen_bits: int = 128

    @property
    def usable_dtcm_bytes(self) -> int:
        return max(0, self.dtcm_bytes - self.stack_reserve_bytes - self.abi_reserve_bytes)


DEFAULT_CORAL_CONFIG = CoralTargetConfig()


def select_abi_version(kinds: list[str]) -> int:
    """在 ABI v2 / v3 / v4 之间自动选择最小合法版本（支持 9+ 指针算子）。"""
    if any(k not in _PTR_KINDS and k not in _SCALAR_KINDS for k in kinds):
        raise ValueError(f"NC_UNSUPPORTED_ARG: {kinds!r}")
    num_ptrs = sum(1 for k in kinds if k in _PTR_KINDS)
    num_scalars = sum(1 for k in kinds if k in _SCALAR_KINDS)
    if num_ptrs <= 3 and num_scalars <= 4:
        return 2
    if num_ptrs <= 8 and num_scalars <= 12:
        return 3
    return 4  # 自动切入 NcKernelArgsV4 变长参数表


def clamp_block_size(
    requested_block: int,
    elem_bytes: int = 4,
    live_buffers: int = 3,
    config: CoralTargetConfig = DEFAULT_CORAL_CONFIG,
    safety_ratio: float = 0.5,
) -> int:
    """将 FlagGems 默认 GPU BLOCK_SIZE 裁剪为适合当前 DTCM 预算的最大 2 的幂。"""
    if requested_block <= 0 or elem_bytes <= 0 or live_buffers <= 0:
        raise ValueError("invalid block/element/buffer parameters")
    budget = int(config.usable_dtcm_bytes * safety_ratio)
    max_elems = max(1, budget // (elem_bytes * live_buffers))
    limit = min(requested_block, max_elems)
    power = 1
    while (power << 1) <= limit:
        power <<= 1
    return power


def coral_flaggems_configs(
    op_kind: str,
    config: CoralTargetConfig = DEFAULT_CORAL_CONFIG,
) -> list[dict]:
    """为常见 FlagGems 算子族生成 Coral 专用调优候选集（替代 GPU autotune 表）。"""
    if op_kind == "pointwise":
        blk = clamp_block_size(1024, elem_bytes=4, live_buffers=3, config=config)
        return [{"BLOCK_SIZE": blk, "num_warps": 1, "num_stages": 1}]
    if op_kind == "reduction":
        blk = clamp_block_size(512, elem_bytes=4, live_buffers=4, config=config)
        return [{"BLOCK_SIZE": blk, "num_warps": 1, "num_stages": 1}]
    if op_kind == "matmul_i8":
        return [{"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 32, "num_warps": 1, "num_stages": 1}]
    if op_kind == "matmul_f16":
        return [{"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16, "num_warps": 1, "num_stages": 1}]
    raise ValueError(f"unknown op_kind: {op_kind!r}")


def _self_test() -> None:
    assert select_abi_version(["*f32", "*f32", "i32"]) == 2
    assert select_abi_version(["*f32"] * 6 + ["i32"] * 6) == 3
    assert select_abi_version(["*f32"] * 9 + ["i32"] * 3) == 4
    assert clamp_block_size(4096, elem_bytes=4, live_buffers=3) == 1024
    assert clamp_block_size(4096, elem_bytes=4, live_buffers=4) == 512
    assert coral_flaggems_configs("pointwise")[0]["num_warps"] == 1
    assert coral_flaggems_configs("matmul_i8")[0]["BLOCK_K"] == 32
    print("PASS flaggems_adapter self-test (ABI v2/v3/v4 + DTCM clamp + Coral configs)")


if __name__ == "__main__":
    _self_test()
