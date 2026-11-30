"""Coral NPU adapter helpers for FlagTree / FlagGems operator libraries.

核心职责（在不改写上层 FlagGems 算子源码的前提下适配 Coral 边缘硬件）：
1. 根据目标 DTCM 容量（默认 32 KiB，可扩展至 128/256 KiB）自动裁剪 GPU 风格的 BLOCK_SIZE，
   并强制 num_warps=1（Coral warp_size=1）。
2. 自动在 ABI v2 (<=3 ptr, <=4 scalar)、v3 (<=8 ptr, <=12 scalar) 与 v4 (变长参数表)
   之间选择最小合法协议，消除 LayerNorm backward 等 9+ 指针算子的参数上限。
3. 提供 FlagTree 风格的后端调优配置表，替换 GPU 默认大 tile 配置。
"""
from __future__ import annotations

from dataclasses import dataclass

_PTR_KINDS = {"*i1", "*i8", "*i16", "*i32", "*i64", "*f16", "*bf16", "*f32", "*fp32"}
_SCALAR_KINDS = {"i1", "i8", "i16", "i32", "f32", "fp32"}


@dataclass(frozen=True)
class CoralHardwareProfile:
    """描述当前 Coral RTL 配置（便于软件自动随硬件扩容自适应）。"""
    itcm_bytes: int = 8 * 1024
    dtcm_bytes: int = 32 * 1024
    stack_reserve_bytes: int = 4 * 1024
    abi_reserve_bytes: int = 256
    vlen_bits: int = 128
    has_zve32f: bool = False
    has_zfh: bool = False
    has_zvt_fp16: bool = False
    has_rv32a_atomics: bool = False

    @property
    def usable_dtcm_bytes(self) -> int:
        return max(0, self.dtcm_bytes - self.stack_reserve_bytes - self.abi_reserve_bytes)


DEFAULT_CORAL_PROFILE = CoralHardwareProfile()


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
    profile: CoralHardwareProfile = DEFAULT_CORAL_PROFILE,
    safety_ratio: float = 0.5,
) -> int:
    """将 FlagGems 默认 GPU BLOCK_SIZE 裁剪为适合当前 DTCM 预算的最大 2 的幂。"""
    if requested_block <= 0 or elem_bytes <= 0 or live_buffers <= 0:
        raise ValueError("invalid block/element/buffer parameters")
    budget = int(profile.usable_dtcm_bytes * safety_ratio)
    max_elems = max(1, budget // (elem_bytes * live_buffers))
    # 向下取不超过 min(requested_block, max_elems) 的最大 2 的幂
    limit = min(requested_block, max_elems)
    power = 1
    while (power << 1) <= limit:
        power <<= 1
    return power


def coral_flaggems_configs(
    op_kind: str,
    profile: CoralHardwareProfile = DEFAULT_CORAL_PROFILE,
) -> list[dict]:
    """为常见 FlagGems 算子族生成 Coral 专用调优候选集（替代 GPU autotune 表）。"""
    if op_kind == "pointwise":
        blk = clamp_block_size(1024, elem_bytes=4, live_buffers=3, profile=profile)
        return [{"BLOCK_SIZE": blk, "num_warps": 1, "num_stages": 1}]
    if op_kind == "reduction":
        blk = clamp_block_size(512, elem_bytes=4, live_buffers=4, profile=profile)
        return [{"BLOCK_SIZE": blk, "num_warps": 1, "num_stages": 1}]
    if op_kind == "matmul_i8":
        return [{"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 32, "num_warps": 1, "num_stages": 1}]
    if op_kind == "matmul_f16":
        return [{"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16, "num_warps": 1, "num_stages": 1}]
    raise ValueError(f"unknown op_kind: {op_kind!r}")


def _self_test() -> None:
    assert select_abi_version(["*f32", "*f32", "i32"]) == 2
    assert select_abi_version(["*f32"] * 6 + ["i32"] * 6) == 3
    # LayerNorm 锁式反向（9 个指针参数）自动升级到 ABI v4，不再被 v3 8 指针上限拦住！
    assert select_abi_version(["*f32"] * 9 + ["i32"] * 3) == 4

    # 32 KiB DTCM (28416B 可用, 50% 安全预算 = 14208B):
    # 3 个 f32 缓冲 -> 最多 1184 元素 -> 裁剪到 1024；4 个 f32 缓冲 -> 最多 888 -> 512。
    assert clamp_block_size(4096, elem_bytes=4, live_buffers=3) == 1024
    assert clamp_block_size(4096, elem_bytes=4, live_buffers=4) == 512

    # 硬件 DTCM 扩容到 128 KiB 后，自动解锁 4096 块大小！
    big_coral = CoralHardwareProfile(dtcm_bytes=128 * 1024, has_zve32f=True)
    assert clamp_block_size(4096, elem_bytes=4, live_buffers=3, profile=big_coral) == 4096
    assert coral_flaggems_configs("pointwise")[0]["num_warps"] == 1
    assert coral_flaggems_configs("matmul_i8")[0]["BLOCK_K"] == 32
    print("PASS flaggems_adapter self-test (ABI v2/v3/v4 + DTCM clamp + Coral configs)")


if __name__ == "__main__":
    _self_test()
