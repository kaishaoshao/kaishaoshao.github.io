#!/usr/bin/env python3
"""Host-only unit test for Ch01 (1.2 ABI contract & 1.3 frontend options/target)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1]
sys.path.insert(0, str(DOCS / "examples"))
sys.path.insert(0, str(DOCS / "examples" / "ch04"))

import abi  # noqa: E402
import runtime_abi  # noqa: E402


def main() -> None:
    # 1.2 ABI v2/v3 frame contract: sizes & non-overlap with DONE=0x10080
    ABI_BASE = 0x00010000
    DONE_ADDR = 0x00010080
    assert abi.CAPACITY[2] == (3, 4), abi.CAPACITY[2]
    assert abi.CAPACITY[3] == (8, 12), abi.CAPACITY[3]
    v2_frame = abi.pack_frame(2, [0x12000, 0x12100], [16], program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=DONE_ADDR)
    v3_frame = abi.pack_frame(3, [0x12000, 0x12100, 0x12200, 0x12300], [1, 2, 3, 4, 5], program_id=(0, 0, 0), grid=(1, 1, 1), core_id=0, done=DONE_ADDR)
    assert len(v2_frame) == 68 and ABI_BASE + len(v2_frame) <= DONE_ADDR
    assert len(v3_frame) == 128 and ABI_BASE + len(v3_frame) <= DONE_ADDR
    assert runtime_abi.select_abi(["*fp32", "*fp32", "i32"]) == 2
    assert runtime_abi.select_abi(["*fp32", "*fp32", "*fp32", "*fp32", "i32", "i32", "i32", "i32", "i32"]) == 3

    # 1.3 Frontend options & target contract parsed cleanly from ch04/compiler.py
    comp_src = (DOCS / "examples" / "ch04" / "compiler.py").read_text(encoding="utf-8")
    tree = ast.parse(comp_src)
    opt_fields = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "CoralOptions":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    opt_fields.add(stmt.target.id)
    required = {"arch", "num_warps", "num_stages", "num_ctas", "abi_version", "enable_coral_opt", "enable_zvt"}
    missing = required - opt_fields
    assert not missing, f"CoralOptions missing fields: {missing}"
    assert 'target.backend == "coral"' in comp_src and '"coral-rv32"' in comp_src and "target.warp_size == 1" in comp_src

    print("PASS ch01 contract test: ABI v2(68B)/v3(128B) non-overlap + CoralOptions + GPUTarget verified")


if __name__ == "__main__":
    main()
