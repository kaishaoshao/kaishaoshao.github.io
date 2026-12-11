#!/usr/bin/env python3
"""Host-only syntax, import, ABI v2/v3 selection, and entry_codegen check for examples/ch04."""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import entry_codegen
import rtl_transport
import runtime_abi
import runtime_elf


def main() -> None:
    py_files = sorted(HERE.glob("*.py"))
    assert len(py_files) >= 9, f"Expected >= 9 ch04 python files, got {len(py_files)}"
    for pyf in py_files:
        py_compile.compile(str(pyf), doraise=True)

    # Verify ABI v2 / v3 selection rules
    assert runtime_abi.select_abi(["*i32", "*i32", "i32"], None) == 2
    assert runtime_abi.select_abi(["*i32", "*i32", "*i32", "*i32", "i32", "i32"], None) == 3

    # Verify entry_codegen produces valid C wrapper for v2 and v3
    c_v2 = entry_codegen.emit_entry("vec_add", ["*i32", "*i32", "i32"], 2, True)
    c_v3 = entry_codegen.emit_entry("mat_add", ["*i32", "*i32", "*i32", "*i32", "i32", "i32"], 3, True)
    assert "vec_add" in c_v2 and "mat_add" in c_v3

    # Verify rtl_transport exposes unified single-core RTL entrypoints
    assert callable(rtl_transport.run_abi_v2_elf)
    assert hasattr(rtl_transport, "Core0RtlTransport")
    assert callable(runtime_elf.decode_elf)

    print(
        f"PASS ch04 runtime host check: {len(py_files)} python modules compiled, "
        f"ABI v2/v3 select + entry_codegen + Core0RtlTransport verified"
    )


if __name__ == "__main__":
    main()
