#!/usr/bin/env python3
"""0.8 节配套：在宿主端核对 ABI v2 / v3 参数帧的字节布局，并演示一次完整打包。

只依赖 Python 标准库（ctypes + struct），不需要工具链和 RTL：
    python3 -B examples/ch00/check_abi_frames.py

若传入 --clang <path>，还会用 RV32 Clang 编译 device/task_abi.h，
让设备端 _Static_assert 也确认同一份布局（宿主与设备两端对账）。
"""
import argparse
import ctypes
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

U32 = ctypes.c_uint32


class NcKernelArgs(ctypes.LittleEndianStructure):
    """ABI v2：68 B，与 examples/ch04/device/task_abi.h 的 NcKernelArgs 一一对应。"""
    _pack_ = 4
    _fields_ = [
        ("abi", U32), ("size", U32),
        ("program_id", U32 * 3), ("grid", U32 * 3), ("core_id", U32),
        ("bindings", U32 * 3), ("scalars", U32 * 4), ("done", U32),
    ]


class NcKernelArgsV3(ctypes.LittleEndianStructure):
    """ABI v3：128 B，与 task_abi.h 的 NcKernelArgsV3 一一对应。"""
    _pack_ = 4
    _fields_ = [
        ("abi", U32), ("size", U32),
        ("program_id", U32 * 3), ("grid", U32 * 3), ("core_id", U32),
        ("binding_count", U32), ("scalar_count", U32), ("done", U32),
        ("bindings", U32 * 8), ("scalars", U32 * 12),
    ]


# 期望值：教程与 task_abi.h 里 _Static_assert 锁死的数字。
EXPECTED = {
    NcKernelArgs: (68, {"abi": 0, "size": 4, "program_id": 8, "grid": 20,
                        "core_id": 32, "bindings": 36, "scalars": 48, "done": 64}),
    NcKernelArgsV3: (128, {"abi": 0, "size": 4, "program_id": 8, "grid": 20,
                           "core_id": 32, "binding_count": 36, "scalar_count": 40,
                           "done": 44, "bindings": 48, "scalars": 80}),
}


def dump_layout(cls):
    size, offsets = EXPECTED[cls]
    print(f"{cls.__name__}: sizeof = {ctypes.sizeof(cls)} B")
    for name, ctype in cls._fields_:
        off = getattr(cls, name).offset
        print(f"  +{off:3d}  {name:<14} {ctypes.sizeof(ctype):3d} B")
        assert off == offsets[name], (cls.__name__, name, off, offsets[name])
    assert ctypes.sizeof(cls) == size, (cls.__name__, ctypes.sizeof(cls), size)


def pack_v2(program_id, grid, bindings, scalars, done_addr):
    """宿主端打包：顺序必须与结构体字段顺序完全一致（done 在最后）。"""
    b = list(bindings) + [0] * (3 - len(bindings))
    s = list(scalars) + [0] * (4 - len(scalars))
    return struct.pack("<17I", 2, 68, *program_id, *grid, 0, *b, *s, done_addr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clang", help="可选：RV32 clang 路径，用于设备端 _Static_assert 对账")
    args = parser.parse_args()

    dump_layout(NcKernelArgs)
    dump_layout(NcKernelArgsV3)

    # 1) 两个版本共享前 36 字节头部：第 3 章读 program_id/grid 的代码升级 v3 不用改。
    for name in ("abi", "size", "program_id", "grid", "core_id"):
        assert getattr(NcKernelArgs, name).offset == getattr(NcKernelArgsV3, name).offset

    # 2) 打包一次 vector_add(X, Y, Z, N=20)，程序 (1,0,0)，grid (2,1,1)。
    frame = pack_v2((1, 0, 0), (2, 1, 1), (0x12000, 0x12100, 0x12200), (20,), 0x10080)
    view = NcKernelArgs.from_buffer_copy(frame)
    assert len(frame) == 68 and view.done == 0x10080 and view.scalars[0] == 20
    assert list(view.bindings) == [0x12000, 0x12100, 0x12200]
    print("pack_v2 OK: done 槽 =", hex(view.done), "（偏移 64，指向 DTCM 完成字）")

    # 3) 反例：把 DONE 错放到 bindings 前面（2.6 真实踩过的坑）。
    bad = struct.pack("<17I", 2, 68, 1, 0, 0, 2, 1, 1, 0,
                      0x10080, 0x12000, 0x12100, 0x12200, 20, 0, 0, 0)
    bad_view = NcKernelArgs.from_buffer_copy(bad)
    print("错误打包时设备读到 done =", hex(bad_view.done),
          "-> kernel 会把 1 写到地址 0x0（ITCM），RTL 永远等不到完成")
    assert bad_view.done == 0

    if args.clang:
        header = Path(__file__).resolve().parents[1] / "ch04" / "device" / "task_abi.h"
        src = (
            f'#include "{header}"\n#include <stddef.h>\n'
            "_Static_assert(sizeof(NcKernelArgs) == 68, \"v2 size\");\n"
            "_Static_assert(offsetof(NcKernelArgs, done) == 64, \"v2 done\");\n"
            "_Static_assert(sizeof(NcKernelArgsV3) == 128, \"v3 size\");\n"
            "_Static_assert(offsetof(NcKernelArgsV3, done) == 44, \"v3 done\");\n"
            "_Static_assert(offsetof(NcKernelArgsV3, bindings) == 48, \"v3 bindings\");\n"
            "_Static_assert(offsetof(NcKernelArgsV3, scalars) == 80, \"v3 scalars\");\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            c = Path(tmp) / "abi_check.c"
            c.write_text(src, encoding="utf-8")
            subprocess.run([args.clang, "--target=riscv32-unknown-elf", "-march=rv32imf",
                            "-mabi=ilp32", "-ffreestanding", "-fsyntax-only", str(c)],
                           check=True)
        print("device _Static_assert OK（RV32 Clang 与宿主 ctypes 布局一致）")

    print("PASS: ABI v2/v3 frame layout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
