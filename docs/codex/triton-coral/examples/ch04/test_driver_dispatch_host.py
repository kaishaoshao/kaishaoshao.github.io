#!/usr/bin/env python3
"""Host-only unit test for Ch04.1/4.2/4.3 (driver dispatch, ELF guard, .bss bump, staging)."""
from __future__ import annotations

import importlib.util
import struct
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1] / "backend"
MOD_DIR = BACKEND if BACKEND.is_dir() else HERE
ABI_DIR = BACKEND if (BACKEND / "abi.py").is_file() else HERE.parent
sys.path.insert(0, str(ABI_DIR))
sys.path.insert(0, str(MOD_DIR))


def _make_elf(entry: int = 0, phdrs: list[tuple] | None = None, magic: bytes = b"\x7fELF\x01\x01\x01") -> bytes:
    # Minimal static RV32-LE ELF32 header + program headers + payload
    if phdrs is None:
        phdrs = [(1, 0x100, 0x0, 0x0, 16, 16, 5, 4)]
    hdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        magic.ljust(16, b"\x00"),
        2, 243, 1, entry, 52, 0, 0, 52, 32, len(phdrs), 0, 0, 0,
    )
    ph = b"".join(struct.pack("<8I", *p) for p in phdrs)
    return (hdr + ph).ljust(0x200, b"\x00")


def _load_driver_with_stubs():
    # Provide minimal triton stubs so Ch04.1 driver tests run with zero libtriton/simulator
    pkg = types.ModuleType("coral_ch04_pkg")
    pkg.__path__ = [str(MOD_DIR)]
    sys.modules["coral_ch04_pkg"] = pkg

    triton_mod = types.ModuleType("triton")
    backends_mod = types.ModuleType("triton.backends")
    compiler_mod = types.ModuleType("triton.backends.compiler")
    driver_base_mod = types.ModuleType("triton.backends.driver")

    class GPUTarget:
        def __init__(self, backend, arch, warp_size):
            self.backend, self.arch, self.warp_size = backend, arch, warp_size

    class DriverBase:
        pass

    compiler_mod.GPUTarget = GPUTarget
    driver_base_mod.DriverBase = DriverBase
    sys.modules["triton"] = triton_mod
    sys.modules["triton.backends"] = backends_mod
    sys.modules["triton.backends.compiler"] = compiler_mod
    sys.modules["triton.backends.driver"] = driver_base_mod

    for name in ("abi", "runtime_abi", "runtime_elf", "rtl_transport", "driver"):
        src_path = (ABI_DIR / "abi.py") if name == "abi" else (MOD_DIR / f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"coral_ch04_pkg.{name}", src_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"coral_ch04_pkg.{name}"] = mod
        spec.loader.exec_module(mod)

    return sys.modules["coral_ch04_pkg.driver"], sys.modules["coral_ch04_pkg.runtime_elf"], sys.modules["coral_ch04_pkg.rtl_transport"]


class _FakeTransport:
    def __init__(self):
        self.mem = bytearray(0x5000)
        self.free_windows = [(0x12000, 0x17000)]
        self.done_addr = 0x10080
        self.runs = []

    def online(self):
        return True

    def write(self, addr, data):
        if addr < 0x12000 or addr + len(data) > 0x17000:
            raise ValueError("outside DTCM")
        self.mem[addr - 0x12000 : addr - 0x12000 + len(data)] = data

    def read(self, addr, size):
        return bytes(self.mem[addr - 0x12000 : addr - 0x12000 + size])

    def load_elf(self, elf):
        self.loaded = elf

    def run_core0(self, entry, frame):
        self.runs.append((entry, frame))
        # Simulate x[i] = x[i] + y[i] on first 4 f32 values for alias test
        import struct as st
        from coral_ch04_pkg.abi import unpack_frame
        u = unpack_frame(frame)
        if len(u["bindings"]) == 3:
            a, b, c = u["bindings"]
            va = st.unpack("<4f", self.read(a, 16))
            vb = st.unpack("<4f", self.read(b, 16))
            self.write(c, st.pack("<4f", *(x + y for x, y in zip(va, vb))))


def _expect_err(fn, exc=ValueError, substr=""):
    try:
        fn()
    except exc as e:
        if substr and substr not in str(e):
            raise AssertionError(f"Expected {substr!r} in {e!r}")
        return
    raise AssertionError(f"Expected {exc.__name__}({substr!r})")


def main() -> None:
    drv, relf, rlt = _load_driver_with_stubs()

    # 1. runtime_elf.decode_elf() valid + negative guards
    entry, segs = relf.decode_elf(_make_elf(entry=0))
    assert entry == 0 and len(segs) == 1
    _expect_err(lambda: relf.decode_elf(b"short"), ValueError, "truncated")
    _expect_err(lambda: relf.decode_elf(_make_elf(magic=b"BAD!")), ValueError, "RV32")
    _expect_err(lambda: relf.decode_elf(_make_elf(entry=2)), ValueError, "ITCM")
    _expect_err(lambda: relf.decode_elf(_make_elf(phdrs=[(1, 0x100, 0x2000, 0x2000, 16, 16, 5, 4)])), ValueError, "outside")
    _expect_err(lambda: relf.decode_elf(_make_elf(phdrs=[
        (1, 0x100, 0x10100, 0x10100, 32, 64, 6, 4),
        (1, 0x120, 0x10120, 0x10120, 32, 32, 6, 4),
    ])), ValueError, "overlapping")
    _expect_err(lambda: relf.decode_elf(_make_elf(phdrs=[(1, 0x100, 0x0, 0x0, 32, 16, 5, 4)])), ValueError, "size")

    # 2. CoralDriver / CoralUtils device=None & invalid device=99
    tr = _FakeTransport()
    sess = drv.Core0Session(tr)
    drv._session = sess
    d = drv.CoralDriver()
    props = d.utils.get_device_properties(None)
    assert props["multiprocessor_count"] == 1 and props["max_shared_mem"] == 24576 and props["warpSize"] == 1
    assert d.utils.get_device_properties(sess.device) == props
    _expect_err(lambda: d.utils.get_device_properties(99), ValueError, "NC_INVALID_DEVICE")
    assert d.get_current_stream(None) == 0
    _expect_err(lambda: d.get_current_stream(99), ValueError, "NC_INVALID_DEVICE")

    # 3. load_binary() bumps free_windows[0] past large .bss AND reports n_regs >= 1
    big_bss_elf = _make_elf(phdrs=[
        (1, 0x100, 0x0, 0x0, 16, 16, 5, 4),
        (1, 0x120, 0x10100, 0x10100, 16, 0x2400, 6, 4),  # ends at 0x12500
    ])
    img, _, n_regs, _, _ = d.utils.load_binary("big_bss", big_bss_elf, 0, None)
    assert n_regs >= 1, n_regs
    assert sess.free_windows[0][0] >= 0x12500, sess.free_windows

    # 4. CoralLauncher guards + empty grid skip + host alias staging & DTCM reclaim
    src = types.SimpleNamespace(
        fn=types.SimpleNamespace(arg_names=("x", "y", "out")),
        signature={"x": "*fp32", "y": "*fp32", "out": "*fp32"},
    )
    meta = types.SimpleNamespace(abi_version=2)
    launcher = drv.CoralLauncher(src, meta)
    import struct as st
    x = bytearray(st.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    y = bytearray(st.pack("<4f", 0.5, 1.5, 2.5, 3.5))
    launcher(0, 1, 1, 0, img, None, None, None, None, x, y, x)  # empty grid skips
    assert len(tr.runs) == 0
    _expect_err(lambda: launcher(1, 1, 1, 1, img, None, None, None, None, x, y, x), RuntimeError, "NC_INVALID_SESSION")
    _expect_err(lambda: launcher(-1, 1, 1, 0, img, None, None, None, None, x, y, x), ValueError, "NC_INVALID_GRID_OR_ARGS")
    _expect_err(lambda: launcher(1, 1, 1, 0, img, None, None, None, None, x, y), ValueError, "NC_INVALID_GRID_OR_ARGS")

    saved_lo = sess.free_windows[0][0]
    for _ in range(3):
        launcher(1, 1, 1, 0, img, None, None, None, None, x, y, x)  # in-place x += y
    assert sess.free_windows[0][0] == saved_lo, "DTCM window leaked across launches"
    assert st.unpack("<4f", bytes(x)) == (2.5, 6.5, 10.5, 14.5)

    # 5. Core0RtlTransport._region() bounds check
    _expect_err(lambda: rlt.Core0RtlTransport._region(0x11FFF, 4), ValueError, "outside")
    _expect_err(lambda: rlt.Core0RtlTransport._region(0x16FFF, 4), ValueError, "outside")
    assert rlt.Core0RtlTransport._region(0x12000, 16) == slice(0, 16)

    print("PASS ch04 driver dispatch host test: decode_elf + device=None + .bss guard + launcher + alias/reclaim + region bounds")


if __name__ == "__main__":
    main()
