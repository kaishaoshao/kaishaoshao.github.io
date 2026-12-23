###-----------------------------------------------------------------------------
## Triton 运行时驱动（Ch04+: 支持标准 kernel[grid](tensor, ...) 自动 DTCM 暂存/回写）
###-----------------------------------------------------------------------------
from __future__ import annotations

import ctypes
from hashlib import sha256
from itertools import count
import os
import struct
from threading import Lock

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from .abi import pack_frame
from .rtl_transport import DONE, DTCM_IO_BASE, DTCM_IO_SIZE, Core0RtlTransport
from .runtime_abi import DeviceBuffer, canonical_arg_kind, select_abi
from .runtime_elf import decode_elf

_session_ids = count()
_session = None


def _is_host_buffer(obj) -> bool:
    """Detect normal host tensor/buffer objects (torch.Tensor, numpy.ndarray, bytearray, array.array)."""
    if isinstance(obj, DeviceBuffer):
        return False
    if isinstance(obj, (bytearray, memoryview)):
        return True
    if hasattr(obj, "data_ptr") and hasattr(obj, "element_size") and hasattr(obj, "numel"):
        # torch.Tensor or compatible tensor object
        return True
    if hasattr(obj, "ctypes") and hasattr(obj, "nbytes"):
        # numpy.ndarray
        return True
    return False


def _host_read_bytes(obj) -> tuple[int, int, bytes, object]:
    """Return (host_key, nbytes, raw_bytes, writeback_fn)."""
    if isinstance(obj, bytearray):
        raw = bytes(obj)
        def _wb(data: bytes) -> None:
            obj[:] = data
        return (id(obj), len(raw), raw, _wb)
    if isinstance(obj, memoryview):
        raw = obj.tobytes()
        def _wb(data: bytes) -> None:
            obj.cast("B")[:] = data
        return (id(obj.obj) if obj.obj is not None else id(obj), len(raw), raw, _wb)
    if hasattr(obj, "data_ptr") and hasattr(obj, "element_size") and hasattr(obj, "numel"):
        # torch.Tensor (or tensor-compatible object with data_ptr/numel/element_size)
        ptr = int(obj.data_ptr())
        nbytes = int(obj.numel()) * int(obj.element_size())
        raw = ctypes.string_at(ptr, nbytes)
        def _wb(data: bytes) -> None:
            ctypes.memmove(ptr, data, nbytes)
        return (ptr, nbytes, raw, _wb)
    if hasattr(obj, "ctypes") and hasattr(obj, "nbytes"):
        # numpy.ndarray
        ptr = int(obj.ctypes.data)
        nbytes = int(obj.nbytes)
        raw = ctypes.string_at(ptr, nbytes)
        def _wb(data: bytes) -> None:
            ctypes.memmove(ptr, data, nbytes)
        return (ptr, nbytes, raw, _wb)
    raise ValueError(f"NC_UNSUPPORTED_ARG: {type(obj).__name__}")


def _stage_runtime_args(version, kinds, args, session):
    """Bind both DeviceBuffer and normal host tensors/buffers into DTCM automatically.

    - Preserves exact aliasing (same host pointer -> same DTCM address, safe for x += y).
    - Reclaims temporary staging window after launch so repeated calls never leak DTCM.
    """
    select_abi(kinds, version)
    bindings, scalars = [], []
    saved_windows = list(session.free_windows)
    staged: dict[int, tuple[int, int, object]] = {}  # host_key -> (dtcm_addr, nbytes, wb_fn)

    def _alloc_temp(nbytes: int, raw: bytes) -> int:
        need = max(4, nbytes)
        for idx, (lo, hi) in enumerate(session.free_windows):
            addr = (lo + 15) & ~15
            limit = addr + need
            if limit <= hi:
                if raw:
                    session.transport.write(addr, raw)
                session.free_windows[idx] = (limit, hi)
                return addr
        raise MemoryError(
            f"NC_DEVICE_CAPACITY: buffer ({nbytes}B) exceeds CoralNPU single-core DTCM pool"
        )

    try:
        for kind, arg in zip(kinds, args, strict=True):
            ck = canonical_arg_kind(kind)
            if ck.startswith("*"):
                if isinstance(arg, DeviceBuffer):
                    if arg.session is not session or session.allocations.get(arg.address) is not arg:
                        raise ValueError("NC_INVALID_BUFFER")
                    bindings.append(arg.address)
                elif _is_host_buffer(arg):
                    key, nbytes, raw, wb = _host_read_bytes(arg)
                    if key in staged:
                        addr = staged[key][0]
                    else:
                        addr = _alloc_temp(nbytes, raw)
                        staged[key] = (addr, nbytes, wb)
                    bindings.append(addr)
                else:
                    raise ValueError("NC_INVALID_BUFFER")
            elif ck == "f32":
                if type(arg) not in (int, float):
                    raise ValueError("NC_UNSUPPORTED_ARG")
                scalars.append(struct.unpack("<I", struct.pack("<f", arg))[0])
            else:
                if type(arg) is not int or not -2**31 <= arg < 2**31:
                    raise ValueError("NC_UNSUPPORTED_ARG")
                scalars.append(arg)
    except Exception:
        session.free_windows[:] = saved_windows
        raise

    def _commit_and_free():
        try:
            for addr, nbytes, wb in staged.values():
                if nbytes > 0:
                    wb(session.transport.read(addr, nbytes))
        finally:
            session.free_windows[:] = saved_windows

    return bindings, scalars, _commit_and_free


class CoralUtils:
    def __init__(self, session):
        self.session = session

    def get_device_properties(self, device):
        # On CPU-backed torch.device("cpu"), DEVICE.index is None.
        if device is not None and device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        # CoralNPU core_mini_axi defaults: 1 core, 32 KiB DTCM (24 KiB budget), 8 KiB ITCM.
        return {
            "multiprocessor_count": 1,
            "max_num_regs": 32,
            "max_shared_mem": 24576,
            "max_threads_per_sm": 1,
            "warpSize": 1,
        }

    def load_binary(self, name, elf, shared, device):
        self.get_device_properties(device)
        if shared:
            raise ValueError("NC_UNSUPPORTED_SHARED")
        entry, segments = decode_elf(elf)
        # coral_bss_guard: bump DTCM IO window past any large static .bss (e.g. 03-matmul 9 KiB)
        dtcm_end = max(
            (seg["address"] + seg["memsz"] for seg in segments if 0x10100 <= seg["address"] < 0x17000),
            default=DTCM_IO_BASE,
        )
        safe_base = max(DTCM_IO_BASE, (dtcm_end + 63) & ~63)
        if hasattr(self, "session") and self.session is not None and self.session.free_windows:
            lo, hi = self.session.free_windows[0]
            if lo < safe_base < hi:
                self.session.free_windows[0] = (safe_base, hi)
        image = (self.session, entry, segments, elf, sha256(elf).hexdigest())
        # Report n_regs >= 1 so upstream occupancy math (e.g. 02-fused-softmax.py)
        # never divides by zero on NUM_REGS // (n_regs * WARP_SIZE * num_warps).
        return image, image, 1, 0, 1

    def unload_module(self, module):
        return None


class CoralLauncher:
    def __init__(self, src, metadata):
        self.names = tuple(src.fn.arg_names)
        self.runtime_indices = tuple(
            i for i, name in enumerate(self.names) if src.signature[name] != "constexpr"
        )
        self.kinds = tuple(src.signature[self.names[i]] for i in self.runtime_indices)
        self.abi = metadata.abi_version

    def __call__(self, nx, ny, nz, stream, image, packed_metadata,
                 launch_metadata, enter, exit, *args):
        session, entry, segments, elf, identity = image
        grid = (nx, ny, nz)
        if _session is not session or stream != 0 or session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        if len(args) != len(self.names) or any(
            type(n) is not int or not 0 <= n < 2**31 for n in grid
        ):
            raise ValueError("NC_INVALID_GRID_OR_ARGS")
        if 0 in grid:
            return

        with session.lock:
            if _session is not session or session.failed:
                raise RuntimeError("NC_INVALID_SESSION")
            bindings, scalars, commit_and_free = _stage_runtime_args(
                self.abi, self.kinds, [args[i] for i in self.runtime_indices], session
            )
            if enter is not None:
                enter(launch_metadata)
            session.last_elf_sha256 = None
            try:
                if hasattr(session.transport, "load_elf"):
                    session.transport.load_elf(elf)
                else:
                    session.transport.load_core0(segments)
                for z in range(nz):
                    for y in range(ny):
                        for x in range(nx):
                            frame = pack_frame(
                                self.abi, bindings, scalars,
                                program_id=(x, y, z), grid=grid, core_id=0,
                                done=session.done_addr,
                            )
                            session.transport.run_core0(entry, frame)
                commit_and_free()
            except Exception:
                session.failed = True
                raise
            session.last_elf_sha256 = identity
            if exit is not None:
                exit(launch_metadata)


class Core0Session:
    def __init__(self, transport):
        self.transport = transport
        self.device = next(_session_ids)
        self.lock = Lock()
        self.failed = False
        self.last_elf_sha256 = None
        self.allocations = {}
        self.free_windows = list(
            getattr(transport, "free_windows", [(DTCM_IO_BASE, DTCM_IO_BASE + DTCM_IO_SIZE)])
        )
        self.done_addr = getattr(transport, "done_addr", DONE)


def activate_coral(transport):
    from triton.runtime import driver

    global _session
    if not transport.online():
        raise RuntimeError("Coral transport is offline")
    if _session is not None:
        with _session.lock:
            _session.failed = True
    _session = Core0Session(transport)
    active = CoralDriver()
    driver.set_active(active)
    return active.session


class CoralDriver(DriverBase):
    def __init__(self):
        super().__init__()
        global _session
        if _session is None:
            _session = Core0Session(Core0RtlTransport())
        self.session = _session
        self.utils = CoralUtils(self.session)
        self.launcher_cls = CoralLauncher

    @classmethod
    def is_active(cls) -> bool:
        return True

    def get_current_device(self):
        return self.session.device

    def get_current_stream(self, device):
        if device is not None and device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        return 0

    def get_current_target(self) -> GPUTarget:
        return GPUTarget("coral", arch="coral-rv32", warp_size=1)

    def map_python_to_cpp_type(self, ty: str) -> str:
        mapping = {
            "i1": "bool", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t",
            "u1": "bool", "u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t",
            "fp16": "uint16_t", "bf16": "uint16_t", "fp32": "float", "fp64": "double",
        }
        if ty.startswith("*"):
            return "void*"
        return mapping.get(ty, "void*")

    def get_active_torch_device(self):
        try:
            import torch
            return torch.device("cpu")
        except ImportError:
            return None

    def get_benchmarker(self):
        def _benchmark(kernel_call, *, quantiles=None, **kwargs):
            return [float(self.session.transport.last_cycles())] * (len(quantiles) if quantiles else 1)
        return _benchmark
