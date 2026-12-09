"""Single synchronous core0 driver for the chapter reference."""
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from base64 import b64decode
from hashlib import sha256
from itertools import count
from threading import Lock
from time import perf_counter

from .grid import iter_program_ids
from .runtime_abi import canonical_arg_kind, pack_frame, pack_runtime_args
from .runtime_elf import decode_elf

_session_ids = count()
_session = None
_DONE = 0x20000C00


class CoralUtils:
    def __init__(self, session):
        self.session = session

    def get_device_properties(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        # 这个入口仅承诺 core0 和无动态 shared 的 kernel。
        return {"max_shared_mem": 0}

    def load_binary(self, name, elf, shared, device):
        self.get_device_properties(device)
        if shared:
            raise ValueError("NC_UNSUPPORTED_SHARED")
        entry, segments = decode_elf(elf)
        image = (self.session, entry, segments, sha256(elf).hexdigest())
        # Triton 此处需要 module、function、n_regs、n_spills、n_max_threads。
        # image 只持有宿主数据。装载留到非空 Grid 的真正启动。
        return image, image, 0, 0, 1

    def unload_module(self, module):
        # 无设备侧独立 module 句柄。回收宿主 image 由 Python 引用管理。
        return None


class CoralLauncher:
    def __init__(self, src, metadata):
        self.names = tuple(src.fn.arg_names)
        self.runtime_indices = tuple(i for i, name in enumerate(self.names)
                                     if src.signature[name] != "constexpr")
        self.kinds = tuple(canonical_arg_kind(src.signature[self.names[i]]) for i in self.runtime_indices)
        if self.kinds != tuple(map(canonical_arg_kind, metadata.coral_arg_kinds)):
            raise ValueError("launcher and generated wrapper disagree")
        self.abi = metadata.abi_version
        companion = getattr(metadata, "qemu_elf", None)
        self.qemu_elf = b64decode(companion, validate=True) if companion else None
        self.layout = getattr(metadata, "coral_layout", None)

    def __call__(self, nx, ny, nz, stream, image, packed_metadata,
                 launch_metadata, enter, exit, *args):
        session, entry, segments, identity = image
        grid = (nx, ny, nz)
        if _session is not session or stream != 0 or session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        if len(args) != len(self.names) or any(type(n) is not int or not 0 <= n < 2**31
                                               for n in grid):
            raise ValueError("NC_INVALID_GRID_OR_ARGS")
        if 0 in grid:
            # 这里甚至不写共享完成字。JIT 允许提前完成编译与宿主侧解析。
            return

        with session.lock:
            if _session is not session or session.failed:
                raise RuntimeError("NC_INVALID_SESSION")
            bindings, scalars = pack_runtime_args(
                self.abi, self.kinds, [args[i] for i in self.runtime_indices], session)
            if self.layout is not None:
                from .structured import validate_launch
                validate_launch(self.layout, args, self.runtime_indices, grid)
            if enter is not None:
                enter(launch_metadata)
            session.last_elf_sha256 = None
            try:
                if self.qemu_elf is not None:
                    session.transport.load_companion(self.qemu_elf)
                else:
                    session.transport.load_core0(segments)
                for program_id in iter_program_ids(grid):
                    frame = pack_frame(
                        self.abi, bindings, scalars, program_id=program_id,
                        grid=grid, core_id=0, done=_DONE)
                    session.transport.run_core0(entry, frame)
            except Exception:
                # 传输异常可能留下部分写入。新会话应在硬件恢复后另行建立。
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
        # 避开 0xc00 的 done、观测区和其他固件保留区。窗口由实际平台配置。
        self.free_windows = [(0x20000000, 0x20000C00), (0x20002000, 0x20004000)]


def activate_coral(transport):
    from triton.runtime import driver

    global _session
    if not transport.online():
        raise RuntimeError("Coral transport is offline")
    if _session is not None:
        # 切换激活会话前，等待同步提交退出，再让旧 buffer 句柄失效。
        with _session.lock:
            _session.failed = True
    _session = Core0Session(transport)
    active = CoralDriver()
    driver.set_active(active)
    return active.session

class CoralDriver(DriverBase):
    def __init__(self):
        super().__init__()
        if not self.is_active():
            raise RuntimeError("activate the Coral transport first")
        self.session = _session
        self.utils = CoralUtils(self.session)
        self.launcher_cls = CoralLauncher

    @classmethod
    def is_active(cls):
        return (_session is not None and not _session.failed
                and _session.transport.online())

    def get_current_device(self):
        return self.session.device

    def get_current_stream(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        return 0  # 首版只有一条串行流。

    def get_active_torch_device(self):
        # Coral 设备端使用显式 DeviceBuffer（或由适配层将 CPU torch.Tensor 同步进共享区）；
        # 若宿主机安装了 PyTorch，返回 CPU 设备以便前端工具查询默认 dtype/shape。
        import torch
        return torch.device("cpu")

    def get_benchmarker(self):
        # 对接 triton.autotune：返回 (fn, quantiles=...) -> list[float] | float。
        # 第 4 章用宿主 wall-clock 先跑通 autotune 流程；第 11.2 节接入硬件 mcycle 后，
        # 若 transport 提供 last_cycles() 则优先按设备周期排序，避免仿真耗时干扰选型。
        session = self.session

        def bench(fn, quantiles=None, warmup=1, rep=3):
            for _ in range(warmup):
                fn()
            samples = []
            for _ in range(rep):
                t0 = perf_counter()
                fn()
                t1 = perf_counter()
                cycles = getattr(session.transport, "last_cycles", None)
                samples.append(float(cycles()) if callable(cycles) else (t1 - t0) * 1e3)
            samples.sort()
            if quantiles is None:
                return samples[len(samples) // 2]
            return [samples[min(len(samples) - 1, int(q * len(samples)))] for q in quantiles]

        return bench

    def get_current_target(self):
        return GPUTarget("coral", "coral-rv32", 1)

    def map_python_to_cpp_type(self, ty):
        # 覆盖 2.4–8.5 全类型标量与指针，确保 FP32/FP16/BF16/I8 等内核无需再改 Driver。
        base = {
            "i1": "uint8_t", "i8": "int8_t", "i16": "int16_t",
            "i32": "int32_t", "i64": "int64_t",
            "u1": "uint8_t", "u8": "uint8_t", "u16": "uint16_t",
            "u32": "uint32_t", "u64": "uint64_t",
            "fp16": "uint16_t", "f16": "uint16_t", "bf16": "uint16_t",
            "fp32": "float", "f32": "float",
            "fp64": "double", "f64": "double",
        }
        if ty.startswith("*"):
            inner = ty[1:]
            if inner in base:
                return f"{base[inner]} *"
        if ty in base:
            return base[ty]
        raise KeyError(f"unsupported Coral driver type: {ty!r}")
