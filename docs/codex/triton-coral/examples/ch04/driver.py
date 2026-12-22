"""Single synchronous core0 driver for the chapter reference."""
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from hashlib import sha256
from itertools import count
from threading import Lock

from runtime_abi import pack_frame, pack_runtime_args
from runtime_elf import decode_elf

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
        # coral_bss_guard: 若 ELF 静态 .bss 越过默认 IO 起始地址（如 03-matmul 9096 B），
        # 动态抬高 session.free_windows[0] 下界，避免输入缓冲覆盖 .bss。
        if self.session is not None and self.session.free_windows:
            lo, hi = self.session.free_windows[0]
            dtcm_end = max(
                (seg["address"] + seg["memsz"] for seg in segments if 0x10100 <= seg["address"] < hi),
                default=lo,
            )
            safe_base = max(lo, (dtcm_end + 63) & ~63)
            if lo < safe_base < hi:
                self.session.free_windows[0] = (safe_base, hi)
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
        self.kinds = tuple(src.signature[self.names[i]] for i in self.runtime_indices)
        if self.kinds != tuple(metadata.coral_arg_kinds):
            raise ValueError("launcher and generated wrapper disagree")
        self.abi = metadata.abi_version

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
            if enter is not None:
                enter(launch_metadata)
            session.last_elf_sha256 = None
            try:
                session.transport.load_core0(segments)
                for z in range(nz):
                    for y in range(ny):
                        for x in range(nx):
                            frame = pack_frame(
                                self.abi, bindings, scalars, program_id=(x, y, z),
                                grid=grid, core_id=0,
                                done=getattr(self.session.transport, "done_addr", _DONE))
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
        self.free_windows = list(getattr(
            transport, "free_windows", [(0x20000000, 0x20000C00), (0x20002000, 0x20004000)]
        ))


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
        raise NotImplementedError("Torch device integration is outside G3")

    def get_benchmarker(self):
        raise NotImplementedError("Core0 G3 uses explicit execution measurements")

    def get_current_target(self):
        return GPUTarget("coral", "coral-rv32", 1)

    def map_python_to_cpp_type(self, ty):
        return {"i32": "int32_t", "*i32": "int32_t *"}[ty]
