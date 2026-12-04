# 4.1 节：接通 Coral driver 与 launcher 的真实分派

## 1. 这节课做什么

`S3-01` 接上当前 Triton checkout 的 `JITFunction.run → CompiledKernel._init_handles → CoralLauncher.__call__`。先打通串行 core0。`load_binary()` 解析 ELF 并保留镜像身份，真正装载在一个非空提交开始时执行。

| 文件 | 改动 |
| --- | --- |
| `third_party/coral/backend/driver.py` | 保留现有类型映射。换成真实会话绑定，添加 loader 和 launcher。 |
| `third_party/coral/backend/runtime_elf.py` | 新建：实现 `decode_elf()`，从 ELF32 的 `PT_LOAD` 提取 ITCM/DTCM 加载段并为 `.bss` 补零。 |
| `third_party/coral/backend/runtime_abi.py` | 下一课实现 ABI、缓冲区和主机参数转换。 |
| `coralnpu` 控制端或实际设备传输层 | 实现下文的装载、读写和 core0 启动接口。沿用 [3.3 节](../ch03-block-mask/03-sequential-multi-program.md) 的 stop、load、clear done、start、wait 顺序。 |

## 2. 先运行完整参考源码

[examples/ch04/run.py](../../examples/ch04/run.py) 是从导入到执行都能运行的一套独立参考原型，按 [4.4 的命令](04-jit-acceptance.md#2-先跑可执行的参考测试) 直接启动。注意其中 [lower.py](../../examples/ch04/lower.py) 是为了解耦 JIT 运行时调试而写的受限 Python `TTIR → C` 转译原型，仅用于参考验证；移入正式 backend 时，kernel 降级仍走第 2–3 章和第 5 章的 C++ MLIR 流水线，本节只迁入 driver、launcher、ABI 和缓存逻辑。

| 文件 | 负责什么 |
| --- | --- |
| [driver.py](../../examples/ch04/driver.py) | 建立会话，验证真正的 ELF，按逻辑坐标生成每个 program 的 frame。 |
| [runtime_abi.py](../../examples/ch04/runtime_abi.py) · [entry_codegen.py](../../examples/ch04/entry_codegen.py) | 地址与生命周期、宿主 slot、v2/v3 C wrapper 的参数还原。 |
| [lower.py](../../examples/ch04/lower.py) · [compiler.py](../../examples/ch04/compiler.py) | 从真实 TTIR 的 SSA 逐 op 生成受限标量/一维 C，再经锁定 SDK 生成 LLVM IR 和 RV32 ELF。 |
| [transport.py](../../examples/ch04/transport.py) · [device/task_abi.h](../../examples/ch04/device/task_abi.h) | 复用同一份目标对象，以 QEMU/RV32 Linux 测 ABI 和数值。工程版在这里接设备适配器，并沿用 [3.3 节](../ch03-block-mask/03-sequential-multi-program.md) 的 core0 串行 Grid 语义。 |
| [run.py](../../examples/ch04/run.py) | 发起标准 JIT/AOT、捕获 frame 和 ELF 身份、逐步对照独立参考。 |

## 2.5 编写 ELF32 加载段解析器：`backend/runtime_elf.py`

设备装载器不依赖 ELF 的节名或符号表，只按程序头（`PT_LOAD`）把指令与数据段写进 ITCM / DTCM，并把 `.bss` 多出的 `[p_filesz, p_memsz)` 区间补零。新建 `third_party/coral/backend/runtime_elf.py`（完整参考也见 [examples/ch04/runtime_elf.py](../../examples/ch04/runtime_elf.py)）：

```python
import struct

# ELF32 小端头结构（52 字节）与单个 Program Header（32 字节）。
ELF_HEADER = struct.Struct("<16sHHIIIIIHHHHHH")
PROGRAM_HEADER = struct.Struct("<8I")

# 允许装载的两块 Coral 核内地址窗：
# - flags == 5 (PF_R | PF_X)：ITCM 指令区 [0x00000000, 0x00002000)（8 KiB）
# - flags == 6 (PF_R | PF_W)：DTCM 数据区 [0x00010100, 0x00017000)（避开 ABI 帧和顶部栈）
REGIONS = {5: (0x00000000, 0x00002000), 6: (0x00010100, 0x00017000)}


def decode_elf(elf: bytes):
    """校验静态小端 RV32 ELF，返回 (入口地址 entry, 按地址排序的加载段列表)。"""
    if len(elf) < ELF_HEADER.size:
        raise ValueError("truncated ELF header")

    (ident, kind, machine, version, entry, phoff, _, flags,
     ehsize, phentsize, phnum, _, _, _) = ELF_HEADER.unpack_from(elf)

    # 依次核对：ELF32 魔数 + 小端 + 版本1 / ET_EXEC(2) / EM_RISCV(243) / ILP32 软浮点标志(0)。
    if (ident[:7] != b"\x7fELF\x01\x01\x01" or kind != 2 or machine != 243
            or version != 1 or flags != 0):
        raise ValueError("expected static little-endian RV32 ELF using ILP32")
    if (ehsize != ELF_HEADER.size or phentsize != PROGRAM_HEADER.size
            or not 1 <= phnum <= 8 or phoff < ehsize
            or phoff + phnum * phentsize > len(elf)):
        raise ValueError("invalid or truncated program headers")

    segments = []
    for i in range(phnum):
        (p_type, offset, vaddr, paddr, filesz, memsz, perms, align) = (
            PROGRAM_HEADER.unpack_from(elf, phoff + i * phentsize)
        )
        # 跳过 PT_NULL(0) 与不装载的 PT_RISCV_ATTRIBUTES(0x70000003)。
        if p_type in (0, 0x70000003):
            continue
        # 其余必须是合法权限的 PT_LOAD(1) 段。
        if p_type != 1 or perms not in REGIONS:
            raise ValueError(f"unsupported program header {i}")

        low, high = REGIONS[perms]
        if vaddr != paddr or not low <= paddr < high or paddr + memsz > high:
            raise ValueError(f"segment {i} outside its Coral memory region")
        if (offset > len(elf) or filesz > memsz or offset + filesz > len(elf)
                or memsz == 0 or (paddr | memsz) & 3):
            raise ValueError(f"invalid segment {i} file or memory size")
        if align > 1 and (align & (align - 1) or (paddr - offset) % align):
            raise ValueError(f"invalid segment {i} alignment")

        # 拷贝 ELF 文件中实际存在的字节，并用 0 字节补足 memsz - filesz（即清零 .bss）。
        data = elf[offset:offset + filesz] + bytes(memsz - filesz)
        segments.append({
            "address": paddr, "flags": perms,
            "filesz": filesz, "memsz": memsz, "data": data,
        })

    # 按物理地址升序排列并检查相邻加载段绝不重叠。
    segments.sort(key=lambda seg: seg["address"])
    for prev, curr in zip(segments, segments[1:]):
        if prev["address"] + prev["memsz"] > curr["address"]:
            raise ValueError("overlapping PT_LOAD segments")

    # 入口地址必须 4 字节对齐，且落在有真实指令字节的可执行 ITCM 段内。
    if entry & 3 or not any(
        s["flags"] == 5 and s["address"] <= entry < s["address"] + s["filesz"]
        for s in segments
    ):
        raise ValueError("entry outside file-backed executable ITCM")

    return entry, segments
```

## 3. 在 driver.py 添加 loader 与 launcher

保留现有 `GPUTarget` 与 `DriverBase` 的 import，在 import 区补：

```python
from hashlib import sha256
from itertools import count
from threading import Lock

from .runtime_abi import pack_frame, pack_runtime_args
from .runtime_elf import decode_elf
```

在 `CoralDriver` 类前添加下列实现。`transport` 由适配器传入，提供 `online()`、`write(address, bytes)`、`read(address, size)`、`load_core0(segments)` 和 `run_core0(entry, frame)`。`load_core0` 在停核状态写入并验证 ELF 段；`run_core0` 按 [3.3 节](../ch03-block-mask/03-sequential-multi-program.md) 清空完成字、写本次参数帧、启动 core0，等待 done 加 WFI，失败时抛出异常且终止本次会话。适配器应从控制端收集真实装载、启动和完成日志。

```python
_session_ids = count()
_session = None
_DONE = 0x20000C00


class CoralUtils:
    """实现 Triton DriverBase.utils 接口：向运行时汇报设备属性并解析编译好的 ELF。"""

    def __init__(self, session):
        self.session = session

    def get_device_properties(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        # 当前单核同步驱动不开放 GPU 风格的动态 shared memory。
        return {"max_shared_mem": 0}

    def load_binary(self, name, elf, shared, device):
        """Triton 编译完 ELF 后调用的装载钩子。

        Triton 上游 CompiledKernel._init_handles() 强约定必须返回 5 元组：
          (module_handle, function_handle, n_regs, n_spills, n_max_threads)
        - module/function：这里均返回宿主解析后的不可变 image 元组（含入口、加载段和 SHA256），
          真正写入硬件 ITCM/DTCM 延迟到非空 Grid 启动时执行，确保零 Grid 零硬件副作用；
        - n_regs / n_spills：静态估计值，单核标量/RVV 暂填 0；
        - n_max_threads：Coral 单核 warp_size=1，固定填 1。
        """
        self.get_device_properties(device)
        if shared:
            raise ValueError("NC_UNSUPPORTED_SHARED")
        entry, segments = decode_elf(elf)
        image = (self.session, entry, segments, sha256(elf).hexdigest())
        return image, image, 0, 0, 1

    def unload_module(self, module):
        # 宿主侧 image 由 Python GC 回收，无需额外设备释放调用。
        return None


class CoralLauncher:
    """实现 Triton kernel[grid](*args) 的实际运行时分派器。"""

    def __init__(self, src, metadata):
        # 记录源码所有形参名，并筛出去掉 constexpr 后的运行时参数下标与类型，
        # 与编译期写入的 metadata.coral_arg_kinds 核对一致，防止 ABI 错位。
        self.names = tuple(src.fn.arg_names)
        self.runtime_indices = tuple(i for i, name in enumerate(self.names)
                                     if src.signature[name] != "constexpr")
        self.kinds = tuple(src.signature[self.names[i]] for i in self.runtime_indices)
        if self.kinds != tuple(metadata.coral_arg_kinds):
            raise ValueError("launcher and generated wrapper disagree")
        self.abi = metadata.abi_version

    def __call__(self, nx, ny, nz, stream, image, packed_metadata,
                 launch_metadata, enter, exit, *args):
        """Triton JITFunction.run() 固定传入 9 个框架前置参数 + 用户实参 *args：
          - nx, ny, nz      : 逻辑 Grid 三个维度的大小（任一维 <= 0 表示零 Grid）
          - stream          : 异步流句柄（Coral 单核同步驱动暂忽略）
          - image           : load_binary() 返回的 function_handle（即我们的 image 元组）
          - packed_metadata : CoralBackend.pack_metadata() 返回的元组
          - launch_metadata : 供性能钩子读取的启动元数据
          - enter / exit    : Triton 运行时 launch 前后钩子回调（可能为 None）
          - *args           : 用户传给 kernel[grid](...) 的全部原始实参（含 constexpr）
        """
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
```

替换 `CoralDriver` 中的 `__init__`、`is_active` 和占位方法，保留 `map_python_to_cpp_type`、`get_current_target`。

```python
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
```

设备侧在执行每个正例前还须从当前分配的缓冲区检查访问范围。`pack_runtime_args()` 校验句柄、dtype 和 slot，语义访问范围由 G2 的检查结合 kernel 和 Grid 计算。串行样例由一个宿主线程激活、读写和提交。需要并发或异步 stream 时再扩展会话、加载状态和资源回收协议。

### 本地无硬件时如何立刻跑通 `kernel[grid](...)`？

你不必等到接好真实 RTL 硬件才验证 `CoralDriver`。参考 [examples/ch04/transport.py](../../examples/ch04/transport.py) 的 `QemuTransport` 实现：它在宿主维护一块模拟共享 SRAM 字节数组，把 `load_core0` 和 `run_core0` 映射到 `qemu-riscv32` 执行同一份 `kernel.o` + `entry.o`，只需在启动会话时传入 `activate_coral_session(QemuTransport(...))`，就能在本机直接跑通标准 Triton `vector_add[(3,)](x, y, z, 37, BLOCK=16)`！

## 4. 移入正式后端后的测试入口

先用 [4.2](02-buffer-lifecycle-v3-abi.md) 的代码补齐 `runtime_abi.py`。以上是纯 Python 改动，重启解释器即可。修改 C++ 降级时才重建插件。用 [4.4](04-jit-acceptance.md) 的 `S1.copy.jit` 核对实际装载的 ELF 哈希与 `compiled.asm["elf"]` 一致，再查输出和 launch 计数。运行时的底层传输层需要按项目所选 RTL 或设备接入。

## 完整的单核驱动与传输示例

下方是 4.4 QEMU 测试实际使用的两个文件。参考目录使用同级模块导入，`driver.py` 依赖 4.2 的 `runtime_abi.py` 和本节的 ELF 解析器。接入 `third_party/coral/backend/` 时，沿用上文的包内导入和现有后端注册，由运行时会话提供设备传输。先通过 4.4 的 11 项参考测试，再让相同的标准 Triton 调用走正式后端。

### `examples/ch04/driver.py`

```python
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
        raise NotImplementedError("Torch device integration is outside G3")

    def get_benchmarker(self):
        raise NotImplementedError("Core0 G3 uses explicit execution measurements")

    def get_current_target(self):
        return GPUTarget("coral", "coral-rv32", 1)

    def map_python_to_cpp_type(self, ty):
        return {"i32": "int32_t", "*i32": "int32_t *"}[ty]
```

### `examples/ch04/transport.py`

```python
"""Execute RV32 instructions under QEMU user mode and inspect ABI-visible memory."""
import hashlib
import subprocess

from abi import unpack_frame

SHARED = 0x20000000
DONE = 0x20000C00
SIZE = 0x4000


def segment_key(segments):
    return tuple((s["address"], hashlib.sha256(s["data"]).hexdigest()) for s in segments)


class QemuTransport:
    def __init__(self, executable, images):
        self.executable = executable
        self.images = images
        self.memory = bytearray(SIZE)
        self.launches = []
        self.loaded = None

    def online(self):
        return True

    @staticmethod
    def region(address, size):
        if size < 0 or not SHARED <= address <= SHARED + SIZE - size:
            raise ValueError("outside simulated shared buffer")
        start = address - SHARED
        return slice(start, start + size)

    def write(self, address, payload):
        self.memory[self.region(address, len(payload))] = payload

    def read(self, address, size):
        return bytes(self.memory[self.region(address, size)])

    def load_core0(self, segments):
        # The paired Linux ELF was linked from the same kernel.o and entry.o.
        # Key lookup ensures the request belongs to the corresponding Coral ELF.
        self.loaded = self.images[segment_key(segments)]

    def run_core0(self, entry, frame):
        args = unpack_frame(frame)
        if entry != 0 or args["core_id"] != 0 or args["done"] != DONE:
            raise ValueError("unexpected core0 entry / completion address")
        self.write(DONE, bytes(4))
        result = subprocess.run([self.executable, str(self.loaded)], check=True, timeout=15,
                                input=frame.ljust(128, b"\0") + self.memory,
                                capture_output=True)
        if len(result.stdout) != SIZE or result.stdout[DONE-SHARED:DONE-SHARED+4] != b"\1\0\0\0":
            raise ValueError("RV32 program did not write done")
        self.memory[:] = result.stdout
        self.launches.append(args)
```
