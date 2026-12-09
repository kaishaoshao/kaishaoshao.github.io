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

[examples/ch04/run.py](../../examples/ch04/run.py) 是从导入到执行都能运行的一套独立参考原型，按 [4.4 的命令](04-jit-acceptance.md#2-先跑可执行的参考测试) 直接启动。注意其中 [lower.py](../../examples/ch04/lower.py) 是为了解耦 JIT 运行时调试而写的受限 Python `TTIR → C` 转译原型，仅用于参考验证；本章下方的正式驱动和 4.3 编译器会复用第 2–3 章的 C++ Pass，4.4 给出直接验证步骤。

```bash
"$CORAL_PYTHON" -B "$CORAL_TUTORIAL/ch04/run.py" \
  --sdk "$CORAL_LLVM_ROOT" --out "$CORAL_TEST_OUT/ch04-driver" --qemu qemu-riscv32
```

预期：`PASS ch04: 11 cases (QEMU reference)`。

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

## 3. 写入正式后端的 driver

用下方整份代码替换 `third_party/coral/backend/driver.py`。保留上一节的 `runtime_elf.py` 和 [3.3 的 `grid.py`](../ch03-block-mask/03-sequential-multi-program.md)，随后在 4.2 写好 `abi.py` 和 `runtime_abi.py`。这三个依赖齐全后再导入 driver。

`CoralUtils.load_binary()` 解码真实 Coral ELF。`CoralLauncher` 校验设备 buffer，按 x 变化最快的顺序执行每个逻辑 program。每次都把 `core_id` 写成 0。普通模式调用设备适配器的 `load_core0()`，QEMU 验证模式由 4.3 生成配套 ELF，再由本节的传输类运行。

```python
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
```

## 4. 移入正式后端后的测试入口

先用 [4.2](02-buffer-lifecycle-v3-abi.md) 的代码补齐 `runtime_abi.py`。以上是纯 Python 改动，重启解释器即可。修改 C++ 降级时才重建插件。用 [4.4](04-jit-acceptance.md) 的 `S1.copy.jit` 核对实际装载的 ELF 哈希与 `compiled.asm["elf"]` 一致，再查输出和 launch 计数。运行时的底层传输层需要按项目所选 RTL 或设备接入。

## 5. 写入 QEMU 单核传输

创建 `third_party/coral/backend/qemu_transport.py`。运行时把 ABI 帧和共享区字节交给配套 ELF，退出后读回同一份共享区并核对完成字。真实 RTL 适配器也可复用这个 driver 的会话接口，自行实现共享区读写、ELF 段装载、运行和完成等待。

```python
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .abi import unpack_frame

SHARED = 0x20000000
DONE = 0x20000C00
SIZE = 0x4000


class Core0QemuTransport:
    def __init__(self, executable="qemu-riscv32"):
        self.executable = executable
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

    def load_companion(self, program):
        self.loaded = program

    def load_core0(self, segments):
        raise ValueError("compile with qemu=True for Core0QemuTransport")

    def run_core0(self, entry, frame):
        args = unpack_frame(frame)
        if entry != 0 or args["core_id"] != 0 or args["done"] != DONE:
            raise ValueError("unexpected core0 entry / completion address")
        self.write(DONE, bytes(4))
        if self.loaded is None:
            raise ValueError("no QEMU companion has been loaded")
        with TemporaryDirectory(prefix="coral-core0-qemu-") as directory:
            executable = Path(directory) / "core0.elf"
            executable.write_bytes(self.loaded)
            executable.chmod(0o700)
            result = subprocess.run([self.executable, str(executable)], check=True, timeout=15,
                                    input=frame.ljust(128, b"\0") + self.memory,
                                    capture_output=True)
        if len(result.stdout) != SIZE or result.stdout[DONE-SHARED:DONE-SHARED+4] != b"\1\0\0\0":
            raise ValueError("RV32 program did not write done")
        self.memory[:] = result.stdout
        self.launches.append(args)
```
