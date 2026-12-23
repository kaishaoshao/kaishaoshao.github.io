# 4.1 节：接通 Coral driver 与 launcher 的真实分派

## 1. 这节课做什么

`S3-01` 接上当前 Triton checkout 的 `JITFunction.run → CompiledKernel._init_handles → CoralLauncher.__call__`。先打通串行 core0。`load_binary()` 解析 ELF 并保留镜像身份，真正装载在一个非空提交开始时执行。

| 文件 | 改动 |
| --- | --- |
| `third_party/coral/backend/driver.py` | 保留现有类型映射。换成真实会话绑定，添加 loader 和 launcher。 |
| `third_party/coral/backend/runtime_elf.py` | 新建：实现 `decode_elf()`，从 ELF32 的 `PT_LOAD` 提取 ITCM/DTCM 加载段并为 `.bss` 补零。 |
| `third_party/coral/backend/runtime_abi.py` | 下一课实现 ABI、缓冲区和主机参数转换。 |
| `coralnpu` 控制端或实际设备传输层 | 实现下文的装载、读写和 core0 启动接口。沿用 [3.2 节](../ch03-block-mask/02-mask-grid-and-boundary.md) 的 stop、load、clear done、start、wait 顺序。 |

## 2. 本章模块总览

本章正式主线**完全复用 2.5 产出的唯一静态 RV32 裸机 ELF**（不再维护第二套 Linux/QEMU 启动脚本），通过 [rtl_transport.py](../../examples/ch04/rtl_transport.py)（`Core0RtlTransport`）驱动真实单核 RTL（`coral-rvv-sim`）。各模块职责如下：

| 文件 | 负责什么 |
| --- | --- |
| [driver.py](../../examples/ch04/driver.py) | 建立会话，验证真正的 ELF，按逻辑坐标生成每个 program 的 frame。 |
| [runtime_abi.py](../../examples/ch04/runtime_abi.py) · [entry_codegen.py](../../examples/ch04/entry_codegen.py) | 地址与生命周期、宿主 slot、v2/v3 C wrapper 的参数还原。 |
| [rtl_transport.py](../../examples/ch04/rtl_transport.py) · [device/task_abi.h](../../examples/ch04/device/task_abi.h) | 直接运行 2.5 唯一裸机 ELF 在真实 Coral 单核 RTL（`coral-rvv-sim`）上回读 DTCM 与 `core_cycles`，沿用 [3.2 节](../ch03-block-mask/02-mask-grid-and-boundary.md) 的 core0 串行 Grid 语义。 |
| [run.py](../../examples/ch04/run.py) | 早期离线参考原型（可选对照，正式主线按 4.4 直接运行 RTL JIT）。 |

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

用下方整份代码替换 `third_party/coral/backend/driver.py`。保留上一节的 `runtime_elf.py`，随后在 4.2 写好 `abi.py` 和 `runtime_abi.py`（三维 Grid 遍历函数 `iter_program_ids` 直接内联在 `driver.py` 内，无需额外文件）。

`CoralUtils.load_binary()` 解码真实 Coral ELF。`CoralLauncher` 校验设备 buffer，按 x 变化最快的顺序执行每个逻辑 program。每次都把 `core_id` 写成 0。本节通过 `Core0RtlTransport` 直接把 2.5 产出的唯一裸机 ELF 装载进真实单核 Coral RTL（`coral-rvv-sim`）执行并回读结果；正式设备适配器接入后只需替换同一套 `Transport` 接口即可，全程不维护第二套 Linux/QEMU ELF。

```python
"""Single synchronous core0 driver for the chapter reference."""
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from hashlib import sha256
from itertools import count
from threading import Lock
from time import perf_counter

from .runtime_abi import canonical_arg_kind, pack_frame, pack_runtime_args
from .runtime_elf import decode_elf

_session_ids = count()
_session = None
_DONE = 0x20000C00


def iter_program_ids(grid):
    """Visit a validated three-axis Triton Grid on core0 (x fastest)."""
    nx, ny, nz = grid
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                yield x, y, z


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
        image = (self.session, entry, segments, sha256(elf).hexdigest(), elf)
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
        self.layout = getattr(metadata, "coral_layout", None)

    def __call__(self, nx, ny, nz, stream, image, packed_metadata,
                 launch_metadata, enter, exit, *args):
        session, entry, segments, identity, elf = image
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
                if hasattr(session.transport, "load_elf"):
                    session.transport.load_elf(elf)
                else:
                    session.transport.load_core0(segments)
                for program_id in iter_program_ids(grid):
                    frame = pack_frame(
                        self.abi, bindings, scalars, program_id=program_id,
                        grid=grid, core_id=0, done=session.done_addr)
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
        # 优先采用传输层声明的设备内存窗口与 done 地址：
        # - 单核 RTL（Core0RtlTransport）使用 DTCM [0x00012000, 0x00017000) 与 done=0x00010080；
        # - 多核共享 SRAM 平台使用 [0x20000000, 0x20004000) 与 done=0x20000C00。
        self.free_windows = list(getattr(
            transport, "free_windows",
            [(0x20000000, 0x20000C00), (0x20002000, 0x20004000)],
        ))
        self.done_addr = getattr(transport, "done_addr", _DONE)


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
        # 第 4 章用宿主 wall-clock 先跑通 autotune 流程；第 12.2 节接入硬件 mcycle 后，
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
        # 覆盖 2.4–8.4 全类型标量与指针，确保 FP32/FP16/BF16/I8 等内核无需再改 Driver。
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

## 5. 复用 2.6 的 Coral RTL 单核传输：`backend/rtl_transport.py`

你在 [2.6 节](../ch02-scalar-single-core/06-single-core-execution.md) 已经把 [examples/ch04/rtl_transport.py](../../examples/ch04/rtl_transport.py) 复制到了 `third_party/coral/backend/rtl_transport.py`——**本章无需新建第二个传输文件**，同一份 `rtl_transport.py` 已经内置了 `Core0RtlTransport`：
- 将 20 KiB DTCM `[0x00012000, 0x00017000)` 暴露给 `Core0Session`（避开 `0x10000` ABI 帧、`0x10100` `.data/.bss` 与顶部 4 KiB 栈）；
- 将 `done_addr` 设在 `0x00010080`（同时兼容 68B ABI v2 与 128B ABI v3 帧）；
- 支持 `Core0RtlTransport(save_elf="/tmp/run.elf")` 落盘自包含 ELF，随时用 `coral-sim /tmp/run.elf` 或 `coral-rtl-sim /tmp/run.elf --trace` 独立复现与抓波形；
- 通过 `last_cycles()` 返回真实 Verilator RTL `core_cycles`，直接对接 `CoralDriver.get_benchmarker()` / `@triton.autotune`。

确认 `third_party/coral/backend/rtl_transport.py` 与 [examples/ch04/rtl_transport.py](../../examples/ch04/rtl_transport.py) 同步即可继续下一节。

## 6. 4.1 独立宿主单元测试（零仿真器依赖）

运行 [test_driver_dispatch_host.py](../../examples/ch04/test_driver_dispatch_host.py)，直接覆盖 4.1 的关键边界与异常分支（`runtime_elf.decode_elf()` 6 类非法 ELF 拦截、`get_device_properties(None)` 放行与 `device=99` 拒绝、`load_binary()` `.bss` 防撞与 `n_regs >= 1`、`CoralLauncher` 异常入参 / 空 grid / 原地别名与 DTCM 自动回收、`Core0RtlTransport._region()` 越界拒绝）：

```bash
python3 -B docs/codex/triton-coral/examples/ch04/test_driver_dispatch_host.py
```
