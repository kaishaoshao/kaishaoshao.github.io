# 4.1 节：接通 Coral driver 与 launcher 的真实分派

## 1. 这节课做什么

`S3-01` 接上当前 Triton checkout 的 `JITFunction.run → CompiledKernel._init_handles → CoralLauncher.__call__`。先打通串行 core0。`load_binary()` 解析 ELF 并保留镜像身份，真正装载在一个非空提交开始时执行。

| 文件 | 改动 |
| --- | --- |
| `third_party/coral/backend/driver.py` | 保留现有类型映射。换成真实会话绑定，添加 loader 和 launcher。 |
| `third_party/coral/backend/runtime_elf.py` | 新建：实现 `decode_elf()`，从 ELF32 的 `PT_LOAD` 提取 ITCM/DTCM 加载段并为 `.bss` 补零。 |
| `third_party/coral/backend/runtime_abi.py` | 下一课实现 ABI、缓冲区和主机参数转换。 |
| `coralnpu` 控制端或实际设备传输层 | 实现下文的装载、读写和 core0 启动接口。沿用 [3.3 节](../ch03-block-mask/03-sequential-multi-program.md) 的 stop、load、clear done、start、wait 顺序。 |

## 2. 本章模块总览

本章正式主线**完全复用 2.5 产出的唯一静态 RV32 裸机 ELF**（不再维护第二套 Linux/QEMU 启动脚本），通过 [rtl_transport.py](../../examples/ch04/rtl_transport.py)（`Core0RtlTransport`）驱动真实单核 RTL（`coral-rvv-sim`）。各模块职责如下：

| 文件 | 负责什么 |
| --- | --- |
| [driver.py](../../examples/ch04/driver.py) | 建立会话，验证真正的 ELF，按逻辑坐标生成每个 program 的 frame。 |
| [runtime_abi.py](../../examples/ch04/runtime_abi.py) · [entry_codegen.py](../../examples/ch04/entry_codegen.py) | 地址与生命周期、宿主 slot、v2/v3 C wrapper 的参数还原。 |
| [rtl_transport.py](../../examples/ch04/rtl_transport.py) · [device/task_abi.h](../../examples/ch04/device/task_abi.h) | 直接运行 2.5 唯一裸机 ELF 在真实 Coral 单核 RTL（`coral-rvv-sim`）上回读 DTCM 与 `core_cycles`，沿用 [3.3 节](../ch03-block-mask/03-sequential-multi-program.md) 的 core0 串行 Grid 语义。 |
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

用下方整份代码替换 `third_party/coral/backend/driver.py`。保留上一节的 `runtime_elf.py` 和 [3.3 的 `grid.py`](../ch03-block-mask/03-sequential-multi-program.md)，随后在 4.2 写好 `abi.py` 和 `runtime_abi.py`。这三个依赖齐全后再导入 driver。

`CoralUtils.load_binary()` 解码真实 Coral ELF。`CoralLauncher` 校验设备 buffer，按 x 变化最快的顺序执行每个逻辑 program。每次都把 `core_id` 写成 0。普通模式调用设备适配器的 `load_core0()`，QEMU 验证模式由 4.3 生成配套 ELF，再由本节的传输类运行。

```python
"""Single synchronous core0 driver for the chapter reference."""
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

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

## 5. 写入 Coral RTL 单核传输：`backend/rtl_transport.py`

创建 `third_party/coral/backend/rtl_transport.py`（教程参考版见 [examples/ch04/rtl_transport.py](../../examples/ch04/rtl_transport.py)）。

与 2.6 / 3.2 / 3.3 完全一致，`Core0RtlTransport` **直接运行 2.5 产出的唯一静态 RV32 裸机 ELF**（不维护第二套 `linux_start.S`/`linux_link.ld`）：
- 将 20 KiB DTCM `[0x00012000, 0x00017000)` 暴露给 `Core0Session` 分配输入/输出缓冲（严格避开 `0x10000` 的 ABI 帧、`0x10100` 的 `.data/.bss` 以及顶部 4 KiB 栈 `[0x17000, 0x18000)`）；
- 将 `done_addr` 设在 `0x00010080`（同时兼容 68B ABI v2 与 128B ABI v3 帧，零重叠）；
- 每次 `run_core0()` 把 ABI 帧与 DTCM 缓冲作为两个 `PT_LOAD` 段追加到裸机 ELF，调用 `coral-rvv-sim --dump_memory` 执行并读回 `done == 1`、最新 DTCM 数据以及真实硬件 `core_cycles`（直接对接 `CoralDriver.get_benchmarker()` / `@triton.autotune`）。

```python
"""Single-core Coral RTL transport for CoralDriver (reuses 2.5 bare-metal ELF directly)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .abi import unpack_frame

ABI_FRAME = 0x00010000
DONE = 0x00010080       # Sits after both ABI v2 (68B) and ABI v3 (128B) inside [0x10000, 0x10100)
DTCM_IO_BASE = 0x00012000
DTCM_IO_SIZE = 0x5000   # 20 KiB [0x12000, 0x17000), strictly below the 4 KiB stack [0x17000, 0x18000)


def _default_rtl_sim() -> Path:
    env_sim = os.environ.get("CORAL_RTL_SIM")
    if env_sim:
        sim = Path(env_sim).resolve()
    else:
        workspace = Path(os.environ.get("CORAL_WORKSPACE", str(Path.home() / "work/coral")))
        sim = (workspace / "coralnpu/out/coral-sim/bin/coral-rvv-sim").resolve()
    if not sim.is_file() or not os.access(sim, os.X_OK):
        raise FileNotFoundError(
            f"Coral RTL simulator not found: {sim} "
            "(run `bash ./build-sim.sh --target rtl` in coralnpu or set CORAL_RTL_SIM)"
        )
    return sim


def _patch_elf_with_segments(base_elf: bytes, segments: list[tuple[int, bytes]]) -> bytes:
    """Append PT_LOAD RW segments onto 2.5's bare-metal ELF without touching start.S or link.ld."""
    (e_ident, _e_type, _e_machine, _e_version, _e_entry, e_phoff, _e_shoff,
     _e_flags, _e_ehsize, e_phentsize, e_phnum, *_rest) = struct.unpack_from(
        "<16sHHIIIIIHHHHHH", base_elf, 0
    )
    if e_ident[:6] != b"\x7fELF\x01\x01" or e_phentsize != 32:
        raise ValueError("expected little-endian ELF32")

    phdrs = [base_elf[e_phoff + i * 32 : e_phoff + (i + 1) * 32] for i in range(e_phnum)]
    out = bytearray(base_elf)
    new_phdrs = []
    for vaddr, payload in segments:
        if not payload:
            continue
        while len(out) % 4:
            out.append(0)
        offset = len(out)
        out.extend(payload)
        new_phdrs.append(
            struct.pack("<8I", 1, offset, vaddr, vaddr, len(payload), len(payload), 6, 4)
        )
    while len(out) % 4:
        out.append(0)
    new_phoff = len(out)
    for ph in phdrs:
        out.extend(ph)
    for ph in new_phdrs:
        out.extend(ph)
    struct.pack_into("<I", out, 28, new_phoff)
    struct.pack_into("<H", out, 44, e_phnum + len(new_phdrs))
    return bytes(out)


def _read_from_dump(dump_path: Path, addr: int, size: int) -> bytes:
    raw = dump_path.read_bytes()
    blocks: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(raw):
        base, sz = struct.unpack_from("<QI", raw, pos)
        pos += 12
        blocks.append((base, raw[pos : pos + sz]))
        pos += sz
    out = bytearray()
    while len(out) < size:
        cur = addr + len(out)
        for base, data in blocks:
            if base <= cur < base + len(data):
                off = cur - base
                out.extend(data[off : off + size - len(out)])
                break
        else:
            raise KeyError(f"address 0x{cur:08x} missing from RTL DTCM dump")
    return bytes(out)


class Core0RtlTransport:
    """Runs 2.5/4.x bare-metal Coral ELF directly on coral-rvv-sim (single-core Verilator RTL)."""

    def __init__(self, sim_path: str | Path | None = None, cycles: int = 500_000):
        self.sim = Path(sim_path).resolve() if sim_path else _default_rtl_sim()
        self.cycles = cycles
        self.free_windows = [(DTCM_IO_BASE, DTCM_IO_BASE + DTCM_IO_SIZE)]
        self.done_addr = DONE
        self.memory = bytearray(DTCM_IO_SIZE)
        self.launches: list[dict] = []
        self.loaded_elf: bytes | None = None
        self._last_cycles = 0

    def online(self) -> bool:
        return self.sim.is_file()

    def last_cycles(self) -> int:
        return self._last_cycles

    @staticmethod
    def _region(address: int, size: int) -> slice:
        if size < 0 or not DTCM_IO_BASE <= address <= DTCM_IO_BASE + DTCM_IO_SIZE - size:
            raise ValueError(f"address 0x{address:x} (+{size}) outside DTCM buffer window")
        start = address - DTCM_IO_BASE
        return slice(start, start + size)

    def write(self, address: int, payload: bytes) -> None:
        self.memory[self._region(address, len(payload))] = payload

    def read(self, address: int, size: int) -> bytes:
        return bytes(self.memory[self._region(address, size)])

    def load_elf(self, elf: bytes) -> None:
        self.loaded_elf = elf

    def load_core0(self, segments) -> None:
        raise ValueError("Core0RtlTransport expects load_elf(elf) with the bare-metal Coral ELF")

    def run_core0(self, entry: int, frame: bytes) -> None:
        args = unpack_frame(frame)
        if entry != 0 or args["core_id"] != 0 or args["done"] != self.done_addr:
            raise ValueError("unexpected core0 entry / completion address")
        if self.loaded_elf is None:
            raise ValueError("no Coral ELF has been loaded")
        if len(frame) > (DONE - ABI_FRAME):
            raise ValueError("ABI frame exceeds [0x10000, 0x10080)")

        frame_seg = bytearray(0x100)
        frame_seg[0 : len(frame)] = frame
        struct.pack_into("<I", frame_seg, DONE - ABI_FRAME, 0)

        patched = _patch_elf_with_segments(
            self.loaded_elf,
            [(ABI_FRAME, bytes(frame_seg)), (DTCM_IO_BASE, bytes(self.memory))],
        )
        with TemporaryDirectory(prefix="coral-core0-rtl-") as directory:
            work = Path(directory)
            elf_path = work / "core0.elf"
            dump_path = work / "memory.bin"
            elf_path.write_bytes(patched)
            proc = subprocess.run(
                [str(self.sim), str(elf_path), f"--cycles={self.cycles}",
                 f"--dump_memory={dump_path}"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            combined = proc.stdout + "\n" + proc.stderr
            records = [
                json.loads(line[len("CORAL_SIM_RESULT "):])
                for line in combined.splitlines()
                if line.startswith("CORAL_SIM_RESULT ")
            ]
            if proc.returncode != 0 or len(records) != 1:
                raise RuntimeError(f"Coral RTL run failed (rc={proc.returncode}):\n{combined[-600:]}")
            rec = records[0]
            if rec.get("status") != "PASS" or not rec.get("halted") or rec.get("fault"):
                raise RuntimeError(f"Coral RTL did not halt cleanly: {rec}")
            done_bytes = _read_from_dump(dump_path, DONE, 4)
            if done_bytes != b"\x01\x00\x00\x00":
                raise RuntimeError("Coral RTL kernel did not set done=1")
            self.memory[:] = _read_from_dump(dump_path, DTCM_IO_BASE, DTCM_IO_SIZE)
            self._last_cycles = int(rec["core_cycles"])
            self.launches.append(args)
```
