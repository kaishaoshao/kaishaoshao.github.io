# 2.6 节：验收 2.5 的 ABI v2 ELF（Coral RTL 仿真）

## 1. 这节课做什么

直接把 [2.5 节](05-runtime-wrapper-and-elf.md) 用 `triton.compile()` 生成的**完整静态 RV32 ELF** 放到 Coral 真实单核 RTL 仿真器（`coral-rvv-sim`）上跑起来，并从 RTL 导出的 DTCM 内存镜像中读回 `done` 完成字与实际计算结果，完成第 2 章的端到端硬件仿真闭环。

本节的核心原则是**零重复造轮子**：
- **完全复用 2.5 在 `triton-coral` 里已经写好的 `start.S`、`link.ld`、`task_abi.h` 与 `entry_codegen.py`**，不重新写启动汇编，不重新写链接脚本，也不手写 C `main()` 重链 `.ll`；
- **只走真实 Coral 单核 Verilator RTL 仿真**，检查硬件 `status == "PASS"`、`fault == false`、`done == 1`、精确数值结果以及真实硬件 `retired_instructions` / `core_cycles`。

| 回归用例 | 来源小节 | 验证目标 | 预期结果 |
| --- | --- | --- | --- |
| `scalar_copy` | 2.2 | 无掩码 `i32` 读写 | 输入 `-37` → 输出 `-37` |
| `scalar_add(DELTA=7)` | 2.3 | `constexpr` 特化与 32 位回绕 | `11 + 7 = 18`；`2147483645 + 7 = -2147483644` |
| `mask_offset_copy_f32` | 2.4 | `tt.addptr` + `mask/other` 防越界 | `cond=0` 传空地址 `0x0` 绝不触发硬件 fault；`cond=1` 写回 `f_out[2]=3.5` 且哨兵不变 |
| `scalar_sum_positive` | 2.4 | 动态 `scf.for` + `scf.if` | 输入 `[-3, 4, -1, 9, 5]` → 输出 `18` |
| `scalar_hypot_f32` | 2.4 | RV32F 浮点运算与 `fsqrt.s` | 输入 `3.0, 4.0` → 输出 `5.0` |

## 2. 为什么 2.5 的 ELF 只需 2 步就能直接在 RTL 上跑通？

在真实多核芯片上，控制核会先将 2.5 生成的 `kernel.elf` 装进 core0 的 ITCM/DTCM，再通过总线把 `NcKernelArgs` 参数帧写进 `0x00010000`、把测试数据写进 DTCM，然后释放复位。

在独立单核 RTL 仿真器 `coral-rvv-sim` 下没有外部控制核，仿真器会直接加载 ELF 里的全部 `PT_LOAD` 段并从 `_start`（`0x00000000`）启动。因此只需满足两点：

1. **停核指令对齐（1 行确认）**：确认你 2.5 节的 `third_party/coral/backend/runtime/start.S` 在 `call kernel_entry` 之后、进入 `1: wfi; j 1b` 之前已包含 Coral 单核 RTL 停机指令 `.word 0x08000073`（`mpause`）：
   ```asm
     call kernel_entry
     .word 0x08000073   /* Coral core_mini_axi RTL 正常停机指令 mpause */
   1:
     wfi
     j 1b
   ```
2. **往 2.5 ELF 追加测试数据 `PT_LOAD` 段（不改代码与链接脚本）**：2.5 的 `link.ld` 已经把 `[0x00010000, 0x00010100)` 留给 `NcKernelArgs`，并把 `[0x00017000, 0x00018000)` 留给 4 KiB 栈。统一传输层 `backend/rtl_transport.py` 把打包好的 `NcKernelArgs`（`0x00010000`、`done` 在 `0x00010080`）与测试输入/输出缓冲（`0x00012000`）作为两个 `PT_LOAD` 段追加到 `compiled.asm["elf"]` 字节流末尾，原封不动执行 2.5 生成的每一条机器码；若传入 `save_elf="/tmp/run.elf"`，还会落盘自包含 ELF，方便直接运行 `coral-sim /tmp/run.elf` 或 `coral-rtl-sim /tmp/run.elf --trace`！

```text
triton.compile(ASTSource(fn, sig)) -> 2.5 原始 ELF（ITCM 0x0 + DATA 0x10100，零修改）
  │
  ▼  rtl_transport.py 追加 DTCM 测试数据段（0x10000 NcKernelArgs/done + 0x12000 I/O）
  │
  ▼  coral-rvv-sim kernel_rtl.elf --cycles=200000 --dump_memory=memory.bin
  │
  ▼  校验 CORAL_SIM_RESULT (status=PASS, halted=true, fault=false)
     + 从 memory.bin 读回 DTCM[0x10080] (done==1) 与 DTCM[0x12000..] 输出值
```

## 3. 一次性构建 Coral 单核 RTL 仿真器

在 `coralnpu` 仓库（`feat/coralnpu-sim` 分支）中只需构建一次 Verilator RTL 仿真器：

```bash
# Ubuntu / WSL 首次构建 Verilator FST 运行库需要系统头文件 lz4.h 与 zlib.h
sudo apt-get update && sudo apt-get install -y liblz4-dev zlib1g-dev

cd "${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu"
bash ./build-sim.sh --target rtl
```

构建完成后会在 `coralnpu/out/coral-sim/bin/` 生成 `coral-rvv-sim`（约 35 MB 的真实 Verilator/SystemC 单核 RTL 可执行文件）。

## 4. 编写统一 RTL 传输层：`third_party/coral/backend/rtl_transport.py`

将下面完整代码保存为 `third_party/coral/backend/rtl_transport.py`（与教程参考版 [examples/ch04/rtl_transport.py](../../examples/ch04/rtl_transport.py) 完全一致）。全书第 2.6、3.2、4.1–4.4、5.6、8.3 节全部复用这一份文件，不需要再写任何重复的仿真或启动脚本。

```python
"""Coral 单核 RTL 统一传输层与 AOT/JIT 执行器（直接复用 2.5 裸机 ELF）。

全书第 2.6、3.2、4.1–4.4、5.6、8.3 节共用这一份模块，零重复启动脚本：
1. `run_abi_v2_elf(...)`：供第 2.6 / 3.2 节 AOT 回归直接调用（不依赖第 4 章的 `abi.py`）；
2. `Core0RtlTransport`：供第 4 章起的 `CoralDriver` 标准 `kernel[grid](...)` JIT 复用，
   同时兼容 68B ABI v2 与 128B ABI v3，并通过 `last_cycles()` 返回真实 RTL `core_cycles`；
3. 支持 `save_elf="/tmp/run.elf"`：随时把带输入数据的自包含 ELF 落盘，方便直接在终端运行
   `coral-sim /tmp/run.elf` 或 `coral-rtl-sim /tmp/run.elf --trace` 单独复现与抓波形。
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

# -----------------------------------------------------------------------------
# Coral core0 DTCM（32 KiB: [0x00010000, 0x00018000)）内存分区约定，与 2.5 link.ld 严格对齐：
#   [0x10000, 0x10080) : ABI 参数帧（128B，兼容 68B ABI v2 与 128B ABI v3）
#   [0x10080, 0x10084) : 完成标志字 done（kernel_entry 写 1，与 ABI 帧零重叠）
#   [0x10100, 0x12000) : 2.5 link.ld 放置的内核 .rodata / .data / .bss（约 7.75 KiB）
#   [0x12000, 0x17000) : 测试/JIT 读写缓冲窗口（20 KiB，供输入/输出数组使用）
#   [0x17000, 0x18000) : 顶部 4 KiB 裸机栈（start.S 初始化 sp = 0x18000，向下增长）
# -----------------------------------------------------------------------------
ABI_FRAME = 0x00010000
DONE = 0x00010080
DTCM_IO_BASE = 0x00012000
DTCM_IO_SIZE = 0x5000


@dataclass(frozen=True)
class RtlRunResult:
    """封装单次 Coral RTL 执行的硬件状态、周期计数与 DTCM 回读镜像。"""

    status: str
    halted: bool
    fault: bool
    done: int
    retired_instructions: int
    core_cycles: int
    memory_blocks: list[tuple[int, bytes]]

    def read_bytes(self, addr: int, size: int) -> bytes:
        return _read_from_blocks(self.memory_blocks, addr, size)

    def read_struct(self, addr: int, fmt: str) -> tuple:
        return struct.unpack(fmt, self.read_bytes(addr, struct.calcsize(fmt)))


def _default_rtl_sim() -> Path:
    """定位 Coral 单核 Verilator RTL 可执行文件（优先读 CORAL_RTL_SIM）。"""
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
    """在不动 2.5 代码段与 link.ld 的前提下，往 ELF32-LE 末尾追加只读/读写 PT_LOAD 段。

    原理：
    1. 读取原始 ELF32 头（52B）与原有 Program Header 表（每项 32B）；
    2. 将每个 `(vaddr, payload)` 4 字节对齐后追加到文件末尾，并构造新的 `PT_LOAD`
       表项（`p_type=1`, `p_flags=PF_R|PF_W=6`, `p_align=4`）；
    3. 把“原 Program Header + 新增 Program Header”整体写到新的文件末尾，最后回填
       ELF 头偏移 28 的 `e_phoff` 与偏移 44 的 `e_phnum`。
    这样 `coral-rvv-sim` 装载 ELF 时会自动把代码写进 ITCM、把 ABI 帧和输入数据写进 DTCM。
    """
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


def _parse_dump(dump_path: Path) -> list[tuple[int, bytes]]:
    """解析 `coral-rvv-sim --dump_memory` 输出的二进制块：重复的 `<QI (base, size) + raw_bytes`。"""
    raw = dump_path.read_bytes()
    blocks: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(raw):
        base, sz = struct.unpack_from("<QI", raw, pos)
        pos += 12
        blocks.append((base, raw[pos : pos + sz]))
        pos += sz
    return blocks


def _read_from_blocks(blocks: list[tuple[int, bytes]], addr: int, size: int) -> bytes:
    """按物理地址从导出的 DTCM 内存块中连续切片读回字节（支持跨 8 KiB bank 边界）。"""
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


def _run_patched_elf(
    patched_elf: bytes,
    *,
    sim: Path,
    cycles: int,
    save_elf: str | Path | None = None,
) -> tuple[dict, list[tuple[int, bytes]]]:
    """执行拼接后的自包含 ELF，校验 RTL 正常停机（mpause）并返回周期记录与内存镜像。"""
    if save_elf is not None:
        # 可选落盘自包含 ELF，方便直接用 `coral-sim` / `coral-rtl-sim --trace` 手动调试。
        dest = Path(save_elf)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(patched_elf)
    with TemporaryDirectory(prefix="coral-core0-rtl-") as directory:
        work = Path(directory)
        elf_path = work / "core0.elf"
        dump_path = work / "memory.bin"
        elf_path.write_bytes(patched_elf)
        proc = subprocess.run(
            [str(sim), str(elf_path), f"--cycles={cycles}", f"--dump_memory={dump_path}"],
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
        return rec, _parse_dump(dump_path)


def run_abi_v2_elf(
    base_elf: bytes,
    *,
    bindings: list[int],
    scalars: list[int] = (),
    io_payload: bytes = b"",
    io_base: int = DTCM_IO_BASE,
    program_id: tuple[int, int, int] = (0, 0, 0),
    num_programs: tuple[int, int, int] = (1, 1, 1),
    cycles: int = 200_000,
    sim: Path | None = None,
    save_elf: str | Path | None = None,
) -> RtlRunResult:
    """第 2.6 / 3.2 节 AOT 便捷入口：为 2.5 裸机 ELF 注入 ABI v2 帧与 DTCM 数据并执行。"""
    if len(bindings) > 3 or len(scalars) > 4:
        raise ValueError("ABI v2 supports at most 3 bindings and 4 scalars")
    if io_base + len(io_payload) > DTCM_IO_BASE + DTCM_IO_SIZE:
        raise ValueError("DTCM I/O payload overlaps reserved 4 KiB stack [0x17000, 0x18000)")

    # 按 2.5 task_abi.h 顺序打包 68 字节 NcKernelArgs，并在 0x10080 清零 done 完成字。
    b = [v & 0xFFFFFFFF for v in bindings] + [0] * (3 - len(bindings))
    s = [v & 0xFFFFFFFF for v in scalars] + [0] * (4 - len(scalars))
    frame_seg = bytearray(0x100)
    struct.pack_into(
        "<17I", frame_seg, 0,
        2, 68,
        program_id[0], program_id[1], program_id[2],
        num_programs[0], num_programs[1], num_programs[2],
        0, DONE, *b, *s,
    )
    struct.pack_into("<I", frame_seg, DONE - ABI_FRAME, 0)

    segments = [(ABI_FRAME, bytes(frame_seg))]
    if io_payload:
        segments.append((io_base, io_payload))
    patched = _patch_elf_with_segments(base_elf, segments)
    rec, blocks = _run_patched_elf(
        patched, sim=sim or _default_rtl_sim(), cycles=cycles, save_elf=save_elf,
    )
    (done_val,) = struct.unpack("<I", _read_from_blocks(blocks, DONE, 4))
    return RtlRunResult(
        status=rec["status"],
        halted=bool(rec["halted"]),
        fault=bool(rec["fault"]),
        done=done_val,
        retired_instructions=int(rec["retired_instructions"]),
        core_cycles=int(rec["core_cycles"]),
        memory_blocks=blocks,
    )


class Core0RtlTransport:
    """第 4 章起的正式单核 RTL 传输层，直接对接 CoralDriver 与 @triton.autotune。"""

    def __init__(
        self,
        sim_path: str | Path | None = None,
        cycles: int = 500_000,
        save_elf: str | Path | None = None,
    ):
        self.sim = Path(sim_path).resolve() if sim_path else _default_rtl_sim()
        self.cycles = cycles
        self.save_elf = save_elf
        # 向 Core0Session 声明可分配的 20 KiB DTCM 窗口与 done 地址。
        self.free_windows = [(DTCM_IO_BASE, DTCM_IO_BASE + DTCM_IO_SIZE)]
        self.done_addr = DONE
        self.memory = bytearray(DTCM_IO_SIZE)
        self.launches: list[dict] = []
        self.loaded_elf: bytes | None = None
        self._last_cycles = 0

    def online(self) -> bool:
        return self.sim.is_file()

    def last_cycles(self) -> int:
        """返回最近一次 launch 的真实硬件 core_cycles，供 CoralDriver.get_benchmarker() 使用。"""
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
        # 延迟导入 abi.py，保证第 2.6 / 3.2 节尚未编写 abi.py 时也能直接导入本模块。
        try:
            from .abi import unpack_frame
        except ImportError:
            from abi import unpack_frame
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
        rec, blocks = _run_patched_elf(
            patched, sim=self.sim, cycles=self.cycles, save_elf=self.save_elf,
        )
        if _read_from_blocks(blocks, DONE, 4) != b"\x01\x00\x00\x00":
            raise RuntimeError("Coral RTL kernel did not set done=1")
        # 把 RTL 执行后的整个 20 KiB DTCM 缓冲同步回宿主镜像，保证跨 program 状态连续。
        self.memory[:] = _read_from_blocks(blocks, DTCM_IO_BASE, DTCM_IO_SIZE)
        self._last_cycles = int(rec["core_cycles"])
        self.launches.append(args)
```

### 关键实现说明

1. **为什么 DTCM 地址这样划分（零冲突 2.5 `link.ld`）**：
   - `[0x10000, 0x10080)`（128 B）放 ABI 参数帧，既装得下 2.5 的 68 B ABI v2 帧，也装得下第 4 章的 128 B ABI v3 帧；
   - `0x10080` 放 4 字节 `done` 完成标志字，紧贴参数帧之后且不侵占 `0x10100` 的 `.data`/`.bss`；
   - `[0x12000, 0x17000)`（20 KiB）作为输入/输出缓冲窗口，严格留在顶部 4 KiB 栈（`[0x17000, 0x18000)`）下方。
2. **`_patch_elf_with_segments()` 为什么不用重新链接**：
   - 只需按 ELF32 标准格式把两段数据追到文件末尾、在文件尾重建 Program Header 表并改写 ELF 头的 `e_phoff`（偏移 28）与 `e_phnum`（偏移 44）。2.5 生成的 ITCM 指令字节与符号地址**一个比特都不改**。
3. **为什么把 `run_abi_v2_elf` 和 `Core0RtlTransport` 放在同一文件**：
   - 2.6 和 3.2 阶段尚未实现第 4 章的 `driver.py` / `abi.py`，调用 `run_abi_v2_elf()` 即可零依赖跑通 AOT RTL 回归；
   - 到第 4 章接入 `CoralDriver` 时，同一份文件里的 `Core0RtlTransport`（延迟导入 `abi.py`）直接顶上，还自带 `last_cycles()` 供 `@triton.autotune` 读取真实硬件周期。
4. **`save_elf` 自包含 ELF 落盘调试**：
   - 传入 `save_elf="/tmp/coral-ch02/scalar_copy_runnable.elf"` 后，即可在终端直接敲 `coral-rtl-sim /tmp/coral-ch02/scalar_copy_runnable.elf --trace` 独立复现与抓硬件波形。

## 5. 编写并运行 2.6 RTL 回归脚本：`third_party/coral/unittest/L02/2-6.py`

在你的 `triton-coral` 仓库中新增 `third_party/coral/unittest/L02/2-6.py`，直接编译 2.2–2.4 的 5 个标量 kernel 并逐个在 `coral-rvv-sim` 上实跑：

```python
import os
import struct

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource

target = GPUTarget("coral", "coral-rv32", 1)


@triton.jit
def scalar_copy(X, Y):
    tl.store(Y, tl.load(X))


@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    tl.store(Y, tl.load(X) + DELTA)


@triton.jit
def mask_offset_copy_f32(X, Y, idx, cond):
    val = tl.load(X + idx, mask=cond, other=0.0)
    tl.store(Y + idx, val, mask=cond)


@triton.jit
def scalar_sum_positive(X, Y, N):
    acc = 0
    for i in range(0, N):
        v = tl.load(X + i)
        if v > 0:
            acc += v
    tl.store(Y, acc)


@triton.jit
def scalar_hypot_f32(X, Y, Out):
    a = tl.load(X)
    b = tl.load(Y)
    tl.store(Out, tl.sqrt(a * a + b * b))


def compile_elf(fn, signature, constexprs=None) -> bytes:
    src = ASTSource(fn, signature, constexprs=constexprs or {})
    return triton.compile(src, target=target).asm["elf"]


# 1. scalar_copy: -37 -> -37
elf_copy = compile_elf(scalar_copy, {"X": "*i32", "Y": "*i32"})
res = run_abi_v2_elf(
    elf_copy,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4],
    io_payload=struct.pack("<ii", -37, 1),
    save_elf="/tmp/coral-ch02/scalar_copy_runnable.elf",  # 可直接用 coral-sim 或 coral-rtl-sim 手动复现
)
(y,) = res.read_struct(IO_BASE_ADDR + 4, "<i")
assert res.done == 1 and y == -37, (res.done, y)
print(f"PASS scalar_copy: y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 2. scalar_add(DELTA=7): 11 + 7 = 18 & 32-bit wrap-around 2147483645 + 7 = -2147483644
elf_add7 = compile_elf(scalar_add, {"X": "*i32", "Y": "*i32"}, {"DELTA": 7})
for x_in, expected in ((11, 18), (2147483645, -2147483644)):
    res = run_abi_v2_elf(
        elf_add7,
        bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4],
        io_payload=struct.pack("<ii", x_in, -999),
    )
    (y,) = res.read_struct(IO_BASE_ADDR + 4, "<i")
    assert res.done == 1 and y == expected, (x_in, res.done, y)
    print(f"PASS scalar_add7({x_in}): y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 3. mask_offset_copy_f32: cond=0 传空地址 0x0 绝不 fault；cond=1 精准写回 f_out[2]
elf_mask = compile_elf(
    mask_offset_copy_f32, {"X": "*fp32", "Y": "*fp32", "idx": "i32", "cond": "i1"}
)
res0 = run_abi_v2_elf(elf_mask, bindings=[0, 0], scalars=[100, 0])
assert res0.done == 1
print(f"PASS mask_offset_copy_f32(cond=0, NULL safe): done={res0.done}, insns={res0.retired_instructions}, cycles={res0.core_cycles}")

res1 = run_abi_v2_elf(
    elf_mask,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 12],
    scalars=[2, 1],
    io_payload=struct.pack("<3f3f", 1.5, 2.5, 3.5, -1.0, -1.0, -1.0),
)
out_f = res1.read_struct(IO_BASE_ADDR + 12, "<3f")
assert res1.done == 1 and out_f == (-1.0, -1.0, 3.5), (res1.done, out_f)
print(f"PASS mask_offset_copy_f32(cond=1): out={out_f}, done={res1.done}, insns={res1.retired_instructions}, cycles={res1.core_cycles}")

# 4. scalar_sum_positive: [-3, 4, -1, 9, 5] -> 18
elf_sum = compile_elf(scalar_sum_positive, {"X": "*i32", "Y": "*i32", "N": "i32"})
res = run_abi_v2_elf(
    elf_sum,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 20],
    scalars=[5],
    io_payload=struct.pack("<5ii", -3, 4, -1, 9, 5, -999),
)
(y,) = res.read_struct(IO_BASE_ADDR + 20, "<i")
assert res.done == 1 and y == 18, (res.done, y)
print(f"PASS scalar_sum_positive: y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 5. scalar_hypot_f32: sqrt(3^2 + 4^2) = 5.0 (真实 RTL RV32F fsqrt.s)
elf_hypot = compile_elf(scalar_hypot_f32, {"X": "*fp32", "Y": "*fp32", "Out": "*fp32"})
res = run_abi_v2_elf(
    elf_hypot,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4, IO_BASE_ADDR + 8],
    io_payload=struct.pack("<3f", 3.0, 4.0, 0.0),
)
(h,) = res.read_struct(IO_BASE_ADDR + 8, "<f")
assert res.done == 1 and abs(h - 5.0) < 1e-6, (res.done, h)
print(f"PASS scalar_hypot_f32 (fsqrt.s): h={h}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")
```

### 运行验收脚本

在 `triton-coral` 根目录执行：

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/2-6.py
```

预期终端依次打印全部 6 条 `PASS`，例如：

```text
PASS scalar_copy: y=-37, done=1, insns=..., cycles=...
PASS scalar_add7(11): y=18, done=1, insns=..., cycles=...
PASS scalar_add7(2147483645): y=-2147483644, done=1, insns=..., cycles=...
PASS mask_offset_copy_f32(cond=0, NULL safe): done=1, insns=..., cycles=...
PASS mask_offset_copy_f32(cond=1): out=(-1.0, -1.0, 3.5), done=1, insns=..., cycles=...
PASS scalar_sum_positive: y=18, done=1, insns=..., cycles=...
PASS scalar_hypot_f32 (fsqrt.s): h=5.0, done=1, insns=..., cycles=...
```

> **为什么 `cond=0` 传 `bindings=[0, 0], scalars=[100, 0]` 能验证 2.4 的掩码安全性？**
> 在 Coral RTL 上，地址 `0x00000000` 位于只读的 ITCM（而不是可写 DTCM），如果 2.4 节的 `StoreLowering` 没有把 `llvm.store` 包进 `scf.if` 分支里，硬件写 `0x0 + 400` 会直接触发非法访存异常（`fault=true`），`run_abi_v2_elf()` 会立刻报错中止。

## 6. 本章收口与后续章节衔接

至此，你已经用纯粹的编译器主线打通了**完整的标量 Triton 语法 → RV32 LLVM IR → 2.5 静态 RV32 ABI v2 ELF → 真实 Coral 单核 RTL 仿真执行与 DTCM 读回**闭环，全程没有引入任何重复的启动代码或链接脚本。

关于原本分散在底层集成中的两部分内容，已按职责归位到更合适的章节：
- **ELF32 `PT_LOAD` 段解析与 `.bss` 清零加载器**：放在 [第 4 章 4.1 节](../ch04-jit-runtime/01-driver-dispatch.md)（`runtime_elf.py`），随 `CoralUtils.load_binary()` 一起实现。
- **多级存储 DMA 与多核队列联调**：放在 [第 10 章](../ch10-single-core-memory/README.md) 与 [第 11 章](../ch11-multicore-rt/README.md)；已有宿主 AOT 打包与整机核验脚本仍保留在 [examples/ch02/check_pack.py](../../examples/ch02/check_pack.py) 与 [examples/ch02/check.py](../../examples/ch02/check.py) 供查阅。（`elf`/`pack`/`core0` 是 2.5 之后的检查点；骨架阶段会因 `make_elf()` 返回占位字节而失败，属预期。）

下一步进入 [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/00-abi-v2-program-context.md)，把单标量扩展到一维规则张量 Block 与三维逻辑 Grid。

---

## 导航

- 上一节：[2.5 节：裸机入口包装、ABI v2 绑定与静态 RV32 ELF](05-runtime-wrapper-and-elf.md)
- 下一章：[第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
