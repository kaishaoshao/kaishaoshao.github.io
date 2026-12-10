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
