"""Unified single-core Coral RTL runner & Core0RtlTransport (reuses 2.5 bare-metal ELF).

Used across Chapters 2.6, 3.2, 4.1-4.4, 5.6, and 8.3:
- `run_abi_v2_elf(...)`: zero-boilerplate helper for Ch02.6 / Ch03.2 AOT RTL tests
  (does NOT require `abi.py` yet).
- `Core0RtlTransport`: drop-in transport for Ch04+ `CoralDriver` (supports ABI v2 68B
  and ABI v3 128B frames, plus `last_cycles()` for `@triton.autotune`).
- Pass `save_elf="/tmp/run.elf"` to dump a self-contained ELF that you can execute
  directly with `coral-sim /tmp/run.elf` or `coral-rtl-sim /tmp/run.elf --trace`.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

ABI_FRAME = 0x00010000
DONE = 0x00010080       # Sits after both ABI v2 (68B) and ABI v3 (128B) inside [0x10000, 0x10100)
DTCM_IO_BASE = 0x00012000
DTCM_IO_SIZE = 0x5000   # 20 KiB [0x12000, 0x17000), strictly below the 4 KiB stack [0x17000, 0x18000)


@dataclass(frozen=True)
class RtlRunResult:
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


def _parse_dump(dump_path: Path) -> list[tuple[int, bytes]]:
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
    if save_elf is not None:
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
    """Attach ABI v2 frame + DTCM I/O payload to a 2.5 ELF and execute on Coral RTL."""
    if len(bindings) > 3 or len(scalars) > 4:
        raise ValueError("ABI v2 supports at most 3 bindings and 4 scalars")
    if io_base + len(io_payload) > DTCM_IO_BASE + DTCM_IO_SIZE:
        raise ValueError("DTCM I/O payload overlaps reserved 4 KiB stack [0x17000, 0x18000)")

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
    """Runs 2.5/4.x bare-metal Coral ELF directly on coral-rvv-sim (single-core Verilator RTL)."""

    def __init__(
        self,
        sim_path: str | Path | None = None,
        cycles: int = 500_000,
        save_elf: str | Path | None = None,
    ):
        self.sim = Path(sim_path).resolve() if sim_path else _default_rtl_sim()
        self.cycles = cycles
        self.save_elf = save_elf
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
        self.memory[:] = _read_from_blocks(blocks, DTCM_IO_BASE, DTCM_IO_SIZE)
        self._last_cycles = int(rec["core_cycles"])
        self.launches.append(args)
