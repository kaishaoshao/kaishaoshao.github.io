#!/usr/bin/env python3
"""Directly execute a 2.5 Triton-compiled ABI v2 ELF on Coral single-core RTL (coral-rvv-sim).

Reuses the exact start.S, entry_codegen.py, kernel.o, and link.ld produced by Chapter 2.5:
- Appends PT_LOAD segments for the ABI v2 frame at 0x00010000 (68B NcKernelArgs + done word
  at 0x00010080) and test I/O buffers at 0x00014000 (inside DTCM [0x10000, 0x17000), below
  the 4 KiB stack at [0x17000, 0x18000)).
- Runs coral-rvv-sim with --dump_memory and reads back done + output buffers from real RTL DTCM.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

ABI_FRAME_ADDR = 0x00010000
DONE_WORD_ADDR = 0x00010080
IO_BASE_ADDR = 0x00014000
IO_LIMIT_ADDR = 0x00017000  # Keep clear of the 4 KiB stack [0x17000, 0x18000)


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
        out = bytearray()
        while len(out) < size:
            cur = addr + len(out)
            for base, data in self.memory_blocks:
                if base <= cur < base + len(data):
                    off = cur - base
                    out.extend(data[off : off + size - len(out)])
                    break
            else:
                raise KeyError(f"Address 0x{cur:08x} not present in RTL DTCM dump")
        return bytes(out)

    def read_struct(self, addr: int, fmt: str) -> tuple:
        return struct.unpack(fmt, self.read_bytes(addr, struct.calcsize(fmt)))


def default_rtl_sim() -> Path:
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


def pack_abi_v2_frame(
    bindings: list[int],
    scalars: list[int],
    *,
    done_addr: int = DONE_WORD_ADDR,
    program_id: tuple[int, int, int] = (0, 0, 0),
    num_programs: tuple[int, int, int] = (1, 1, 1),
    core_id: int = 0,
) -> bytes:
    if len(bindings) > 3 or len(scalars) > 4:
        raise ValueError("ABI v2 supports at most 3 bindings and 4 scalars")
    b = [v & 0xFFFFFFFF for v in bindings] + [0] * (3 - len(bindings))
    s = [v & 0xFFFFFFFF for v in scalars] + [0] * (4 - len(scalars))
    return struct.pack(
        "<17I",
        2, 68,
        program_id[0], program_id[1], program_id[2],
        num_programs[0], num_programs[1], num_programs[2],
        core_id, done_addr,
        *b, *s,
    )


def patch_elf_with_segments(base_elf: bytes, segments: list[tuple[int, bytes]]) -> bytes:
    """Append PT_LOAD RW segments to an ELF32-LE image without touching ITCM/code/link.ld."""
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
        # p_type=PT_LOAD(1), p_flags=PF_R|PF_W(6), p_align=4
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


def parse_memory_dump(dump_path: Path) -> list[tuple[int, bytes]]:
    raw = dump_path.read_bytes()
    blocks: list[tuple[int, bytes]] = []
    pos = 0
    while pos < len(raw):
        base, size = struct.unpack_from("<QI", raw, pos)
        pos += 12
        blocks.append((base, raw[pos : pos + size]))
        pos += size
    return blocks


def run_abi_v2_elf(
    base_elf: bytes,
    *,
    bindings: list[int],
    scalars: list[int] = (),
    io_payload: bytes = b"",
    io_base: int = IO_BASE_ADDR,
    program_id: tuple[int, int, int] = (0, 0, 0),
    num_programs: tuple[int, int, int] = (1, 1, 1),
    cycles: int = 200_000,
    sim: Path | None = None,
) -> RtlRunResult:
    """Attach ABI v2 frame + DTCM I/O payload to a 2.5 ELF and execute on Coral RTL."""
    if io_base + len(io_payload) > IO_LIMIT_ADDR:
        raise ValueError(f"DTCM I/O payload overlaps stack [0x{IO_LIMIT_ADDR:x}, 0x18000)")

    frame_seg = bytearray(0x100)
    frame_seg[0:68] = pack_abi_v2_frame(
        list(bindings), list(scalars),
        program_id=program_id, num_programs=num_programs,
    )
    struct.pack_into("<I", frame_seg, DONE_WORD_ADDR - ABI_FRAME_ADDR, 0)

    segments = [(ABI_FRAME_ADDR, bytes(frame_seg))]
    if io_payload:
        segments.append((io_base, io_payload))

    patched = patch_elf_with_segments(base_elf, segments)
    sim_bin = sim or default_rtl_sim()

    with TemporaryDirectory(prefix="coral-rtl-run-") as tmp:
        work = Path(tmp)
        elf_path = work / "kernel_rtl.elf"
        dump_path = work / "memory.bin"
        elf_path.write_bytes(patched)

        proc = subprocess.run(
            [str(sim_bin), str(elf_path), f"--cycles={cycles}", f"--dump_memory={dump_path}"],
            capture_output=True, text=True, check=False,
        )
        combined = proc.stdout + "\n" + proc.stderr
        records = [
            json.loads(line[len("CORAL_SIM_RESULT "):])
            for line in combined.splitlines()
            if line.startswith("CORAL_SIM_RESULT ")
        ]
        if proc.returncode != 0 or len(records) != 1:
            raise RuntimeError(
                f"Coral RTL simulation failed (rc={proc.returncode}):\n{combined[-800:]}"
            )
        rec = records[0]
        if rec.get("status") != "PASS" or not rec.get("halted") or rec.get("fault"):
            raise RuntimeError(f"Coral RTL did not halt cleanly: {rec}")

        blocks = parse_memory_dump(dump_path)
        result = RtlRunResult(
            status=rec["status"],
            halted=bool(rec["halted"]),
            fault=bool(rec["fault"]),
            done=0,
            retired_instructions=int(rec["retired_instructions"]),
            core_cycles=int(rec["core_cycles"]),
            memory_blocks=blocks,
        )
        (done_val,) = result.read_struct(DONE_WORD_ADDR, "<I")
        return RtlRunResult(
            status=result.status,
            halted=result.halted,
            fault=result.fault,
            done=done_val,
            retired_instructions=result.retired_instructions,
            core_cycles=result.core_cycles,
            memory_blocks=blocks,
        )
