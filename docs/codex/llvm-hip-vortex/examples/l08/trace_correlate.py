#!/usr/bin/env python3
"""Correlate Vortex SimX DEBUG=3 trace PCs with llvm-objdump disassembly (Chapter 8 / L08.2).

Also tracks vx_split / vx_join depth per warp to spot IPDOM stack imbalances immediately.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

SYM_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F ]+?)\s{2,}(.+?)\s*$")
TRACE_PC_RE = re.compile(r"\b(?:PC|pc)=0x([0-9a-fA-F]+)")
TRACE_WID_RE = re.compile(r"\b(?:wid|warp)=(\d+)")
TRACE_TMASK_RE = re.compile(r"\btmask=([01]+|0x[0-9a-fA-F]+)")


def parse_disassembly(dis_path: Path) -> dict[int, tuple[str, str]]:
    """Return {pc: (sym+offset, instruction_text)}."""
    pc_map: dict[int, tuple[str, str]] = {}
    cur_sym = "<unknown>"
    cur_sym_addr = 0
    for line in dis_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m_sym = SYM_RE.match(line)
        if m_sym:
            cur_sym_addr = int(m_sym.group(1), 16)
            cur_sym = m_sym.group(2)
            continue
        m_insn = INSN_RE.match(line)
        if m_insn:
            pc = int(m_insn.group(1), 16)
            insn = re.sub(r"\s+", " ", m_insn.group(3).strip())
            off = pc - cur_sym_addr
            pc_map[pc] = (f"<{cur_sym}+0x{off:x}>", insn)
    return pc_map


def correlate(
    dis_path: Path, trace_path: Path, stage_filter: str, max_lines: int
) -> int:
    pc_map = parse_disassembly(dis_path)
    if not pc_map:
        print(f"WARN: no instructions parsed from {dis_path}", file=sys.stderr)

    ipdom_depth: dict[str, int] = defaultdict(int)
    bar_hits: dict[str, int] = defaultdict(int)
    shown = 0

    for raw in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if stage_filter and stage_filter not in raw:
            continue
        m_pc = TRACE_PC_RE.search(raw)
        if not m_pc:
            continue
        pc = int(m_pc.group(1), 16)
        m_wid = TRACE_WID_RE.search(raw)
        wid = m_wid.group(1) if m_wid else "?"
        m_tm = TRACE_TMASK_RE.search(raw)
        tmask = m_tm.group(1) if m_tm else "?"

        sym_off, insn = pc_map.get(pc, ("<unmapped>", "<unknown>"))
        note = ""
        if insn.startswith("vx_split"):
            ipdom_depth[wid] += 1
            note = f"  [IPDOM depth -> {ipdom_depth[wid]}]"
        elif insn.startswith("vx_join"):
            ipdom_depth[wid] -= 1
            note = f"  [IPDOM depth -> {ipdom_depth[wid]}]"
            if ipdom_depth[wid] < 0:
                note += " !! UNDERFLOW !!"
        elif insn.startswith("vx_bar"):
            bar_hits[wid] += 1
            note = f"  [BARRIER hit #{bar_hits[wid]}]"

        if max_lines <= 0 or shown < max_lines:
            print(
                f"wid={wid:<2} pc=0x{pc:x} tmask={tmask:<6} | "
                f"{sym_off:<36} {insn}{note}"
            )
            shown += 1

    print("\n=== Summary ===")
    for wid in sorted(ipdom_depth):
        d = ipdom_depth[wid]
        status = "OK" if d == 0 else f"IMBALANCED (depth={d})"
        print(f"warp {wid}: final IPDOM depth = {d} [{status}], barriers = {bar_hits[wid]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dis", type=Path, required=True, help="llvm-objdump -d output file")
    ap.add_argument("--trace", type=Path, required=True, help="SimX DEBUG=3 trace log")
    ap.add_argument(
        "--stage",
        default="pipeline commit",
        help="Substring filter on trace lines (default: 'pipeline commit'; pass '' for all)",
    )
    ap.add_argument(
        "--max-lines",
        type=int,
        default=200,
        help="Maximum correlated lines to print (0 = unlimited)",
    )
    args = ap.parse_args()
    return correlate(args.dis, args.trace, args.stage, args.max_lines)


if __name__ == "__main__":
    raise SystemExit(main())
