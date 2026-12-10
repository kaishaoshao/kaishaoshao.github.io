#!/usr/bin/env python3
"""Standalone Ch10 core0 tiered-memory DMA plan & fault-injection verifier (host-safe)."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import Model
from plan import HBF, build_plan, row_spans, validate


def main() -> None:
    # 1. Verify 257-element tail block plan: 17 tiles x 4 ops = 68 tasks, last tile = 4B tail
    tasks = build_plan(n=257, block=16)
    validate(tasks)
    assert len(tasks) == 68, f"expected 68 tasks, got {len(tasks)}"
    assert tasks[-1].source.size == 4 and tasks[-1].target.size == 4
    assert all(t.pid < 17 for t in tasks)
    assert all(t.source.owner == 0 for t in tasks if t.source.region == "dtcm")

    # 2. Verify 2D strided row_spans
    spans = row_spans(0x60010000, rows=3, columns=5, row_stride=8)
    assert len(spans) == 3 and all(size == 20 for _, size in spans)
    assert spans[1][0] - spans[0][0] == 32

    # 3. Verify normal execution on Model (HBF -> DRAM -> DTCM0 -> add7 -> DRAM)
    m = Model()
    inp = list(range(257))
    m.put(HBF, struct.pack("<257i", *inp))
    ev1 = m.execute(tasks, delta=7)
    got = m.output(ev1, 257)
    assert got == [v + 7 for v in inp], "tiered add7 output mismatch"

    # 4. Verify partial DMA fault stops execution, invalidates old handles, and clean reset recovers
    m2 = Model()
    m2.put(HBF, struct.pack("<257i", *inp))
    try:
        m2.execute(tasks, delta=7, fault=(2, 16))
        raise AssertionError("expected NC_DMA_ERROR on fault injection")
    except RuntimeError as exc:
        assert "NC_DMA_ERROR" in str(exc)
    old_gen = m2.generation
    m2.reset()
    assert m2.generation == old_gen + 1
    try:
        m2.output(ev1, 257)
        raise AssertionError("expected NC_STALE for old generation handle")
    except ValueError as exc:
        assert "NC_STALE" in str(exc)
    m2.put(HBF, struct.pack("<257i", *inp))
    ev2 = m2.execute(tasks, delta=7)
    assert m2.output(ev2, 257) == [v + 7 for v in inp]

    print("PASS ch10 DMA model: 68 tasks (257 elems, 4B tail), 2D strided row_spans, "
          "partial-fault NC_DMA_ERROR, NC_STALE & reset recovery")


if __name__ == "__main__":
    main()
