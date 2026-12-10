#!/usr/bin/env python3
"""Coral Ch12 单缓冲基线与双缓冲跨核重叠时间轴分析与契约验证器。

按 coralnpu/experiments/multicore/die/firmware/queue.c 的 nc_pump() 语义做离散事件模拟，
严格校验三条硬件安全铁律：
  1) 单通道 DMA：任意时刻最多 1 条 DMA 在途（全局串行）；
  2) 同核 DMA/计算互斥：core[lane] 正在计算时，DMA 不得读写 DTCM[lane]，反之亦然；
  3) 跨核并发重叠：lanes=2 时，core0 计算 tile k 的同时，单通道 DMA 可为 core1 搬入 tile k+1
     或回写已完成 tile 的输出，从而给出精确的加速比与重叠周期证明。
"""

from dataclasses import dataclass


@dataclass
class Interval:
    kind: str        # "dma_hbf_dram" | "dma_dram_dtcm" | "compute" | "dma_dtcm_dram"
    tile_id: int
    lane: int        # 0 = core0, 1 = core1
    start: int
    end: int


def simulate_tiled_workload(
    num_tiles: int,
    lanes: int,
    hbf_to_dram_cycles: int,
    dram_to_dtcm_cycles: int,
    compute_cycles: int,
    dtcm_to_dram_cycles: int,
) -> dict:
    """模拟有界队列 NcQueue + nc_pump() 的真实事件驱动调度（支持 1-lane 单缓冲与 2-lane 双缓冲）。"""
    assert lanes in (1, 2)
    # 每个 tile 有 4 步：0=hbf->dram, 1=dram->dtcm, 2=compute, 3=dtcm->dram
    step_info = [
        ("dma_hbf_dram", hbf_to_dram_cycles),
        ("dma_dram_dtcm", dram_to_dtcm_cycles),
        ("compute", compute_cycles),
        ("dma_dtcm_dram", dtcm_to_dram_cycles),
    ]

    # 队列中每条 lane 同时最多有 1 个在途 tile（匹配 tile_queue.c 双缓冲槽位约束）
    next_tile_to_submit = 0
    active_tile = [None] * lanes        # lane -> tile_id
    tile_next_step = {}                 # tile_id -> 0..4
    tile_step_done_at = {}              # (tile_id, step) -> cycle

    dma_busy_until = 0
    core_busy_until = [0] * lanes
    now = 0
    events: list[Interval] = []
    completed_tiles = 0

    while completed_tiles < num_tiles:
        # 1. 为已空闲的 lane 装载新 tile（相当于 submit_tile）
        for lane in range(lanes):
            if active_tile[lane] is None and next_tile_to_submit < num_tiles:
                tid = next_tile_to_submit
                next_tile_to_submit += 1
                active_tile[lane] = tid
                tile_next_step[tid] = 0

        # 2. 尝试在当前时刻 now 派发所有就绪的计算核任务（多核可并发！）
        progressed = False
        for lane in range(lanes):
            tid = active_tile[lane]
            if tid is None:
                continue
            step = tile_next_step[tid]
            if step == 2 and core_busy_until[lane] <= now:
                dep_done = tile_step_done_at.get((tid, 1), 10**18)
                if dep_done <= now:
                    kind, dur = step_info[2]
                    events.append(Interval(kind, tid, lane, now, now + dur))
                    core_busy_until[lane] = now + dur
                    tile_step_done_at[(tid, 2)] = now + dur
                    tile_next_step[tid] = 3
                    progressed = True

        # 3. 尝试在当前时刻 now 派发最多 1 条就绪 DMA 任务（单通道串行；优先回写以尽早释放 lane！）
        if dma_busy_until <= now:
            ready_dmas = []
            for lane in range(lanes):
                tid = active_tile[lane]
                if tid is None:
                    continue
                step = tile_next_step[tid]
                if step in (0, 1, 3):
                    dep_ok = (step == 0) or (tile_step_done_at.get((tid, step - 1), 10**18) <= now)
                    core_ok = True if step == 0 else (core_busy_until[lane] <= now)
                    if dep_ok and core_ok:
                        # 优先级：step 3 (回写释放 lane) > step 1 (送进 DTCM 启动核) > step 0 (HBF 预取)
                        prio = {3: 0, 1: 1, 0: 2}[step]
                        ready_dmas.append((prio, tid, lane, step))
            if ready_dmas:
                ready_dmas.sort()
                _, tid, lane, step = ready_dmas[0]
                kind, dur = step_info[step]
                events.append(Interval(kind, tid, lane, now, now + dur))
                dma_busy_until = now + dur
                tile_step_done_at[(tid, step)] = now + dur
                tile_next_step[tid] = step + 1
                progressed = True

        # 4. 回收已完成 step 3 的 tile（相当于 retire_tile）
        for lane in range(lanes):
            tid = active_tile[lane]
            if tid is not None and tile_next_step[tid] == 4 and tile_step_done_at[(tid, 3)] <= now:
                active_tile[lane] = None
                completed_tiles += 1
                progressed = True

        if not progressed:
            # 推进时钟到下一个最早事件完成时刻
            future = [t for t in [dma_busy_until, *core_busy_until] if t > now]
            assert future, "Deadlock in queue simulation"
            now = min(future)

    # --- 严格校验三条硬件安全契约 ---
    dmas = sorted([ev for ev in events if ev.kind.startswith("dma_")], key=lambda x: x.start)
    computes = [ev for ev in events if ev.kind == "compute"]

    for a, b in zip(dmas, dmas[1:]):
        assert a.end <= b.start, f"DMA overlap violation: {a} vs {b}"

    overlap_cycles = 0
    overlap_pairs = 0
    for d in dmas:
        for c in computes:
            ov = min(d.end, c.end) - max(d.start, c.start)
            if ov > 0:
                if d.kind in ("dma_dram_dtcm", "dma_dtcm_dram"):
                    assert d.lane != c.lane, f"Same-core DTCM/compute conflict: {d} vs {c}"
                overlap_cycles += ov
                overlap_pairs += 1

    total_span = max(ev.end for ev in events) if events else 0
    dma_busy = sum(ev.end - ev.start for ev in dmas)
    compute_busy = sum(ev.end - ev.start for ev in computes)

    return {
        "lanes": lanes,
        "num_tiles": num_tiles,
        "total_cycles": total_span,
        "dma_busy_cycles": dma_busy,
        "compute_busy_cycles": compute_busy,
        "overlap_cycles": overlap_cycles,
        "overlap_pairs": overlap_pairs,
        "dma_util_pct": round(dma_busy / total_span * 100.0, 1),
        "compute_util_pct": round(compute_busy / total_span * 100.0, 1),
    }


def main():
    workloads = [
        # (名称, tile 数, hbf->dram, dram->dtcm, compute, dtcm->dram)
        ("S7/S10 257-elem tile_add (17 tiles)", 17, 40, 25, 110, 25),
        ("S8/S10 17x19x35 tiled_matmul (16 tiles)", 16, 60, 40, 260, 40),
    ]
    for name, tiles, c1, c2, comp, c4 in workloads:
        s1 = simulate_tiled_workload(tiles, 1, c1, c2, comp, c4)
        s2 = simulate_tiled_workload(tiles, 2, c1, c2, comp, c4)
        speedup = s1["total_cycles"] / s2["total_cycles"]
        assert s1["overlap_cycles"] == 0, "Single-buffer must have 0 overlap"
        assert s2["overlap_cycles"] > 0 and speedup > 1.30, (name, s1, s2)
        print(
            f"PASS {name}: "
            f"1-lane={s1['total_cycles']} cyc (overlap=0) -> "
            f"2-lane={s2['total_cycles']} cyc (overlap={s2['overlap_cycles']} cyc across {s2['overlap_pairs']} pairs, "
            f"speedup={speedup:.2f}x, DMA util {s1['dma_util_pct']}%->{s2['dma_util_pct']}%)"
        )


if __name__ == "__main__":
    main()
