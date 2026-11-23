"""Collect all stage cases and their standard-JIT mirrors."""

import argparse
import copy
import json

from stage_cases import (
    s0_frontend,
    s1_scalar,
    s2_block,
    s3_jit,
    s4_structured,
    s5_collectives,
    s6_grid,
    s7_storage,
    s8_dot,
    s9_extended,
    s10_tiered,
)

STAGES = {
    "S0": s0_frontend,
    "S1": s1_scalar,
    "S2": s2_block,
    "S3": s3_jit,
    "S4": s4_structured,
    "S5": s5_collectives,
    "S8": s8_dot,
    "S9": s9_extended,
    "S7": s7_storage,
    "S6": s6_grid,
    "S10": s10_tiered,
}
STAGE_ORDER = tuple(STAGES)


def stage_reached(stage, prerequisite):
    return STAGE_ORDER.index(stage) >= STAGE_ORDER.index(prerequisite)


def coverage_case_ids(row):
    """The coverage table lists executable case IDs separated by 、."""
    return [part for part in row[4].split("、") if part.startswith("S") and "." in part]


def cases():
    result = []

    def add(id, stage, steps, *, mode="aot", cores=1, features=(), error=None, **extra):
        result.append({"id": id, "stage": stage, "mode": mode, "core_mask": cores,
                       "features": list(features), "steps": steps, "error": error, **extra})

    for module in STAGES.values():
        module.add_cases(add)

    # Preserve original case IDs. JIT mirrors are explicit cases with their own mode and earliest stage.
    for original in list(result):
        if original["mode"] != "aot" or original["error"]:
            continue
        mirror = copy.deepcopy(original)
        mirror["id"] += ".jit"; mirror["mode"] = "jit"
        if not stage_reached(original["stage"], "S3"):
            mirror["stage"] = "S3"
        if mirror.get("optional"):
            mirror["capability"] = mirror["capability"].removesuffix(".aot") + ".jit"
        result.append(mirror)
    return result


def inventory():
    all_cases = cases()
    return [{"stage": stage, "case_ids": [c["id"] for c in all_cases if c["stage"] == stage],
             "kernels": sorted({s["kernel"] for c in all_cases if c["stage"] == stage for s in c["steps"]})}
            for stage in STAGE_ORDER]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    print(json.dumps(inventory() if args.inventory else cases(), ensure_ascii=False, indent=2))
