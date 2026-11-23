"""S9 case definitions."""

import copy

from .inputs import SENTINEL, buffer, step


def add_cases(add):
    floats = [-2.0, -0.5, 0.0, 0.5, 2.0]
    for kernel, dtype, feature in (("fp32_add", "f32", "fp32"), ("bf16_widen", "bf16", "bf16")):
        constants = {"BLOCK": 16, **({"DELTA": 0.5} if kernel == "fp32_add" else {})}
        add("S9." + feature, "S9", [step(kernel, {"X": buffer(dtype, floats),
            "Y": buffer("f32", [float(SENTINEL)] * 5)}, {"N": 5}, constants,
            expected={"Y": [x + 0.5 for x in floats]})], features=(feature,), optional=True,
            tolerance={"rtol": 1e-6, "atol": 1e-6}, capability=feature + ".basic.aot", requires_stage="S5", required_from="S9")
    special = [0x00000000, 0x80000000, 0x7f800000, 0xff800000,
               0x7fc12345, 0x00000001, 0x80000001]
    expected_bits = special.copy()
    expected_bits[4] = {"class": "nan"}
    add("S9.fp32-ieee-add", "S9", [step("fp32_add",
        {"X": buffer("f32", special, encoding="ieee_bits"),
         "Y": buffer("f32", [0x7f7fffff] * len(special), encoding="ieee_bits")},
        {"N": len(special)}, {"BLOCK": 16, "DELTA": -0.0},
        expected={"Y": expected_bits})], features=("fp32",))

    tensor = [row * 23 - col * 7 for row in range(4) for col in range(8)]
    for axis, ir, ic in ((0, 2, 8), (1, 4, 4)):
        extent = (4, 8)[axis]
        indices = [(row * 3 + col * 5 + 1) % extent for row in range(ir) for col in range(ic)]
        source_coordinates = [(index, col) if axis == 0 else (row, index)
                              for (row, col), index in zip(
                                  ((r, c) for r in range(ir) for c in range(ic)), indices)]
        output = [tensor[8 * row + col] for row, col in source_coordinates]
        gather = step("tensor_gather_i32",
                      {"X": buffer("i32", tensor), "Index": buffer("i32", indices),
                       "Y": buffer("i32", [SENTINEL] * (ir * ic))},
                      constants={"ROWS": 4, "COLS": 8, "INDEX_ROWS": ir, "INDEX_COLS": ic, "AXIS": axis},
                      expected={"Y": output})
        add(f"S9.tensor-gather.axis{axis}", "S9", [gather])
    bad_axis = copy.deepcopy(gather)
    bad_axis["constants"]["AXIS"] = 2
    add("S9.tensor-gather.bad-axis", "S9", [bad_axis], error="NC_UNSUPPORTED_SHAPE")

    data = [17, -8, 5, 11, -2, 42]
    indices = [4, 0, 5, 3, 1, 2]
    for scatter in (False, True):
        operation = "scatter" if scatter else "gather"
        expected = [data[indices.index(i)] if scatter else data[indices[i]] for i in range(len(data))]
        add("S9." + operation, "S9", [step("indexed_copy", {"X": buffer("i32", data),
            "Index": buffer("i32", indices), "Y": buffer("i32", [SENTINEL] * len(data))},
            {"N": len(data)}, {"SCATTER": scatter, "BLOCK": 8}, expected={"Y": expected})],
            optional=True, capability=f"{operation}.basic.aot", requires_stage="S5", required_from="S9")
    data = [3, -2, 7, 3, 0, -9, 7, 1]
    add("S9.sort", "S9", [step("sort_i32", {"X": buffer("i32", data),
        "Y": buffer("i32", [SENTINEL] * 8)}, constants={"BLOCK": 8},
        expected={"Y": sorted(data, reverse=True)})],
        optional=True, capability="sort.basic.aot", requires_stage="S5", required_from="S9")
    add("S9.atomic-add", "S9", [step("atomic_add_i32", {"Counter": buffer("i32", [41]),
        "Old": buffer("i32", [SENTINEL])}, {"DELTA": 2}, expected={"Counter": [43], "Old": [41]})],
        optional=True, capability="atomic_add.single_program.aot", requires_stage="S5", required_from="S9")
