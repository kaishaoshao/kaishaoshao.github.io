"""S9 case definitions."""

import copy
from itertools import accumulate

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


    # Observe the join and the split/cat independently. The last lane is masked.
    left, right = [11, -4, 7], [20, 8, -3]
    n, block = len(left), 4
    pairs = [item for pair in zip([*left, 0], [*right, 0]) for item in pair]
    add("S9.shape.join-cat", "S9", [step("joined_halves_i32", {
        "X": buffer("i32", left + right), "Y": buffer("i32", [SENTINEL] * (4 * block)),
    }, {"N": n}, {"BLOCK": block}, expected={"Y": pairs + [*right, 0, *left, 0]})])

    values = [-10, -14, -3, -8, -9]
    for reverse in (False, True):
        direction = "reverse" if reverse else "forward"
        maxima = list(accumulate(reversed(values) if reverse else values, max))
        if reverse:
            maxima.reverse()
        scan = step("running_max_i32", {
            "X": buffer("i32", values), "Y": buffer("i32", [SENTINEL] * len(values)),
        }, {"N": len(values)}, {"BLOCK": 8, "AXIS": 0, "REVERSE": reverse}, expected={"Y": maxima})
        add(f"S9.scan-max.{direction}", "S9", [scan])
    bad_scan = copy.deepcopy(scan)
    bad_scan["constants"]["AXIS"] = 2
    add("S9.scan-max.bad-axis", "S9", [bad_scan], error="NC_UNSUPPORTED_SHAPE")

    # Unloaded lanes get zero, but must not increase bin zero.
    values = [0, 3, 3, 1, 7]
    bins = 8
    add("S9.histogram.masked", "S9", [step("masked_histogram_i32", {
        "X": buffer("i32", values), "Y": buffer("i32", [SENTINEL] * bins),
    }, {"N": len(values)}, {"BLOCK": 8, "BINS": bins},
        expected={"Y": [values.count(bin_index) for bin_index in range(bins)]})])

    rows, width, stride = 3, 8, 12
    data = [i - 10 for i in range(rows * stride)]
    desc = step("descriptor_tail_i32", {
        "X": buffer("i32", data), "Y": buffer("i32", [SENTINEL] * (2 * width)),
    }, {"N": rows}, {"LAST_STRIDE": 1},
        expected={"Y": data[2 * stride:2 * stride + width] + [0] * width})
    add("S9.descriptor.zero-padding", "S9", [desc])
    bad_desc = copy.deepcopy(desc)
    bad_desc["constants"]["LAST_STRIDE"] = 2
    add("S9.descriptor.bad-stride", "S9", [bad_desc], error="NC_UNSUPPORTED_SHAPE")

    for operation, comparison in (("hit", 41), ("miss", 9)):
        add(f"S9.atomic-cas.{operation}", "S9", [step("atomic_cas_i32", {
            "Counter": buffer("i32", [41]), "Old": buffer("i32", [SENTINEL]),
        }, {"EXPECTED": comparison, "REPLACEMENT": 72},
            expected={"Counter": [72 if comparison == 41 else 41], "Old": [41]})])
