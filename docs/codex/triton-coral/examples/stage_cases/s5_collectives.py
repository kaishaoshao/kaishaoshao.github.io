"""S5 case definitions."""

from .inputs import SENTINEL, buffer, i32, step


def reduction(kernel, n, **extra):
    data = [i % 31 - 15 for i in range(n)]
    block = max(16, 1 << (n - 1).bit_length())
    value = i32(sum(data)) if kernel == "reduce_sum" else max(data)
    opcode = "vredsum.vs" if kernel == "reduce_sum" else "vredmax.vs"
    return step(kernel, {"X": buffer("i32", data), "Y": buffer("i32", [SENTINEL])},
                {"N": n}, {"BLOCK": block}, expected={"Y": [value]},
                instruction_checks={"rvv": [opcode]}, **extra)


def add_cases(add):
    for n in (1, 3, 37, 1000):
        for kernel in ("reduce_sum", "reduce_max"):
            add(f"S5.{kernel}.n{n}", "S5", [reduction(kernel, n)], features=("rvv",))
    for data in ([-5, -2, -2, -7, -3], [-2147483648]):
        add(f"S5.argmax.n{len(data)}", "S5", [step("argmax_i32", {"X": buffer("i32", data),
            "Y": buffer("i32", [SENTINEL])}, {"N": len(data)}, {"BLOCK": 16},
            expected={"Y": [data.index(max(data))]})])
    data = [i % 7 - 2 for i in range(37)]
    add("S5.scan", "S5", [step("prefix_sum", {"X": buffer("i32", data),
        "Y": buffer("i32", [SENTINEL] * 37)}, {"N": 37}, {"BLOCK": 64},
        expected={"Y": [sum(data[:i + 1]) for i in range(37)]})])
