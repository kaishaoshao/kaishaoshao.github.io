"""S8 single-core matrix cases using shared SRAM and local scratch."""

from .inputs import SENTINEL, buffer, step
from .s5_collectives import reduction


def matmul_i8(m, n, k, region="shared", **extra):
    sa, sb, sc = k + 5, n + 5, n + 3
    a = [(r * 3 + c) % 17 - 8 for r in range(m) for c in range(sa)]
    b = [(r - 2 * c) % 13 - 6 for r in range(k) for c in range(sb)]
    output = [SENTINEL] * (m * sc)
    for r in range(m):
        for c in range(n):
            output[r * sc + c] = sum(a[r * sa + t] * b[t * sb + c] for t in range(k))
    return step("matmul_i8",
                {"A": buffer("i8", a, region), "B": buffer("i8", b, region),
                 "C": buffer("i32", [SENTINEL] * (m * sc), region)},
                {"M": m, "N": n, "K": k, "SA": sa, "SB": sb, "SC": sc},
                {"BM": 16, "BN": 16, "BK": 32}, [(m + 15) // 16, (n + 15) // 16, 1],
                {"C": output}, instruction_checks={"zvt": ["vtmms.tvv"]}, **extra)

def add_cases(add):
    for m, n, k in ((16, 16, 32), (17, 19, 35)):
        add(f"S8.dot.{m}x{n}x{k}.mask1", "S8", [matmul_i8(m, n, k)],
            features=("zvt",), abi_version=3)
    add("S8.reject-v2", "S8", [matmul_i8(17, 19, 35)], abi_version=2,
        error="NC_ABI_CAPACITY")
    invalid_tile = matmul_i8(16, 16, 32)
    invalid_tile["constants"]["BK"] = 16
    add("S8.bad-tile", "S8", [invalid_tile], abi_version=3, error="NC_UNSUPPORTED_SHAPE")
    first = reduction("reduce_sum", 37, step_features=["rvv"])
    last = reduction("reduce_sum", 19, step_features=["rvv"])
    matrix = matmul_i8(17, 19, 35, step_features=["zvt"])
    add("S8.state-reload", "S8", [first, matrix, last], abi_version=3, same_session=True)
