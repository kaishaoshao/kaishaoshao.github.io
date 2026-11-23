"""S6 physical placement cases. Logical coordinates are introduced in S2."""

from .inputs import SENTINEL, buffer, step
from .s8_dot import matmul_i8


def grid_2d(nx, ny):
    output = [x + 100 * y + 10000 * nx + 1000000 * ny for y in range(ny) for x in range(nx)]
    return step("grid_ids", {"Y": buffer("i32", [SENTINEL] * len(output))},
                grid=[nx, ny, 1], expected={"Y": output})


def grid_3d(nx, ny, nz):
    output = [x + 10 * y + 100 * z + 1000 * nz for z in range(nz) for y in range(ny) for x in range(nx)]
    return step("grid_ids_3d", {"Y": buffer("i32", [SENTINEL] * len(output))},
                grid=[nx, ny, nz], expected={"Y": output})


def add_cases(add):
    for cores in (1, 3, 15):
        for nx, ny in ((1, 1), (5, 13)):
            add(f"S6.grid.{nx}x{ny}.mask{cores}", "S6", [grid_2d(nx, ny)],
                cores=cores, features=("schedule",))
    add("S6.grid.3d", "S6", [grid_3d(3, 5, 5)], cores=15, features=("schedule",))

    add("S6.dot.shared.mask15", "S6", [matmul_i8(17, 19, 35)], cores=15,
        features=("zvt", "schedule"), abi_version=3)
