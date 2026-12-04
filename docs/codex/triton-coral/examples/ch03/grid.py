"""Visit a validated three-axis Triton Grid on one Coral core."""


def iter_program_ids(grid):
    nx, ny, nz = grid
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                yield x, y, z
