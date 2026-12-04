import os

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

"""S4 structured addressing, layout changes and control flow."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=("M", "N", "SX", "SY"))
def strided_bias(X, Bias, Y, M, N, SX, SY, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    value = tl.load(X + rows[:, None] * SX + cols[None, :], valid, other=0)
    bias = tl.load(Bias + cols, cols < N, other=0)
    tl.store(Y + rows[:, None] * SY + cols[None, :], value + bias[None, :], valid)


@triton.jit(do_not_specialize=("N", "R", "STRIDE"))
def loop_sum(X, Y, N, R, STRIDE, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.int32)
    pointer = X + cols
    for _ in range(R):
        acc += tl.load(pointer, cols < N, other=0)
        pointer += STRIDE
    tl.store(Y + cols, acc, cols < N)


@triton.jit
def transpose_tile(X, Y):
    offsets = tl.arange(0, 8)
    tile = tl.reshape(tl.load(X + offsets), (2, 4))
    tl.store(Y + offsets, tl.reshape(tl.trans(tile), (8,)))


@triton.jit(do_not_specialize=("R", "FLAG"))
def scalar_while(X, Y, R, FLAG):
    value = tl.load(X)
    index = 0
    while index < R:
        if FLAG:
            value += 2
        else:
            value -= 1
        index += 1
    tl.store(Y, value)

@triton.jit(do_not_specialize=("M", "N", "SX", "SY"))
def invalid_bias_mask(X, Bias, Y, M, N, SX, SY, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    valid = (rows[:, None] < M) & (cols[None, :] >= N)
    value = tl.load(X + rows[:, None] * SX + cols[None, :], valid, other=0)
    bias = tl.load(Bias + cols, cols < N, other=0)
    tl.store(Y + rows[:, None] * SY + cols[None, :], value + bias[None, :], valid)


from triton.backends.coral.driver import activate_coral
from triton.backends.coral.qemu_transport import Core0QemuTransport
from triton.backends.coral.runtime_abi import allocate_i32

transport = Core0QemuTransport()
session = activate_coral(transport)
options = {"use_structured_pipeline": True, "qemu": True}

m, n, sx, sy = 5, 5, 11, 9
x_values = list(range(m * sx))
bias_values = [4, -3, 10, 2, 17]
x = allocate_i32(session, x_values)
bias = allocate_i32(session, bias_values)
y = allocate_i32(session, [-999] * (m * sy))
compiled = strided_bias[(2,)](x, bias, y, m, n, sx, sy, BM=4, BN=8, **options)
assert "linalg.generic" in compiled.asm["structured"]
assert "memref.subview" in compiled.asm["bufferized"]
assert compiled.asm["elf"].startswith(b"\x7fELF")
assert [a["program_id"] for a in transport.launches] == [[0, 0, 0], [1, 0, 0]]
assert y.read_i32() == [
    x_values[row * sx + col] + bias_values[col] if col < n else -999
    for row in range(m) for col in range(sy)
]
before = len(transport.launches)
try:
    strided_bias[(2,)](x, bias, y, m, n, 1000, sy, BM=4, BN=8, **options)
except ValueError as error:
    assert str(error) == "NC_UNSUPPORTED_LAYOUT"
else:
    raise AssertionError("out-of-range stride accepted")
assert len(transport.launches) == before

try:
    invalid_bias_mask[(2,)](x, bias, y, m, n, sx, sy, BM=4, BN=8, **options)
except ValueError as error:
    assert "expected the signed rectangular mask" in str(error), error
else:
    raise AssertionError("wrong TTIR mask accepted")
assert len(transport.launches) == before

src = allocate_i32(session, range(21))
for count in (0, 1, 3):
    out = allocate_i32(session, [-7] * 8)
    compiled = loop_sum[(1,)](src, out, 5, count, 7, BLOCK=8, **options)
    assert "iter_args" in compiled.asm["structured"]
    assert out.read_i32() == [sum(col + row * 7 for row in range(count)) for col in range(5)] + [-7] * 3

src = allocate_i32(session, range(8))
out = allocate_i32(session, [-7] * 8)
compiled = transpose_tile[(1,)](src, out, **options)
assert "linalg.transpose" in compiled.asm["structured"]
assert out.read_i32() == [0, 4, 1, 5, 2, 6, 3, 7]

src = allocate_i32(session, [10])
for flag, expected in ((0, 7), (1, 16)):
    out = allocate_i32(session, [-7])
    compiled = scalar_while[(1,)](src, out, 3, flag, qemu=True)
    assert out.read_i32() == [expected]
print("PASS native structured core0: strided bias, padding, range rejection, recurrence, transpose and while")
