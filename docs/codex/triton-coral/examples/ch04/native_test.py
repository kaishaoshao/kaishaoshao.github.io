import os

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton import knobs
from triton.compiler import ASTSource

from triton.backends.coral.driver import activate_coral
from triton.backends.coral.qemu_transport import Core0QemuTransport
from triton.backends.coral.runtime_abi import DeviceBuffer, allocate_i32


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr, DELTA: tl.constexpr):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ids < N
    a = tl.load(X + ids, mask=valid, other=0)
    b = tl.load(Y + ids, mask=valid, other=0)
    tl.store(Z + ids, a + b + DELTA, mask=valid)


@triton.jit(do_not_specialize=("A", "B", "C", "D", "E", "F"))
def six_scalars(X, Y, A, B, C, D, E, F):
    tl.store(Y, tl.load(X) + A + B + C + D + E + F)


transport = Core0QemuTransport()
session = activate_coral(transport)
x = allocate_i32(session, range(37))
y = allocate_i32(session, [7] * 37)
z = allocate_i32(session, [-999] * 40)
hits = []
knobs.runtime.jit_post_compile_hook = lambda **event: hits.append(event["key"])

for delta in (1, 1, 7):
    before = len(transport.launches)
    kernel = vector_add[(3,)](x, y, z, 37, BLOCK=16, DELTA=delta, qemu=True)
    assert kernel.asm["elf"].startswith(b"\x7fELF")
    assert [a["program_id"] for a in transport.launches[before:]] == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert z.read_i32() == [i + 7 + delta for i in range(37)] + [-999] * 3
assert len(hits) == 2, hits

before = len(transport.launches)
vector_add[(0,)](x, y, z, 37, BLOCK=16, DELTA=7, qemu=True)
assert len(transport.launches) == before
small_in = allocate_i32(session, [12])
small_out = allocate_i32(session, [-1])
six_scalars[(1,)](small_in, small_out, -2, 3, 5, 9, 3, 4, qemu=True)
assert small_out.read_i32() == [34]
assert transport.launches[-1]["version"] == 3
assert len(transport.launches[-1]["scalars"]) == 6
before = len(transport.launches)
try:
    bad = DeviceBuffer(session, x.address, x.length)
    vector_add[(3,)](bad, y, z, 37, BLOCK=16, DELTA=7, qemu=True)
except ValueError as error:
    assert str(error) == "NC_INVALID_BUFFER"
else:
    raise AssertionError("unowned buffer accepted")
assert len(transport.launches) == before

source = ASTSource(six_scalars, {"X": "*i32", "Y": "*i32", **dict.fromkeys("ABCDEF", "i32")})
try:
    triton.compile(source, target=triton.runtime.driver.active.get_current_target(), options={"abi_version": 2})
except ValueError as error:
    assert str(error) == "NC_ABI_CAPACITY"
else:
    raise AssertionError("ABI v2 accepted six runtime scalars")
print("PASS native core0: JIT grid, output guards, cache, zero grid and ABI v3")
