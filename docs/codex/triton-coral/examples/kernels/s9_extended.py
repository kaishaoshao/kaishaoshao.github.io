"""S9 dtype, irregular memory and operation coverage."""

import triton
import triton.language as tl


@triton.jit
def fp32_add(X, Y, N, DELTA: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, value + DELTA, offsets < N)


@triton.jit
def bf16_widen(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    value = tl.load(X + offsets, offsets < N, other=0).to(tl.float32)
    tl.store(Y + offsets, value + 0.5, offsets < N)


@triton.jit
def indexed_copy(X, Index, Y, N, SCATTER: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    index = tl.load(Index + offsets, mask=mask, other=0)
    if SCATTER:
        value = tl.load(X + offsets, mask=mask, other=0)
        tl.store(Y + index, value, mask=mask)
    else:
        value = tl.load(X + index, mask=mask, other=0)
        tl.store(Y + offsets, value, mask=mask)


@triton.jit
def tensor_gather_i32(X, Index, Y, ROWS: tl.constexpr, COLS: tl.constexpr,
                      INDEX_ROWS: tl.constexpr, INDEX_COLS: tl.constexpr, AXIS: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    source = tl.load(X + rows[:, None] * COLS + cols[None, :])
    index_rows = tl.arange(0, INDEX_ROWS)
    index_cols = tl.arange(0, INDEX_COLS)
    offsets = index_rows[:, None] * INDEX_COLS + index_cols[None, :]
    indices = tl.load(Index + offsets)
    tl.store(Y + offsets, tl.gather(source, indices, axis=AXIS))


@triton.jit
def sort_i32(X, Y, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + offsets)
    tl.store(Y + offsets, tl.sort(values, descending=True))


@triton.jit
def atomic_add_i32(Counter, Old, DELTA):
    old = tl.atomic_add(Counter, DELTA, sem="relaxed", scope="gpu")
    tl.store(Old, old)


@triton.jit
def _join_lanes(left, right):
    return tl.join(left, right)


@triton.jit
def joined_halves_i32(X, Y, N, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    left = tl.load(X + lane, lane < N, other=0)
    right = tl.load(X + N + lane, lane < N, other=0)
    joined = _join_lanes(left, right)
    left, right = tl.split(joined)
    offsets = tl.arange(0, 2 * BLOCK)
    tl.store(Y + offsets, tl.reshape(joined, (2 * BLOCK,)))
    tl.store(Y + 2 * BLOCK + offsets, tl.cat(right, left))


@triton.jit
def _combine_max(left, right):
    return tl.maximum(left, right)


@triton.jit
def running_max_i32(X, Y, N, BLOCK: tl.constexpr, AXIS: tl.constexpr, REVERSE: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    values = tl.load(X + lane, lane < N, other=-2147483648)
    maxima = tl.associative_scan(values, AXIS, _combine_max, reverse=REVERSE)
    tl.store(Y + lane, maxima, lane < N)


@triton.jit
def masked_histogram_i32(X, Y, N, BLOCK: tl.constexpr, BINS: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    valid = lane < N
    values = tl.load(X + lane, valid, other=0)
    counts = tl.histogram(values, BINS, mask=valid)
    tl.store(Y + tl.arange(0, BINS), counts)


@triton.jit
def descriptor_tail_i32(X, Y, N, LAST_STRIDE: tl.constexpr):
    desc = tl.make_tensor_descriptor(X, [N, 8], [12, LAST_STRIDE], [2, 8], padding_option="zero")
    tile = desc.load([2, 0])
    rows = tl.arange(0, 2)
    cols = tl.arange(0, 8)
    tl.store(Y + rows[:, None] * 8 + cols[None, :], tile)


@triton.jit
def atomic_cas_i32(Counter, Old, EXPECTED, REPLACEMENT):
    old = tl.atomic_cas(Counter, EXPECTED, REPLACEMENT, sem="acq_rel", scope="cta")
    tl.debug_barrier()
    tl.store(Old, old)
