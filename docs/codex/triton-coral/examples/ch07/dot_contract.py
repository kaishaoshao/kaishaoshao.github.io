"""INT8 dot legality for the fixed Coral Zvt target, exposed to codegen."""
import triton.language as tl

MIN_DOT = (16, 16, 32)
HW_STEP = (16, 16, 4)


def min_dot_size(lhs, rhs):
    if lhs.scalar != tl.int8 or rhs.scalar != tl.int8:
        raise ValueError("NC_UNSUPPORTED_DTYPE")
    return MIN_DOT


def verify_tile(m, n, k):
    if (m, n, k) != MIN_DOT:
        raise ValueError("NC_UNSUPPORTED_SHAPE")
