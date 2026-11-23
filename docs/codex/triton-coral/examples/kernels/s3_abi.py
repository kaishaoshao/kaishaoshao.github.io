"""S3 kernel with six runtime scalar arguments."""

import triton
import triton.language as tl


@triton.jit
def sum_scalars(X, Y, A, B, C, D, E, F):
    tl.store(Y, tl.load(X) + A + B + C + D + E + F)


@triton.jit
def ordered_scalar_slots(A, X, B, C, Y, D, E, F):
    encoded = (((((F * 16 + E) * 16 + D) * 16 + C) * 16 + B) * 16 + A)
    tl.store(Y, tl.load(X) + encoded)
