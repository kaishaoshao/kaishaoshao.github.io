"""Chapter 2 kernels that are outside each lesson's lowering subset."""

import triton
import triton.language as tl


@triton.jit
def masked_load(X, Y, ENABLED):
    value = tl.load(X, mask=ENABLED)
    tl.store(Y, value)


@triton.jit
def masked_store(X, Y, ENABLED):
    value = tl.load(X)
    tl.store(Y, value, mask=ENABLED)


@triton.jit
def scalar_sub(X, Y):
    tl.store(Y, tl.load(X) - tl.load(Y))
