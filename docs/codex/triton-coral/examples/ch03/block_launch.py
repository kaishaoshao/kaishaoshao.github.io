"""Preflight for Chapter 3's contiguous, pointwise i32 vector_add."""


def validate_block(block):
    # This exercise uses the two specializations verified by its tests.
    if type(block) is not int or block not in (16, 64):
        raise ValueError("NC_UNSUPPORTED_SHAPE")
    return block


def checked_span(buffer, byte_count):
    address, capacity = buffer
    if (type(address) is not int or type(capacity) is not int or capacity < byte_count
            or not 0 <= address < 2**32 or address % 4 or address + byte_count > 2**32
            or (byte_count and address == 0)):
        raise ValueError("NC_BUFFER_RANGE")
    return address, address + byte_count


def validate_vector_add_launch(n, block, x, y, z):
    """Return a core0 Grid for three (device address, capacity in bytes) buffers."""
    block = validate_block(block)
    if type(n) is not int or not 0 <= n < 2**31:
        raise ValueError("NC_UNSUPPORTED_SHAPE")
    nx = max(1, (n + block - 1) // block)
    if nx * block - 1 >= 2**31:
        raise ValueError("NC_UNSUPPORTED_SHAPE")

    # For these kernels, lane i reads/writes exactly element i.
    reads = (checked_span(x, 4 * n), checked_span(y, 4 * n))
    target = checked_span(z, 4 * n)
    for source in reads:
        if source != target and max(source[0], target[0]) < min(source[1], target[1]):
            raise ValueError("NC_PARTIAL_ALIAS")
    return nx, 1, 1
