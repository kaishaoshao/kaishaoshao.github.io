"""Conservative arena layout for simultaneously live scratch buffers."""

def reserve_static_scratch(requests, budget):
    # requests 按分配顺序保存 (byte_count, alignment)。此版按全体同时存活估算。
    cursor = 0
    offsets = []
    for size, alignment in requests:
        if size < 0 or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("invalid scratch size or alignment")
        start = (cursor + alignment - 1) & -alignment
        if start + size > budget:
            raise ValueError("NC_DTCM_CAPACITY")
        offsets.append(start)
        cursor = start + size
    return offsets
