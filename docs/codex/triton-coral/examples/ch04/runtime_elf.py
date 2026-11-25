"""Decode the ch02 Coral ELF load contract before any device write."""
import struct

ELF_HEADER = struct.Struct("<16sHHIIIIIHHHHHH")
PROGRAM_HEADER = struct.Struct("<8I")
REGIONS = {5: (0x00000000, 0x00002000), 6: (0x00010100, 0x00017000)}


def decode_elf(elf):
    if len(elf) < ELF_HEADER.size:
        raise ValueError("truncated ELF header")
    (ident, kind, machine, version, entry, phoff, _, flags,
     ehsize, phentsize, phnum, _, _, _) = ELF_HEADER.unpack_from(elf)
    if (ident[:7] != b"\x7fELF\x01\x01\x01" or kind != 2 or machine != 243
            or version != 1 or flags != 0):
        raise ValueError("expected static little-endian RV32 ELF using ILP32")
    if (ehsize != ELF_HEADER.size or phentsize != PROGRAM_HEADER.size
            or not 1 <= phnum <= 8 or phoff < ehsize
            or phoff + phnum * phentsize > len(elf)):
        raise ValueError("invalid or truncated program headers")

    segments = []
    for i in range(phnum):
        (kind, offset, vaddr, paddr, filesz, memsz, perms, align) = (
            PROGRAM_HEADER.unpack_from(elf, phoff + i * phentsize))
        if kind in (0, 0x70000003):  # PT_NULL and PT_RISCV_ATTRIBUTES are not loaded.
            continue
        if kind != 1 or perms not in REGIONS:
            raise ValueError(f"unsupported program header {i}")
        low, high = REGIONS[perms]
        if vaddr != paddr or not low <= paddr < high or paddr + memsz > high:
            raise ValueError(f"segment {i} outside its Coral memory region")
        if (offset > len(elf) or filesz > memsz or offset + filesz > len(elf)
                or memsz == 0 or (paddr | memsz) & 3):
            raise ValueError(f"invalid segment {i} file or memory size")
        if align > 1 and (align & (align - 1) or (paddr - offset) % align):
            raise ValueError(f"invalid segment {i} alignment")
        data = elf[offset:offset + filesz] + bytes(memsz - filesz)
        segments.append({"address": paddr, "flags": perms, "filesz": filesz,
                         "memsz": memsz, "data": data})

    segments.sort(key=lambda segment: segment["address"])
    for previous, current in zip(segments, segments[1:]):
        if previous["address"] + previous["memsz"] > current["address"]:
            raise ValueError("overlapping PT_LOAD segments")
    if entry & 3 or not any(s["flags"] == 5 and
                            s["address"] <= entry < s["address"] + s["filesz"]
                            for s in segments):
        raise ValueError("entry outside file-backed executable ITCM")
    return entry, segments
