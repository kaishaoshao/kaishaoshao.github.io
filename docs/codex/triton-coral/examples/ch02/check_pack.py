"""Exercise the Chapter 2 packer against a linked ELF and malformed variants."""

import struct
import sys


def check_pack(repo, elf_path, output):
    sys.path.insert(0, str(repo / "third_party/coral/tools"))
    from pack_aot import PROGRAM_HEADER, decode_elf, pack, sha256

    elf = elf_path.read_bytes()
    manifest = pack(elf_path, output)
    assert manifest["entry"] == 0 and manifest["elf_sha256"] == sha256(elf)
    entry, segments = decode_elf(elf)
    rx_segment = segments[0]
    assert entry == 0 and rx_segment["flags"] == 5
    assert rx_segment["address"] == 0 and rx_segment["memsz"] % 256 == 0
    for segment, record in zip(segments, manifest["segments"], strict=True):
        data = (output / record["image"]).read_bytes()
        assert data == segment["data"] and record["sha256"] == sha256(data)

    def changed(data, offset, form, *values):
        result = bytearray(data)
        struct.pack_into(form, result, offset, *values)
        return result

    phoff = struct.unpack_from("<I", elf, 28)[0]
    phnum = struct.unpack_from("<H", elf, 44)[0]
    offsets = (phoff + index * PROGRAM_HEADER.size for index in range(phnum))
    rx_offset = next(offset for offset in offsets
                     if PROGRAM_HEADER.unpack_from(elf, offset)[0] == 1)
    rx = PROGRAM_HEADER.unpack_from(elf, rx_offset)

    def appended(header):
        at = phoff + phnum * PROGRAM_HEADER.size
        assert at + PROGRAM_HEADER.size <= rx[1]
        return changed(changed(elf, 44, "<H", phnum + 1), at, "<8I", *header)

    invalid = (
        (b"placeholder", "truncated ELF"),
        (elf[:phoff + 4], "program headers"),
        (changed(elf, 24, "<I", 0x10000), "entry outside"),
        (changed(elf, rx_offset + 20, "<I", 0x2004), "outside its Coral memory region"),
        (changed(elf, rx_offset + 4, "<I", len(elf)), "file or memory size"),
        (appended(rx), "overlapping"),
    )
    for broken, diagnostic in invalid:
        try:
            decode_elf(broken)
        except ValueError as error:
            assert diagnostic in str(error), error
        else:
            raise AssertionError(f"missing diagnostic: {diagnostic}")

    # A four-byte file-backed RW segment reserves sixteen bytes in DTCM.
    rw = (1, rx[1], 0x10100, 0x10100, 4, 16, 6, 4)
    _, with_bss = decode_elf(appended(rw))
    assert with_bss[-1]["data"] == elf[rx[1]:rx[1] + 4] + bytes(12)
