# 2.6 节：从加载段打包 AOT 镜像与装载清单

## 1. 这节课做什么

从真实 ELF 的 `PT_LOAD` 提取 core0 应该收到的字节，按段保存镜像和 manifest。这节对应 `S1-04`。2.7 用同一个解析结果生成控制固件的只读数组，装载器不依赖 ELF 的段名、符号表或 section header。

## 2. 新建 `third_party/coral/tools/pack_aot.py`

ELF 物理地址和虚拟地址都要等于本章的 Coral 局部地址。可执行段可写进 ITCM，读写段可写进 DTCM 的数据区。宿主按小端解析 ELF32，校验文件范围、内存范围和权限，随后把每段补足到 `p_memsz`，确保 BSS 在每次装载时清零。

下面的脚本只接收 [2.5](05-static-elf.md) 生成的静态、软浮点 ABI、RV32IMF ELF。它检查 ELF 的装载契约，目标属性与指令版本在 2.5 用固定 SDK 和反汇编验证。

```python
import argparse
import hashlib
import json
from pathlib import Path
import struct

ELF_HEADER = struct.Struct("<16sHHIIIIIHHHHHH")
PROGRAM_HEADER = struct.Struct("<8I")
REGIONS = {5: (0x00000000, 0x00002000), 6: (0x00010100, 0x00017000)}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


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


def pack(elf_path, output):
    elf = elf_path.read_bytes()
    entry, segments = decode_elf(elf)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"format": 1, "abi": 2, "elf_sha256": sha256(elf),
                "entry": entry, "segments": []}
    for i, segment in enumerate(segments):
        filename = f"segment-{i}.bin"
        data = segment["data"]
        (output / filename).write_bytes(data)
        manifest["segments"].append({
            **{name: segment[name] for name in ("address", "flags", "filesz", "memsz")},
            "image": filename, "sha256": sha256(data),
        })
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("elf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        pack(args.elf, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"AOT pack error: {error}\n")
```

地址上界校验使用 Python 整数，不会将 ELF32 字段相加后的溢出截断回 32 位。零长度段、保留区内的数据段、越界段以及入口指向 BSS 都会被拒绝。所有装载字段先通过解析，再创建输出文件。

### 从一个 PT_LOAD 得到核内镜像

| 字段 | 打包器如何使用 |
| --- | --- |
| `offset`、`filesz` | 定位 ELF 中真实存在的字节。加载器复制 `elf[offset:offset+filesz]`。 |
| `memsz` | 本段在设备上的大小。比 `filesz` 多的部分补零，由此覆盖 BSS。 |
| `paddr`、`vaddr` | 本课要求两者相同，按 `paddr` 写核内地址。控制端再按物理核换算 MMIO 窗口。 |
| `perms`、`entry` | RX 与 RW 分别检查地址范围。只有可执行且文件实际提供的字节可以作为入口。 |

例如测试中的 RW 段 `filesz=4`、`memsz=16`，输出文件含前 4 个 ELF 字节和 12 个零字节。清单保留 ELF 哈希、段地址与段哈希，控制端据此装载并校验。ELF 的头、section 表、符号表不在待写入核内的段镜像中。

## 3. 打包实际产物并验证拒绝路径

执行下面的命令。测试从真实 `copy.elf` 变造坏头和坏段，再添加一个合法的 `RW` 测试段检验零尾；芯片端仍只执行 2.5 的真实产物。

```bash
.venv/bin/python third_party/coral/tools/pack_aot.py \
  "$out/compiled/copy.elf" "$out/packed/copy"
cat "$out/packed/copy/manifest.json"

PYTHONPATH="$PWD/third_party/coral/tools${PYTHONPATH:+:$PYTHONPATH}" \
  .venv/bin/python - "$out/compiled/copy.elf" <<'PY'
from pathlib import Path
import struct
import sys
from pack_aot import decode_elf, ELF_HEADER, PROGRAM_HEADER

elf = Path(sys.argv[1]).read_bytes()
entry, segments = decode_elf(elf)
assert entry == 0 and segments[0]["flags"] == 5
assert segments[0]["address"] == 0 and segments[0]["memsz"] % 256 == 0

def changed(data, offset, form, *values):
    result = bytearray(data)
    struct.pack_into(form, result, offset, *values)
    return result

phoff = struct.unpack_from("<I", elf, 28)[0]
phnum = struct.unpack_from("<H", elf, 44)[0]
rx = next(PROGRAM_HEADER.unpack_from(elf, phoff + i * PROGRAM_HEADER.size)
          for i in range(phnum)
          if PROGRAM_HEADER.unpack_from(elf, phoff + i * PROGRAM_HEADER.size)[0] == 1)
rx_offset = next(phoff + i * PROGRAM_HEADER.size for i in range(phnum)
                 if PROGRAM_HEADER.unpack_from(elf, phoff + i * PROGRAM_HEADER.size) == rx)

def appended(header):
    at = phoff + phnum * PROGRAM_HEADER.size
    assert at + PROGRAM_HEADER.size <= rx[1]
    return changed(changed(elf, 44, "<H", phnum + 1), at, "<8I", *header)

reject = (
    (b"placeholder", "truncated ELF"),
    (elf[:phoff + 4], "program headers"),
    (changed(elf, 24, "<I", 0x10000), "entry outside"),
    (changed(elf, rx_offset + 20, "<I", 0x2004), "outside its Coral memory region"),
    (changed(elf, rx_offset + 4, "<I", len(elf)), "file or memory size"),
    (appended(rx), "overlapping"),
)
for broken, expected in reject:
    try:
        decode_elf(broken)
    except ValueError as error:
        assert expected in str(error), error
    else:
        raise AssertionError(expected)

rw = (1, rx[1], 0x10100, 0x10100, 4, 16, 6, 4)
_, with_bss = decode_elf(appended(rw))
assert with_bss[-1]["data"] == elf[rx[1]:rx[1] + 4] + bytes(12)
print("AOT packer PASS: real ELF, malformed inputs and BSS zero tail")
PY
```

## 4. 通过标准

`manifest.json` 的 `elf_sha256` 对应本课输入，`segments[].sha256` 对应装载镜像文件，`entry` 是局部入口地址。篡改 ELF 的负例全部被拒绝，RW 测试段最后 12 字节为零。接着进入 [2.7 core0 执行](07-core0-execution.md)。
