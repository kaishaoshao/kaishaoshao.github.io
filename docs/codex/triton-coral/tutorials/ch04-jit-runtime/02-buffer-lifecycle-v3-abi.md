# 4.2 节：实现 buffer 生命周期和 v3 六运行参数

```text
Coral ABI 参数帧演进全景（向下兼容，按核函数参数个数自动选择）：
  ABI v2 (68 B，Ch01–Ch03)  : [头+PID/Grid + 3 bindings + 4 scalars + done]         -> 标量 / Vector Add
  ABI v3 (128 B，Ch04–Ch07) : [头+PID/Grid + count/done + 8 bindings + 12 scalars]  -> Matmul / 2D Strided / JIT 缓存
  ABI v4 (变长表，Ch08+)    : [固定头 + 指向 DTCM 变长 arg_table[] 的指针]  -> LayerNorm (9 指针) / Attention / FlagGems
```

## 1. 这节课做什么

`S3-02` 把设备缓冲区和运行时参数绑定到已确定的 v2 或 v3 ABI。v2 维持 68 字节，v3 是 128 字节，能容纳 8 个指针和 12 个 32 位标量。指针与标量各自编号，调用仍按函数原形参顺序。

## 2. 写宿主绑定与 ABI 选择

在 `third_party/coral/backend/runtime_abi.py` 中先放入经过主机自检的 [ABI codec](../../examples/abi.py)，继续添加下面的代码。v2/v3 使用同一个 `pack_frame()`。分配器保留至会话结束，适合 G3 的单核同步用例。

```python
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class DeviceBuffer:
    session: object
    address: int
    length: int
    dtype: str = "int32"

    def data_ptr(self):
        # JIT binder 用它读指针特化信息。返回的是 Coral 地址。
        return self.address

    def read_i32(self):
        with self.session.lock:
            if self.session.failed or self.session.allocations.get(self.address) is not self:
                raise ValueError("NC_INVALID_BUFFER")
            if not self.length:
                return []
            data = self.session.transport.read(self.address, 4 * self.length)
        return list(struct.unpack(f"<{self.length}i", data))


def allocate_i32(session, values):
    with session.lock:
        if session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        data = b"".join(struct.pack("<I", word(v)) for v in values)
        for index, (first, end) in enumerate(session.free_windows):
            address = (first + 15) & ~15
            limit = address + max(4, len(data))
            if limit > end:
                continue
            if data:
                try:
                    session.transport.write(address, data)
                except Exception:
                    session.failed = True
                    raise
            # 只在写入成功后登记句柄。本课先做可重现的 bump 分配。
            buffer = DeviceBuffer(session, address, len(values))
            session.allocations[address] = buffer
            session.free_windows[index] = (limit, end)
            return buffer
    raise MemoryError("NC_DEVICE_CAPACITY")


def select_abi(kinds, requested=0):
    if any(kind not in ("*i32", "i32") for kind in kinds):
        raise ValueError("NC_UNSUPPORTED_ARG")
    np = kinds.count("*i32")
    ns = kinds.count("i32")
    version = requested or (2 if np <= 3 and ns <= 4 else 3)
    if version not in CAPACITY:
        raise ValueError("NC_ABI_VERSION")
    np_max, ns_max = CAPACITY[version]
    if np > np_max or ns > ns_max:
        raise ValueError("NC_ABI_CAPACITY")
    return version


def pack_runtime_args(version, kinds, args, session):
    select_abi(kinds, version)
    bindings, scalars = [], []
    for kind, arg in zip(kinds, args, strict=True):
        if kind == "*i32":
            if (not isinstance(arg, DeviceBuffer) or arg.session is not session
                    or arg.dtype != "int32"
                    or session.allocations.get(arg.address) is not arg):
                raise ValueError("NC_INVALID_BUFFER")
            bindings.append(arg.address)
        else:
            if type(arg) is not int or not -2**31 <= arg < 2**31:
                raise ValueError("NC_UNSUPPORTED_ARG")
            # pack_frame 把负 i32 保留为同一 32 位位模式。
            scalars.append(arg)
    return bindings, scalars
```

精确别名直接把同一个 `DeviceBuffer` 交给两个形参，并按输入初始化一次。会话更新不能把旧句柄迁移到新会话。回收或复用已经分配的地址要等设备任务确实结束，本课的 bump 分配器只在会话回收时重置。

## 3. 设备定义、wrapper 和控制端必须一起改

在 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 复制到 `third_party/coral/backend/runtime/task_abi.h` 的头文件里，于 v2 定义之后、头文件保护的 `#endif` 之前加入 v3 定义（无需改动 `coralnpu` 硬件仓源码）。

```c
#ifndef CORAL_GUIDE_TASK_ABI_H
#define CORAL_GUIDE_TASK_ABI_H
#include <stdint.h>

#define NC_KERNEL_ABI 2u
#define NC_ARGS_ADDRESS 0x00010000u

typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t bindings[3], scalars[4], done;
} NcKernelArgs;

#define NC_KERNEL_ABI_V3 3u
typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t binding_count, scalar_count, done;
  uint32_t bindings[8], scalars[12];
} NcKernelArgsV3;

#endif
```

直接在 [2.5/3.0 已建好的 `backend/entry_codegen.py`](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 中把 `emit_entry()` 扩展为同时支持 v2（68B）和 v3（128B），**完整保留 2.4/2.5 的多标量指针（`*i8`/`*i16`/`*i32`/`*i64`/`*f32`/`*fp32`/`*i1`）与 `f32` 位还原支持**。`_start` 仍用 `a0` 传入帧地址；两个版本的逻辑坐标都在偏移 8/20，所以 3.0 的坐标 lowering 无需改动。

先用下面的模板替换 `backend/runtime/entry.c.in`。C 端负责区分帧布局及检查 v3 的参数计数。

```c
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

#if $abi_version == 3
typedef NcKernelArgsV3 CoralEntryFrame;
_Static_assert(sizeof(CoralEntryFrame) == 128, "expected v3 frame size");
_Static_assert(offsetof(CoralEntryFrame, bindings) == 48, "unexpected v3 bindings offset");
_Static_assert(offsetof(CoralEntryFrame, scalars) == 80, "unexpected v3 scalars offset");
_Static_assert(offsetof(CoralEntryFrame, done) == 44, "unexpected v3 done offset");
#else
typedef NcKernelArgs CoralEntryFrame;
_Static_assert(sizeof(CoralEntryFrame) == 68, "expected v2 frame size");
_Static_assert(offsetof(CoralEntryFrame, bindings) == 36, "unexpected v2 bindings offset");
_Static_assert(offsetof(CoralEntryFrame, scalars) == 48, "unexpected v2 scalars offset");
_Static_assert(offsetof(CoralEntryFrame, done) == 64, "unexpected v2 done offset");
#endif

_Static_assert(sizeof(uintptr_t) == 4, "RV32 required");
_Static_assert(offsetof(CoralEntryFrame, program_id) == 8, "unexpected program_id offset");
_Static_assert(offsetof(CoralEntryFrame, grid) == 20, "unexpected grid offset");

#if $needs_f32_helper
static inline float coral_bits_to_f32(uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}
#endif

extern void $symbol($parameter_list);

void kernel_entry(const void *input) {
  const CoralEntryFrame *args = input;
  if (args->abi != $abi_version || args->size != sizeof(*args))
    return;
#if $abi_version == 3
  if (args->binding_count != $binding_count || args->scalar_count != $scalar_count)
    return;
#endif

  $symbol($argument_list);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
```

再替换 `backend/entry_codegen.py`。Python 选择版本、整理形参，并将版本、计数和调用填入模板。

```python
from pathlib import Path
import re
from string import Template

from .runtime_abi import select_abi

_ENTRY_TEMPLATE = Path(__file__).with_name("runtime") / "entry.c.in"

# [沿用 2.5] 同时兼容 MLIR get_function_signature() 拼写（*f32）与 Triton ASTSource 拼写（*fp32）。
_PTR_C_TYPES = {
    "*i1": "uint8_t *",
    "*i8": "int8_t *",
    "*i16": "int16_t *",
    "*i32": "int32_t *",
    "*i64": "int64_t *",
    "*f32": "float *",
    "*fp32": "float *",
}
_INT_SCALARS = {"i1", "i8", "i16", "i32"}
_F32_SCALARS = {"f32", "fp32"}


def emit_entry(symbol, kinds, version, with_context=True):
    version = select_abi(kinds, version)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("invalid Coral kernel symbol")
    frame = "NcKernelArgs" if version == 2 else "NcKernelArgsV3"
    arguments = []
    types = []
    np = ns = 0
    needs_f32_helper = False
    for kind in kinds:
        if kind in _PTR_C_TYPES:
            ctype = _PTR_C_TYPES[kind]
            types.append(ctype)
            arguments.append(f"({ctype})(uintptr_t)args->bindings[{np}]")
            np += 1
        elif kind in _INT_SCALARS:
            types.append("uint32_t")
            arguments.append(f"args->scalars[{ns}]")
            ns += 1
        elif kind in _F32_SCALARS:
            needs_f32_helper = True
            types.append("float")
            arguments.append(f"coral_bits_to_f32(args->scalars[{ns}])")
            ns += 1
        else:
            raise ValueError(f"NC_UNSUPPORTED_ARG: {kind!r}")
    if with_context:
        types.append(f"const {frame} *")
        arguments.append("args")
    template = Template(_ENTRY_TEMPLATE.read_text(encoding="utf-8"))
    return template.substitute(
        symbol=symbol,
        parameter_list=", ".join(types) or "void",
        argument_list=", ".join(arguments),
        abi_version=version,
        binding_count=np,
        scalar_count=ns,
        needs_f32_helper=int(needs_f32_helper),
    )
```

这个生成器可以放在 `backend/entry_codegen.py`。`make_elf()` 把返回文本写到本次临时目录的 `entry.c`。用 `-I "$rt"` 让 clang 读取 backend runtime 里的头文件。删除固定 `-DCORAL_KERNEL=...` 参数，符号已在生成的源码中。

控制端保留 3.3 的启动次序，把固定 17 个字的循环换为版本感知的写帧。下面这段读取的是由控制端安全复制或接收的字数组。调用方先核验该指针和实际字数，使用 3.3 的 `done` 清零与启动。失败返回 0 字节数，提交方据此拒绝，不能启动。

```c
static unsigned checked_frame_bytes(const uint32_t *words, unsigned word_count,
                                    unsigned bindings, unsigned scalars) {
  if (word_count < 2u)
    return 0u;
  if (words[0] == 2u && words[1] == 68u && word_count == 17u &&
      bindings <= 3u && scalars <= 4u && words[16] == SHARED_BASE + 0xc00u)
    return 68u;
  if (words[0] == 3u && words[1] == 128u && word_count == 32u &&
      bindings <= 8u && scalars <= 12u && words[9] == bindings &&
      words[10] == scalars && words[11] == SHARED_BASE + 0xc00u) {
    for (unsigned i = bindings; i < 8u; ++i)
      if (words[12u + i] != 0u)
        return 0u;
    for (unsigned i = scalars; i < 12u; ++i)
      if (words[20u + i] != 0u)
        return 0u;
    return 128u;
  }
  return 0u;
}
```

用校验过的字数写入 `NC_ARGS_ADDRESS`。逻辑坐标、kernel 的访问范围、buffer 字段与读写权限仍按 3.3 检查。v3 传六个标量时，按编译元数据传入预期 binding/scalar 数。JIT 有一个容易漏掉的细节，本 checkout 会把部分运行时整数 `1` 自动特化成 constexpr，因此六参数测试显式标注 `do_not_specialize`，确保六项都真实过 ABI。

## 4. 核对位模式与顺序

完整宿主和设备源码见 [runtime_abi.py](../../examples/ch04/runtime_abi.py)、[entry_codegen.py](../../examples/ch04/entry_codegen.py) 和 [task_abi.h](../../examples/ch04/device/task_abi.h)。[4.4 的端到端参考测试](04-jit-acceptance.md#2-本节验收覆盖矩阵) 会同时执行 AOT/JIT，核对 6 个运行时标量的帧以及两种顺序对应的输出。

```bash
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py -k v3 -v
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S3 --case S3.abi-v3-order \
  --output "$CORAL_TEST_OUT/abi-order-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=ABIORDER \
  --input-file="$CORAL_TEST_OUT/abi-order-ir/S3.abi-v3-order.0.ttir"
```

交错签名 `(A, X, B, C, Y, D, E, F)` 的设备读回应为 `-2004195`。从启动前捕获的 128 字节 frame 对照 9–11 字和 12–31 字。`S3.abi-v2-capacity` 应在启动前明确拒绝。真实 AOT/JIT 回归见 [4.4](04-jit-acceptance.md)。

> **超过 v3 容量上限（>8 指针或 >12 标量）时的平滑扩展**：当第 8 章对接官方 LayerNorm 锁式反向（9 指针）或 FlagGems 复杂多参数算子时，无需再为每次多一个参数去改固定结构体大小——直接升级到 [8.2 节的 ABI v4 变长参数表](../ch08-single-core-coverage/02-single-core-acceptance.md#6-对接-flagtree--flaggems-算子库)（[abi_v4_table.h](../../examples/ch08/abi_v4_table.h)），其 `program_id[0..2]` / `grid[0..2]` 仍保持在字节偏移 8 / 20，Ch03 的坐标 lowering 零修改复用。

## 完整的设备入口依赖

保存下面两个 Python 文件到 `third_party/coral/backend/`。使用上文给出的完整 v2/v3 `runtime/task_abi.h`。4.3 编译器会用实际 TTIR 签名选择 ABI，再用上文的 `entry_codegen.py` 生成对应包装。

### `abi.py`

```python
"""Reference codecs for current v2 and proposed v3; not firmware implementation."""

import struct

CAPACITY = {2: (3, 4), 3: (8, 12)}
FRAME_SIZE = {2: 68, 3: 128}


def unsigned(value, name):
    if type(value) is not int or not 0 <= value < 1 << 32:
        raise ValueError(name + " must fit an unsigned device word")
    return value


def word(value):
    if type(value) is not int or not -(1 << 31) <= value < 1 << 32:
        raise ValueError("scalar cannot be silently truncated to 32 bits")
    return value & 0xFFFFFFFF


def pack_frame(version, bindings, scalars, *, program_id, grid, core_id, done):
    if version not in CAPACITY:
        raise ValueError("unknown ABI version")
    nb, ns = CAPACITY[version]
    if len(bindings) > nb or len(scalars) > ns:
        raise ValueError("argument slots exceed ABI capacity")
    if len(program_id) != 3 or len(grid) != 3:
        raise ValueError("program_id/grid must have three axes")
    for pid, count in zip(program_id, grid):
        unsigned(pid, "program_id"); unsigned(count, "grid")
        if count == 0 or pid >= count:
            raise ValueError("zero grid is not launched; program_id must be inside grid")
    unsigned(core_id, "core_id"); unsigned(done, "done")
    if done == 0 or done % 4:
        raise ValueError("done must be a nonzero word-aligned device address")
    addresses = [unsigned(p, "binding") for p in bindings] + [0] * (nb - len(bindings))
    values = [word(v) for v in scalars] + [0] * (ns - len(scalars))
    prefix = [version, FRAME_SIZE[version], *program_id, *grid, core_id]
    words = (prefix + addresses + values + [done] if version == 2 else
             prefix + [len(bindings), len(scalars), done] + addresses + values)
    return struct.pack("<" + "I" * len(words), *words)


def unpack_frame(data):
    if len(data) < 8:
        raise ValueError("truncated ABI header")
    version, size = struct.unpack_from("<II", data)
    if version not in FRAME_SIZE or size != FRAME_SIZE[version] or len(data) != size:
        raise ValueError("unknown ABI or incorrect size")
    words = list(struct.unpack("<" + "I" * (size // 4), data))
    if version == 2:
        nb, ns, base, done = 3, 4, 9, words[16]
    else:
        nb, ns, base, done = words[9], words[10], 12, words[11]
        if nb > 8 or ns > 12:
            raise ValueError("argument counts exceed ABI capacity")
        if any(words[12 + nb:20]) or any(words[20 + ns:32]):
            raise ValueError("unused v3 slots must be zero")
    bindings = words[base:base + CAPACITY[version][0]]
    scalars = words[base + CAPACITY[version][0]:base + sum(CAPACITY[version])]
    # Reuse range/grid/completion validation; decoding does not validate target region permissions.
    pack_frame(version, bindings[:nb], scalars[:ns], program_id=words[2:5], grid=words[5:8],
               core_id=words[8], done=done)
    return {"version": version, "size": size, "program_id": words[2:5], "grid": words[5:8],
            "core_id": words[8], "done": done, "bindings": bindings[:nb], "scalars": scalars[:ns]}
```

### `runtime_abi.py`

```python
"""Validate and bind runtime arguments against the shared v2/v3 codec."""
from dataclasses import dataclass
import struct

from .abi import FRAME_SIZE, CAPACITY, pack_frame, word


@dataclass(frozen=True, eq=False)
class DeviceBuffer:
    session: object
    address: int
    length: int
    dtype: str = "int32"

    def data_ptr(self):
        # JIT binder 用它读指针特化信息。返回的是 Coral 地址。
        return self.address

    def _read(self, dtype, fmt):
        with self.session.lock:
            if (self.dtype != dtype or self.session.failed
                    or self.session.allocations.get(self.address) is not self):
                raise ValueError("NC_INVALID_BUFFER")
            if not self.length:
                return []
            data = self.session.transport.read(self.address, struct.calcsize(fmt) * self.length)
        return list(struct.unpack(f"<{self.length}{fmt}", data))

    def read_i32(self):
        return self._read("int32", "i")

    def read_f32(self):
        return self._read("float32", "f")


def allocate_i32(session, values):
    words = [word(value) for value in values]
    return _allocate(session, struct.pack(f"<{len(words)}I", *words), len(words), "int32")


def allocate_f32(session, values):
    values = list(values)
    return _allocate(session, struct.pack(f"<{len(values)}f", *values), len(values), "float32")


def allocate_i1(session, values):
    values = list(values)
    if any(type(value) is not bool for value in values):
        raise ValueError("NC_UNSUPPORTED_ARG")
    return _allocate(session, bytes(values), len(values), "int1")


def _allocate(session, data, length, dtype):
    with session.lock:
        if session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        for index, (first, end) in enumerate(session.free_windows):
            address = (first + 15) & ~15
            limit = address + max(4, len(data))
            if limit > end:
                continue
            if data:
                try:
                    session.transport.write(address, data)
                except Exception:
                    session.failed = True
                    raise
            # 只在写入成功后登记句柄。本课先做可重现的 bump 分配。
            buffer = DeviceBuffer(session, address, length, dtype)
            session.allocations[address] = buffer
            session.free_windows[index] = (limit, end)
            return buffer
    raise MemoryError("NC_DEVICE_CAPACITY")


_BUFFER_DTYPES = {"*i1": "int1", "*i32": "int32", "*f32": "float32"}


def canonical_arg_kind(kind):
    return {"fp32": "f32", "*fp32": "*f32", "u1": "i1", "*u1": "*i1"}.get(kind, kind)


_PTR_KINDS = {"*i1", "*i8", "*i16", "*i32", "*i64", "*f32", "*fp32"}
_SCALAR_KINDS = {"i1", "i8", "i16", "i32", "f32", "fp32"}


def select_abi(kinds, requested=0):
    if any(kind not in _PTR_KINDS and kind not in _SCALAR_KINDS for kind in kinds):
        raise ValueError("NC_UNSUPPORTED_ARG")
    np = sum(1 for kind in kinds if kind in _PTR_KINDS)
    ns = sum(1 for kind in kinds if kind in _SCALAR_KINDS)
    version = requested or (2 if np <= 3 and ns <= 4 else 3)
    if version not in CAPACITY:
        raise ValueError("NC_ABI_VERSION")
    np_max, ns_max = CAPACITY[version]
    if np > np_max or ns > ns_max:
        raise ValueError("NC_ABI_CAPACITY")
    return version


def pack_runtime_args(version, kinds, args, session):
    select_abi(kinds, version)
    bindings, scalars = [], []
    for kind, arg in zip(kinds, args, strict=True):
        kind = canonical_arg_kind(kind)
        if kind.startswith("*"):
            dtype = _BUFFER_DTYPES.get(kind)
            if dtype is None:
                raise ValueError("NC_UNSUPPORTED_ARG")
            if (not isinstance(arg, DeviceBuffer) or arg.session is not session
                    or arg.dtype != dtype
                    or session.allocations.get(arg.address) is not arg):
                raise ValueError("NC_INVALID_BUFFER")
            bindings.append(arg.address)
        elif kind == "f32":
            if type(arg) not in (int, float):
                raise ValueError("NC_UNSUPPORTED_ARG")
            scalars.append(struct.unpack("<I", struct.pack("<f", arg))[0])
        else:
            if type(arg) is not int or not -2**31 <= arg < 2**31:
                raise ValueError("NC_UNSUPPORTED_ARG")
            scalars.append(arg)
    return bindings, scalars
```

---

## 导航

- 上一节：[4.1 节：接通 Coral driver 与 launcher 的真实分派](01-driver-dispatch.md)
- 下一节：[4.3 节：实现可复现的 JIT 特化和缓存](03-jit-cache.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
