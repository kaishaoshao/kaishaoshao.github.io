# 3.2 节：Mask 防越界、逻辑 Grid 边界与 Coral RTL 验收（G2 收口）

## 1. 这节课做什么

第 3 章的全部 C++ 编译器实现已在 [3.0 节](00-abi-v2-program-context.md)（`ContextFieldLowering` 降级 `program_id`/`num_programs`）和 [3.1 节](01-vector-add-loop.md)（完整 `BlockLowering.cpp`，含 1D 标量化与 `1 <= BLOCK <= 1024`、2 的幂编译期校验）一次性写完。

本节把第 3 章的收口工作合并为一个清晰闭环，不再拆成零碎小节：
1. **核对安全铁律**：理解 3.1 + 2.4 如何自动把按 lane 掩码降为 `scf.if` 防越界读，并正确产出 `other`；
2. **编写启动期检查 `backend/block_launch.py`**：与编译期 `BlockLowering.cpp` 形成双层边界拦截（宿主 Grid 遍历器则在第 4 章直接内联进 `driver.py`，不单开 6 行小文件）；
3. **一套 Coral RTL 验收脚本**：直接复用 [2.6 的 `backend/rtl_transport.py`](../ch02-scalar-single-core/06-single-core-execution.md) 在真实 `coral-rvv-sim` 上一次验完 `masked_other`、1D 尾块、精确原地、全假掩码、3D 75-program 与编译期/启动期负例，完成 G2 收口。

| 边界类别 | 拦截时机 | 负责模块 | 典型用例 |
| --- | --- | --- | --- |
| 非 2 的幂 `BLOCK`、超过单核上界（`> 1024`）、高维张量（2D+） | **编译期** | **C++ 编译器** `BlockLowering.cpp`（3.1 已完成） | `S2.bad-block`（编译期直接报错，不产出非法 ELF） |
| 1D/2D/3D 逻辑坐标读取（`tl.program_id` / `tl.num_programs`） | **编译期** | **C++ 编译器** `ContextFieldLowering`（3.0 已完成） | 同一份 ELF 天然兼容任意 Grid 尺寸 |
| 运行时 `N < 0`、缓冲区越界/未 4B 对齐、部分重叠别名（`NC_PARTIAL_ALIAS`） | **启动期（Preflight）** | **宿主运行时** `backend/block_launch.py`（本节编写） | `S2.inplace`（允许精确重叠）、部分重叠拒绝、`N=0` |

## 2. 追踪 3.1 + 2.4 如何自动保护被屏蔽的 Lane

以 `masked_other` 为例：输入 `X` 只有 `N=3` 个元素，但 `BLOCK=16`，且 `tl.store` **没有 mask**（要求 `Y = [X[0], X[1], X[2], 7, ..., 7]`）：

```mlir
// Step 1: 3.1 scalarize1DBlocks 转为 scf.for 内的标量 tt.load / tt.store
scf.for %lane = %c0 to %c16 step %c1 : i32 {
  %ok = arith.cmpi slt, %lane, %N : i32
  %src = tt.addptr %X, %lane : !tt.ptr<i32>, i32
  %val = tt.load %src, %ok, %c7 : !tt.ptr<i32>
  %dst = tt.addptr %Y, %lane : !tt.ptr<i32>, i32
  tt.store %dst, %val : !tt.ptr<i32>
}

// Step 2: 2.4 LoadLowering 将 tt.load 包进 scf.if，绝不越界读！
%val = scf.if %ok -> (i32) {
  %loaded = llvm.load %src_llvm {alignment = 1 : i64} : !llvm.ptr -> i32
  scf.yield %loaded : i32
} else {
  scf.yield %c7 : i32
}
llvm.store %val, %dst_llvm {alignment = 1 : i64} : i32, !llvm.ptr
```

> **核心安全铁律**：绝不能把 masked load 降成“先无条件 `llvm.load` 再 `llvm.select`”，否则在未映射高地址（如 `0xFFFF0000`）上会直接触发 Coral RTL 硬件总线异常（`fault=true`）。

## 3. 编写启动期边界检查：`third_party/coral/backend/block_launch.py`

保存下方模块（参考 [examples/ch03/block_launch.py](../../examples/ch03/block_launch.py)），在写入 ABI 帧和启动硬件前校验 `BLOCK`、长度 `N`、4 字节对齐、地址范围，并允许精确原地（`Z == X`）但拒绝部分错位重叠（如 `Z == X + 4`）：

```python
"""Preflight for Chapter 3's contiguous, pointwise i32 vector_add."""


def validate_block(block):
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

    reads = (checked_span(x, 4 * n), checked_span(y, 4 * n))
    target = checked_span(z, 4 * n)
    for source in reads:
        if source != target and max(source[0], target[0]) < min(source[1], target[1]):
            raise ValueError("NC_PARTIAL_ALIAS")
    return nx, 1, 1
```

## 4. 一键 Coral RTL 端到端验收：`third_party/coral/unittest/L03/test_ch03_rtl.py`

直接复用 2.6 已放入工程的 `triton.backends.coral.rtl_transport`（以及 2.5 唯一裸机 ELF），一次性验证全部正负用例：
1. **`masked_other`**：`N=3` 尾部填 7 + 哨兵不变；`N=0` 传未映射非法地址 `0xFFFF0000` 证明零硬件 fault；
2. **`vector_add`**：`N=37, BLOCK=16, grid=(3,1,1)` 尾块 + 哨兵 + 精确原地 `Z == X` + `N=0` 全假掩码；
3. **`grid_ids_3d`**：核对 3.0 `ContextFieldLowering` 生成全部 6 个 `word 2..7` 偏移，并在 core0 上按 `z → y → x`（x 最快）跑完 `3 × 5 × 5 = 75` 个逻辑 program；
4. **编译期 & 启动期负例**：`BLOCK=2048` 必须在 `triton.compile()` 编译期报错拒绝；`block_launch.py` 拒绝越界、未对齐与部分重叠别名。

```python
import os
import struct
from runpy import run_path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource

target = GPUTarget("coral", "coral-rv32", 1)


@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs, mask=offs < N, other=7))


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    x = tl.load(X + offs, mask=valid, other=0)
    y = tl.load(Y + offs, mask=valid, other=0)
    tl.store(Z + offs, x + y, mask=valid)


@triton.jit
def grid_ids_3d(Y):
    x, y, z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    nx, ny, nz = tl.num_programs(0), tl.num_programs(1), tl.num_programs(2)
    tl.store(Y + x + nx * (y + ny * z), x + 10 * y + 100 * z + 1000 * nz)


def run_grid(elf: bytes, grid: tuple[int, int, int], bindings: list[int],
             scalars: list[int], io_buf: bytes) -> bytes:
    nx, ny, nz = grid
    state = io_buf
    for pz in range(nz):
        for py in range(ny):
            for px in range(nx):
                res = run_abi_v2_elf(
                    elf, bindings=bindings, scalars=scalars,
                    io_payload=state, program_id=(px, py, pz), num_programs=grid,
                )
                assert res.done == 1
                state = res.read_bytes(IO_BASE_ADDR, len(state))
    return state


# 1. Mask & other 防越界（含 N=0 非法高地址 0xFFFF0000 硬件 fault 检验）
elf_mask = triton.compile(
    ASTSource(masked_other, {"X": "*i32", "Y": "*i32", "N": "i32"}, constexprs={"BLOCK": 16}),
    target=target,
).asm["elf"]
res1 = run_abi_v2_elf(
    elf_mask, bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 12], scalars=[3],
    io_payload=struct.pack("<3i17i", 11, -2, 35, *([-999] * 17)),
)
y1 = list(res1.read_struct(IO_BASE_ADDR + 12, "<17i"))
assert res1.done == 1 and y1[:16] == [11, -2, 35] + [7] * 13 and y1[16] == -999

res2 = run_abi_v2_elf(
    elf_mask, bindings=[0xFFFF0000, IO_BASE_ADDR], scalars=[0],
    io_payload=struct.pack("<17i", *([-999] * 17)),
)
y2 = list(res2.read_struct(IO_BASE_ADDR, "<17i"))
assert res2.done == 1 and y2[:16] == [7] * 16 and y2[16] == -999
print("PASS 1/4: masked_other tail + other=7 + unmapped 0xFFFF0000 safe on Coral RTL")

# 2. 1D 尾块 + 精确原地 + N=0 全假掩码
elf_vadd = triton.compile(
    ASTSource(vector_add, {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32"}, constexprs={"BLOCK": 16}),
    target=target,
).asm["elf"]
x_in = [i * 3 - 20 for i in range(37)]
y_in = [100 - i for i in range(37)]
x_addr, y_addr, z_addr = IO_BASE_ADDR, IO_BASE_ADDR + 37 * 4, IO_BASE_ADDR + 74 * 4
io_vadd = struct.pack("<37i37i40i", *x_in, *y_in, *([-7777] * 40))

after = run_grid(elf_vadd, (3, 1, 1), [x_addr, y_addr, z_addr], [37], io_vadd)
z_out = list(struct.unpack_from("<40i", after, z_addr - IO_BASE_ADDR))
assert z_out[:37] == [a + b for a, b in zip(x_in, y_in)] and z_out[37:] == [-7777] * 3

after_in = run_grid(elf_vadd, (3, 1, 1), [x_addr, y_addr, x_addr], [37], io_vadd)
assert list(struct.unpack_from("<37i", after_in, 0)) == [a + b for a, b in zip(x_in, y_in)]

after_zero = run_grid(elf_vadd, (1, 1, 1), [0xFFFF0000, 0xFFFF0000, IO_BASE_ADDR], [0], struct.pack("<i", -7777))
assert struct.unpack("<i", after_zero)[0] == -7777
print("PASS 2/4: vector_add 1D tail + exact in-place + N=0 guard on Coral RTL")

# 3. 3D Grid：核对 3.0 的 word 2..7 LLVM IR + 跑完 3x5x5 = 75 个逻辑 program
c3d = triton.compile(ASTSource(grid_ids_3d, {"Y": "*i32"}), target=target)
for word_off in (2, 3, 4, 5, 6, 7):
    assert f"i32 {word_off}" in c3d.asm["llir"], f"missing ctx word {word_off}"
after_3d = run_grid(c3d.asm["elf"], (3, 5, 5), [IO_BASE_ADDR], [], struct.pack("<75i", *([-1] * 75)))
out3d = list(struct.unpack("<75i", after_3d))
assert out3d[74] == 5442
for pz in range(5):
    for py in range(5):
        for px in range(3):
            assert out3d[px + 3 * (py + 5 * pz)] == px + 10 * py + 100 * pz + 5000
print("PASS 3/4: grid_ids_3d LLVM IR (words 2..7) + 75 logical programs on Coral RTL")

# 4. 编译期 BLOCK=2048 拒绝 + 启动期 block_launch.py 负例校验
try:
    triton.compile(
        ASTSource(masked_other, {"X": "*i32", "Y": "*i32", "N": "i32"}, constexprs={"BLOCK": 2048}),
        target=target,
    )
    raise AssertionError("expected BlockLowering to reject BLOCK=2048")
except Exception:
    pass

validate = run_path("third_party/coral/backend/block_launch.py")["validate_vector_add_launch"]
bx, by, bz = (0x1000, 148), (0x2000, 148), (0x3000, 148)
assert validate(37, 16, bx, by, bx) == (3, 1, 1)
for bad_args, err in (
    ((37, 3, bx, by, bz), "NC_UNSUPPORTED_SHAPE"),
    ((37, 16, (0x1000, 144), by, bz), "NC_BUFFER_RANGE"),
    ((37, 16, bx, (0x2001, 148), bz), "NC_BUFFER_RANGE"),
    ((37, 16, bx, by, (0x1004, 148)), "NC_PARTIAL_ALIAS"),
):
    try:
        validate(*bad_args)
    except ValueError as e:
        assert str(e) == err
    else:
        raise AssertionError(f"accepted {bad_args}")
print("PASS 4/4: compile-time BLOCK=2048 rejection + launch-time bounds/alias preflight")
```

在 `triton-coral` 根目录运行：

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/test_ch03_rtl.py
```

## 5. TTIR / FileCheck 与 G2 阶段门禁

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S2 \
  --case S2.grid.2d --case S2.grid.3d --case S2.constexpr.0 --case S2.constexpr.1 \
  --output "${CORAL_TEST_OUT:?set CORAL_TEST_OUT first}/s2/ttir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=GRID3D \
  --input-file="$CORAL_TEST_OUT/s2/ttir/S2.grid.3d.0.ttir"

# 接通协议 2 设备适配器后的完整 G2 累计门禁：
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S2 --cumulative --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s2/g2"
```

| 重点用例 | 通过时看到什么 |
| --- | --- |
| `S2.mask.n0.b16` | `N=0` 仍启动 1 次，完成标志正确，kernel 不读写数据缓冲（零 Grid 留到第 4 章）。 |
| `S2.mask.n37.b16` / `S2.mask.n37.b64` | 分别启动 3 次和 1 次，覆盖相同 37 个元素，padding 哨兵未触碰。 |
| `S2.other` | load 只读 3 项，store 写满 16 项，尾部 13 项均为 7。 |
| `S2.inplace` | 两个 binding 指向同一地址，结果等于旧输入逐项相加；部分错位重叠被拒绝。 |
| `S2.bad-block` | 编译期与启动期均报非法形状错误，无设备启动。 |

全部 S0–S2 用例通过后，进入 [第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/01-driver-dispatch.md)。

---

## 导航

- 上一节：[3.1 节：将规则 block、算术与选择降低成有界循环](01-vector-add-loop.md)
- 下一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
