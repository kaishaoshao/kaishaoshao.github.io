# 3.3 节：让 core0 顺序执行一至三维逻辑 Grid

## 1. 这节课做什么（为什么本节不需要新 C++ Pass？）

很多读者看到这里会问：“为什么 3.3 没有新增 C++ 编译器 Pass？”答案正是 Triton 编译器与运行时的核心职责分工：

| 层次 | 负责模块 | 做什么 | 是否随 Grid 尺寸重编译？ |
| --- | --- | --- | --- |
| **编译器侧（C++ Pass）** | [3.0 的 `ContextFieldLowering`](00-abi-v2-program-context.md)（已实现） | 把 `tl.program_id(0/1/2)` 和 `tl.num_programs(0/1/2)` 降成从隐藏 `%ctx` 读取偏移 `word 2..4` 与 `word 5..7` 的 `llvm.load` | **不需要**——同一份 RV32 ELF 天然适配任意 1D/2D/3D Grid |
| **宿主运行时侧（Python）** | 本节新增 `backend/grid.py`（供第 4 章 `CoralLauncher` 直接调用） | 按 `z → y → x`（x 变化最快）遍历逻辑 Grid，依次更新 ABI 帧里的 `program_id` / `num_programs` 并顺序驱动 `core0` | 仅在运行期循环更新 ABI 帧 |

| 输入 | 逻辑 program | 物理 Coral 计算核 |
| --- | --- | --- |
| `N=37, BLOCK=16, grid=(3,)` | 依次执行 pid 0、1、2，最后一个 program 处理 5 项。 | core0 |
| `grid=(3, 5, 5)` | 按 z、y、x 的嵌套顺序遍历 75 个坐标，x 变化最快。 | core0 |

本节先验证 3.0 编译器在三维 `grid_ids_3d` 上产出的 **Grid 无关 LLVM IR**（确认 6 个 ABI 偏移槽位全部打通），再写出第 4 章 `CoralLauncher` 复用的 `backend/grid.py`，最后直接复用 2.5 静态 ELF 在真实 Coral 单核 RTL 上跑通 1D 尾块与 3D 75-program 闭环。物理核分派与核间同步从第 10 章开始。

## 2. 实现宿主侧的 Grid 遍历

在 `third_party/coral/backend/grid.py` 保存下面的完整模块。这里接收已校验的三轴尺寸。Triton 的 launcher 会将一维、二维 Grid 的剩余轴补为 1。调用方依次提交这些坐标并等待完成，物理核始终是 `core0`。第 4 章的 driver 会直接导入这个函数。

```python
"""Visit a validated three-axis Triton Grid on one Coral core."""


def iter_program_ids(grid):
    nx, ny, nz = grid
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                yield x, y, z
```

在 `triton-coral` 根目录运行下面的独立检查：

```bash
.venv/bin/python - <<'PY'
from runpy import run_path

iter_program_ids = run_path("third_party/coral/backend/grid.py")["iter_program_ids"]
assert list(iter_program_ids((3, 1, 1))) == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
assert list(iter_program_ids((2, 2, 1))) == [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
coords = list(iter_program_ids((3, 5, 5)))
assert len(coords) == len(set(coords)) == 75
assert coords[15] == (0, 0, 1) and coords[-1] == (2, 4, 4)
assert list(iter_program_ids((0, 5, 5))) == []
print("PASS: core0 Grid order and zero Grid")
PY
```

## 3. 直接在 Coral RTL 上顺序验证 1D/3D Grid 数值闭环

将下面的完整脚本保存为 `third_party/coral/unittest/L03/test_grid_rtl.py`。它会：
1. 直接调用 `triton.compile()` 生成 `vector_add` 与 `grid_ids_3d` 的真实 2.5/3.1 RV32 ELF；
2. 用 `grid.py::iter_program_ids(grid)` 逐个推进 `program_id=(px, py, pz)` 与 `num_programs=(nx, ny, nz)`，把上一次执行结束后的 DTCM I/O 镜像传给下一次 core0 启动（完全等价于真实控制核在两次 launch 间保留设备内存）；
3. 核对长度 37 的 1D 尾块向量加法、尾部哨兵 `[37..39]`、精确原地写回（`Z == X`）、`N=0` 全假掩码，以及 `3 × 5 × 5 = 75` 个三维逻辑 program 的全部写回结果。

```python
import os
import struct
import sys
from pathlib import Path
from runpy import run_path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

tutorial_ch02 = os.environ.get("CORAL_TUTORIAL_CH02")
if tutorial_ch02:
    sys.path.insert(0, tutorial_ch02)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "L02"))

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from run_rtl_elf import IO_BASE_ADDR, run_abi_v2_elf

iter_program_ids = run_path("third_party/coral/backend/grid.py")["iter_program_ids"]
target = GPUTarget("coral", "coral-rv32", 1)


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    x = tl.load(X + offsets, mask=valid, other=0)
    y = tl.load(Y + offsets, mask=valid, other=0)
    tl.store(Z + offsets, x + y, mask=valid)


@triton.jit
def grid_ids_3d(Y):
    x, y, z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    nx, ny, nz = tl.num_programs(0), tl.num_programs(1), tl.num_programs(2)
    index = x + nx * (y + ny * z)
    tl.store(Y + index, x + 10 * y + 100 * z + 1000 * nz)


def run_grid(elf: bytes, grid: tuple[int, int, int], bindings: list[int],
             scalars: list[int], io_buf: bytes) -> bytes:
    """在 core0 RTL 上按 iter_program_ids 顺序执行整个 Grid，跨 program 保持 DTCM 状态。"""
    state = io_buf
    for pid in iter_program_ids(grid):
        res = run_abi_v2_elf(
            elf,
            bindings=bindings,
            scalars=scalars,
            io_payload=state,
            program_id=pid,
            num_programs=grid,
        )
        assert res.done == 1, f"program {pid} did not set done=1"
        state = res.read_bytes(IO_BASE_ADDR, len(state))
    return state


elf_vadd = triton.compile(
    ASTSource(vector_add, {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32"}, constexprs={"BLOCK": 16}),
    target=target,
).asm["elf"]

# 1. 1D 尾块 Grid：N=37, BLOCK=16 -> grid=(3, 1, 1)
x_in = [i * 3 - 20 for i in range(37)]
y_in = [100 - i for i in range(37)]
z_init = [-7777] * 40  # [37..39] 为尾部保护哨兵
x_addr = IO_BASE_ADDR
y_addr = x_addr + 37 * 4
z_addr = y_addr + 37 * 4
io_vadd = struct.pack("<37i37i40i", *x_in, *y_in, *z_init)

after = run_grid(elf_vadd, (3, 1, 1), [x_addr, y_addr, z_addr], [37], io_vadd)
z_out = list(struct.unpack_from("<40i", after, z_addr - IO_BASE_ADDR))
assert z_out[:37] == [a + b for a, b in zip(x_in, y_in)]
assert z_out[37:] == [-7777, -7777, -7777]
print("PASS 1D tail vector_add (N=37, BLOCK=16, grid=(3,1,1)) + guard on Coral RTL")

# 2. 精确原地写回：Z 与 X 指向同一地址
after_inplace = run_grid(elf_vadd, (3, 1, 1), [x_addr, y_addr, x_addr], [37], io_vadd)
x_inplace = list(struct.unpack_from("<37i", after_inplace, 0))
assert x_inplace == [a + b for a, b in zip(x_in, y_in)]
print("PASS exact in-place vector_add (Z == X) on Coral RTL")

# 3. N=0 全假掩码：非法输入地址不 fault，输出哨兵保持不变
guard_buf = struct.pack("<i", -7777)
after_zero = run_grid(elf_vadd, (1, 1, 1), [0xFFFF0000, 0xFFFF0000, IO_BASE_ADDR], [0], guard_buf)
assert struct.unpack("<i", after_zero)[0] == -7777
print("PASS N=0 all-false mask vector_add on Coral RTL")

# 4. 3D Grid：3 x 5 x 5 = 75 个逻辑 program
compiled_3d = triton.compile(ASTSource(grid_ids_3d, {"Y": "*i32"}), target=target)
# 先核对 3.0 ContextFieldLowering 确实为 6 个三维坐标/尺寸字段生成了 GEP (word 2..7)
llir_3d = compiled_3d.asm["llir"]
for word_off in (2, 3, 4, 5, 6, 7):
    assert f"i32 {word_off}" in llir_3d, f"missing ctx word {word_off} load in grid_ids_3d"
elf_3d = compiled_3d.asm["elf"]
out3d_buf = struct.pack("<75i", *([-1] * 75))
after_3d = run_grid(elf_3d, (3, 5, 5), [IO_BASE_ADDR], [], out3d_buf)
out3d = list(struct.unpack("<75i", after_3d))
assert out3d[74] == 5442
for pz in range(5):
    for py in range(5):
        for px in range(3):
            idx = px + 3 * (py + 5 * pz)
            assert out3d[idx] == px + 10 * py + 100 * pz + 5000
print("PASS 3D Grid (3x5x5 = 75 logical programs) on Coral RTL")
```

在 `triton-coral` 根目录执行：

```bash
export CORAL_TUTORIAL_CH02="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}/ch02"
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/test_grid_rtl.py
```

## 4. 验证 TTIR 与进入边界回归

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.grid.2d --case S2.grid.3d --output "$CORAL_TEST_OUT/ch03/grid-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=GRID3D \
  --input-file="$CORAL_TEST_OUT/ch03/grid-ir/S2.grid.3d.0.ttir"
```

接下来进入 [3.4 覆盖长度、布局别名和 BLOCK 的正负边界](04-block-boundary.md)。
