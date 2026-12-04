# 3.3 节：让 core0 顺序执行一至三维逻辑 Grid

## 1. 这节课做什么

Triton 的 Grid 描述一次启动要执行多少个逻辑 program。每个 program 处理一个逻辑坐标，`tl.program_id(axis)` 读出当前坐标，`tl.num_programs(axis)` 读出该轴的 Grid 长度。本节固定 `core_id = 0`，由驱动更新 ABI 帧、调用 kernel、等上一次结束，再执行下一组坐标。

| 输入 | 逻辑 program | 物理 Coral 计算核 |
| --- | --- | --- |
| `N=37, BLOCK=16, grid=(3,)` | 依次执行 pid 0、1、2，最后一个 program 处理 5 项。 | core0 |
| `grid=(3, 5, 5)` | 按 z、y、x 的嵌套顺序遍历 75 个坐标，x 变化最快。 | core0 |

本节用下面的 C 驱动在 QEMU 上检查数值。接入设备时，宿主运行时按同一顺序更新 ABI 帧并调用 Coral core0。物理核分派与核间同步从第 10 章开始。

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

## 3. 轻量仿真驱动：直接验证 1D/3D Grid 数值闭环

先把下面的完整测试保存为 `third_party/coral/unittest/L03/compile_grid3d.py`，在 `triton-coral` 根目录编译。3.1 已生成 `/tmp/coral-ch03/vector_add.ll`，3.2 已保存 `/tmp/coral-ch03/qemu_start.S`。

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def grid_ids_3d(Y):
    x, y, z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    nx, ny, nz = tl.num_programs(0), tl.num_programs(1), tl.num_programs(2)
    index = x + nx * (y + ny * z)
    tl.store(Y + index, x + 10 * y + 100 * z + 1000 * nz)


compiled = triton.compile(
    ASTSource(grid_ids_3d, {"Y": "*i32"}),
    target=GPUTarget("coral", "coral-rv32", 1),
)
out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "grid_ids_3d.ll").write_text(compiled.asm["llir"], encoding="utf-8")
print("PASS: grid_ids_3d LLVM IR generated")
```

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/compile_grid3d.py
```

将下面的 RV32 测试驱动存为 `/tmp/coral-ch03/grid_driver.c`。它在 QEMU 内按同一顺序调用实际生成的 `vector_add.ll` 和 `grid_ids_3d.ll`，核对每个坐标对应的写回。

```c
#include <stdint.h>
#include "task_abi.h"

/* 两个函数都由第 3 章的 C++ Pass 生成，最后一个参数都是隐藏的 NcKernelArgs* context。 */
extern void vector_add(int32_t *x, int32_t *y, int32_t *z, uint32_t n,
                       const NcKernelArgs *ctx);
extern void grid_ids_3d(int32_t *y, const NcKernelArgs *ctx);

int main(void) {
  /* 1. 验证 1D 尾块 Grid：N=37, BLOCK=16 -> grid=(3, 1, 1) */
  int32_t x[37], y[37], z[40];
  for (int i = 0; i < 37; ++i) { x[i] = i * 3 - 20; y[i] = 100 - i; }
  for (int i = 0; i < 40; ++i) z[i] = -7777; /* 尾部 [37..39] 放保护哨兵 */

  static NcKernelArgs ctx = {
      .abi = NC_KERNEL_ABI, .size = sizeof(NcKernelArgs),
      .program_id = {0, 0, 0}, .grid = {3, 1, 1}, .core_id = 0,
  };
  for (uint32_t px = 0; px < 3; ++px) {
    ctx.program_id[0] = px;
    vector_add(x, y, z, 37, &ctx);
  }
  for (int i = 0; i < 37; ++i)
    if (z[i] != x[i] + y[i]) return 1;
  /* 确认尾块 padding 哨兵完全未被改写。 */
  for (int i = 37; i < 40; ++i)
    if (z[i] != -7777) return 2;

  /* 3.4 回归：精确原地写回 X，按旧输入逐项计算。 */
  for (uint32_t px = 0; px < 3; ++px) {
    ctx.program_id[0] = px;
    vector_add(x, y, x, 37, &ctx);
  }
  for (int i = 0; i < 37; ++i)
    if (x[i] != (i * 3 - 20) + (100 - i)) return 5;

  /* 3.4 回归：N=0 仍执行一次，全假掩码使输入、输出都无访存。 */
  ctx.grid[0] = 1;
  ctx.program_id[0] = 0;
  int32_t guard = -7777;
  vector_add((void *)0, (void *)0, &guard, 0, &ctx);
  if (guard != -7777) return 6;

  /* 2. 验证 3D Grid：3x5x5 = 75 个逻辑 program */
  int32_t out3d[75];
  for (int i = 0; i < 75; ++i) out3d[i] = -1;
  static NcKernelArgs ctx3 = {
      .abi = NC_KERNEL_ABI, .size = sizeof(NcKernelArgs),
      .program_id = {0, 0, 0}, .grid = {3, 5, 5}, .core_id = 0,
  };
  for (uint32_t pz = 0; pz < 5; ++pz) {
    for (uint32_t py = 0; py < 5; ++py) {
      for (uint32_t px = 0; px < 3; ++px) {
        ctx3.program_id[0] = px;
        ctx3.program_id[1] = py;
        ctx3.program_id[2] = pz;
        grid_ids_3d(out3d, &ctx3);
      }
    }
  }
  if (out3d[74] != 5442) return 3;
  for (uint32_t pz = 0; pz < 5; ++pz)
    for (uint32_t py = 0; py < 5; ++py)
      for (uint32_t px = 0; px < 3; ++px) {
        uint32_t idx = px + 3u * (py + 5u * pz);
        int32_t expect = (int32_t)(px + 10u * py + 100u * pz + 5000u);
        if (out3d[idx] != expect) return 4;
      }
  return 0;
}
```

从 `triton-coral` 根目录编译并在 QEMU 上运行。C 驱动核对长度 37 的向量加法、尾部哨兵、精确原地写回、全假掩码，以及 `3 × 5 × 5` 个逻辑 program 的全部结果。

```bash
sdk=../coralnpu-compiler/out/llvm-zvt/install
"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -O0 -ffreestanding -nostdlib --ld-path="$sdk/bin/ld.lld" \
  -Wl,-static,-e,_start -I third_party/coral/backend/runtime \
  /tmp/coral-ch03/qemu_start.S /tmp/coral-ch03/grid_driver.c \
  /tmp/coral-ch03/vector_add.ll /tmp/coral-ch03/grid_ids_3d.ll \
  -o /tmp/coral-ch03/grid-qemu.elf &&
qemu-riscv32 /tmp/coral-ch03/grid-qemu.elf &&
echo "PASS: 1D tail, in-place, zero length and 3D Grid verified on RV32"
```

## 4. 验证 TTIR 与进入边界回归

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py"   --stage S2 --case S2.grid.2d --case S2.grid.3d --output "$CORAL_TEST_OUT/ch03/grid-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=GRID3D   --input-file="$CORAL_TEST_OUT/ch03/grid-ir/S2.grid.3d.0.ttir"
```

接下来进入 [3.4 覆盖长度、布局别名和 BLOCK 的正负边界](04-block-boundary.md)。
