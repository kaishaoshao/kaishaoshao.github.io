# 3.3 节：让 core0 顺序执行一至三维逻辑 Grid

## 1. 这节课做什么

到 3.2 节为止，单次调用只执行了某一个 `(pid_x, pid_y, pid_z)`。Triton 的启动模型要求对 `grid = (nx, ny, nz)` 里的**每一个逻辑坐标恰好执行一次**。在多核调度（第 10 章）之前，我们在 `core0` 上按 `(z, y, x)` 嵌套循环顺序执行全部 `nx * ny * nz` 个逻辑 program，且镜像和缓冲区只初始化一次。

本节给出两层完全一致的驱动代码：
1. **轻量仿真闭环（立刻可跑）**：用 30 行 C 循环在 `qemu-riscv32` / `coral-rtl-sim` 上驱动你刚在 3.1/3.2 编译出的 `vector_add.ll` 和 3D `grid_ids_3d.ll`，核对 `N=37, BLOCK=16`（3 个 program）与 `3×5×5`（75 个 program）。
2. **控制核硬件固件参考（`run_core0_grid`）**：展示 PicoRV32 控制核如何在硬件上通过写 ABI v2 帧 + `coral_start_mask(1)` + `coral_wait_mask(1)` 顺序驱动同一个逻辑 Grid（第 4 章 `CoralDriver` 和第 9–10 章控制面直接复用这一顺序）。

## 2. 轻量仿真驱动：直接验证 1D/3D Grid 数值闭环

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

再写一个极简 C Grid 驱动 `/tmp/coral-ch03/grid_driver.c`（直接链接 `vector_add.ll` 与 `grid_ids_3d.ll`）：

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

从 `triton-coral` 根目录编译并在 QEMU 上运行。C 驱动核对长度 37 的向量加法、尾部哨兵，以及 `3 × 5 × 5` 个逻辑 program 的全部结果。

```bash
sdk=../coralnpu-compiler/out/llvm-zvt/install
"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -O0 -ffreestanding -nostdlib --ld-path="$sdk/bin/ld.lld" \
  -Wl,-static,-e,_start -I third_party/coral/backend/runtime \
  /tmp/coral-ch03/qemu_start.S /tmp/coral-ch03/grid_driver.c \
  /tmp/coral-ch03/vector_add.ll /tmp/coral-ch03/grid_ids_3d.ll \
  -o /tmp/coral-ch03/grid-qemu.elf &&
qemu-riscv32 /tmp/coral-ch03/grid-qemu.elf &&
echo "PASS: 1D tail (37) and 3D grid (3x5x5=75) verified on RV32"
```

## 3. 硬件控制核参考：PicoRV32 顺序启动 `run_core0_grid()`

在真实 SoC 控制固件中，驱动同一个三层循环只需要在每轮更新 DTCM 里的 17 个字（68 字节 ABI v2 帧）、清零完成槽并启动/等待 `core0`（[控制核等待实现](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/runtime.c)）：

```c
static uint32_t run_core0_grid(const NcKernelArgs *args, uint32_t entry) {
  const uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  const uint32_t done = SHARED_BASE + 0xc00u;

  /* 启动前校验帧版本、长度、core0 与非空三维 Grid。 */
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args) ||
      args->core_id != 0u || args->done != done ||
      !args->grid[0] || !args->grid[1] || !args->grid[2])
    return DIE_BAD_CONFIG;

  /* x 轴变化最快；代码段和输入缓冲区只装载一次，每轮只重写 68B 参数帧。 */
  for (uint32_t z = 0; z < args->grid[2]; ++z) {
    for (uint32_t y = 0; y < args->grid[1]; ++y) {
      for (uint32_t x = 0; x < args->grid[0]; ++x) {
        const uint32_t words[17] = {
          NC_KERNEL_ABI, sizeof(*args), x, y, z,
          args->grid[0], args->grid[1], args->grid[2], 0u,
          args->bindings[0], args->bindings[1], args->bindings[2],
          args->scalars[0], args->scalars[1], args->scalars[2], args->scalars[3], done
        };
        _Static_assert(sizeof(words) == sizeof(NcKernelArgs), "expected v2 frame");

        /* 1. 先复位并门控 core0，确保写 DTCM 帧时核处于静止状态。 */
        write32(csr, 3u);
        write32(csr + 4u, entry);
        /* 2. 清掉上一个 program 留下的完成字 1，再写入新帧。 */
        write32(done, 0u);
        for (unsigned i = 0; i < 17u; ++i)
          write32(coral_address(0, NC_ARGS_ADDRESS + 4u * i), words[i]);
        /* 3. 开核（内部含内存屏障）并等待 done==1 且进入 WFI。 */
        coral_start_mask(1u);
        const uint32_t status = coral_wait_mask(1u, 100000u);
        if (status) {
          write32(csr, 3u);
          return status;
        }
      }
    }
  }
  return 0u;
}
```

## 4. 验证 TTIR 与进入边界回归

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py"   --stage S2 --case S2.grid.2d --case S2.grid.3d --output "$CORAL_TEST_OUT/ch03/grid-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=GRID3D   --input-file="$CORAL_TEST_OUT/ch03/grid-ir/S2.grid.3d.0.ttir"
```

接下来进入 [3.4 覆盖长度、布局别名和 BLOCK 的正负边界](04-block-boundary.md)。
