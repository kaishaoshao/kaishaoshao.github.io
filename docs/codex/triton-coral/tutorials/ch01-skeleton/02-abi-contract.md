# 1.2 节：RV32 v2 参数帧从固件到设备

源码基线为 `coralnpu@f9ab975c`。完成 [1.1 的后端骨架](01-toolchain-discovery.md) 后，这一节先读懂已有的设备调用约定，再用同一份头文件验证宿主打包。把这 68 字节弄清楚，后面的 Triton 入口才知道该从哪里取参数、往哪里写完成标志。

## 1. 这节课做什么

- **看一遍真实调用。** PicoRV32 控制固件写参数，Coral 的 `_start` 把帧地址放进 `a0`，`kernel_entry()` 读参数、计算并通知完成。
- **核对参数的字节位置。** 把真实 `NcKernelArgs` 编译为 RV32 对象，提取其中的 68 字节，与教程宿主打包结果逐字节比较。
- **检查提交前的错误。** 用同一个宿主打包器拒绝第 5 个标量参数、未对齐的 `done` 和零 grid。

本节验证的是参数接口和打包。验收命令在宿主运行，不启动 Coral 设备。

## 2. 先找到这四个文件

路径相对于 `coralnpu` 根目录。

| 文件 | 负责什么 |
| --- | --- |
| `experiments/multicore/device/task_abi.h` | 定义 v2 的准确字段、版本和帧地址。 |
| `experiments/multicore/die/firmware/queued_demo.c` | `start()` 为选中的核写帧，`poll()` 检查完成。 |
| `experiments/multicore/device/start.S` | 设置栈顶和 `a0`，调用 `kernel_entry()`，返回后进入 WFI。 |
| `experiments/multicore/device/zvt.c` | 读取 v2 帧中的 A/B/C 地址，执行矩阵微内核，写回完成标志。 |

## 3. 顺着一次启动读代码

### Step 1 看完整的头文件

`task_abi.h` 的现有源码如下。所有字段都是 32 位字，当前目标采用 RV32 小端 ILP32。[设备头文件](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/task_abi.h)

```c
#ifndef NCORAL_TASK_ABI_H_
#define NCORAL_TASK_ABI_H_
#include <stdint.h>
#define NC_KERNEL_ABI 2u
#define NC_KERNEL_ZVT 2u
#define NC_ARGS_ADDRESS 0x00010000u
/* Same kernel ABI for one or several cores. All pointers are device addresses.
 * A kernel may be invoked repeatedly for different logical programs on a core. */
typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t bindings[3], scalars[4], done;
} NcKernelArgs;
#endif
```

| 字段 | 起始偏移 | 字节数 | 含义 |
| --- | ---: | ---: | --- |
| `abi` | 0 | 4 | 固定为 2。 |
| `size` | 4 | 4 | 固定为 68。 |
| `program_id[3]` | 8 | 12 | 逻辑 program 的三轴坐标。 |
| `grid[3]` | 20 | 12 | 逻辑 grid 的三轴范围。 |
| `core_id` | 32 | 4 | 本次执行使用的物理核。 |
| `bindings[3]` | 36 | 12 | 三个 32 位设备地址槽。 |
| `scalars[4]` | 48 | 16 | 四个运行时标量槽。 |
| `done` | 64 | 4 | 写完成状态的设备地址。 |

v2 使用固定长度数组，帧里没有 binding/scalar 计数字段。槽位怎么解释由 kernel 的调用约定决定。教程打包器把未使用的槽置零，`constexpr` 在编译期特化，无需占运行时槽位。

### Step 2 看控制核如何写入

`queued_demo.c::start()` 遍历 `core_mask` 选中的核。在 v2 分支先把该核的共享完成槽清零，然后按 32 位写入该核的私有 DTCM。以下是现有调用方中构造和写入参数的代码。[控制固件](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queued_demo.c) · [控制端地址定义](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/platform.h)

```c
      const NcKernelArgs args={NC_KERNEL_ABI,sizeof(NcKernelArgs),
        {t->program_id+rank,0,0},{t->grid,1,1},core,
        {t->args[0],t->args[1],t->args[2]},{t->args[3],0,0,0},done};
      const uint32_t *p=(const uint32_t *)&args;
      for(unsigned i=0;i<sizeof(args)/4;++i)write32(coral_address(core,NC_ARGS_ADDRESS+4*i),p[i]);
```

从 Coral 核内看，帧总在 `0x00010000`。从控制核看，要用 `coral_address(core, 0x00010000)` 转成对应地址窗。例如 core0 的参数窗起点是 `0x40010000`，core1 是 `0x40110000`。两核都用同一个核内地址，各自读取私有 DTCM。当前演示只填 x 轴，`program_id.x = t->program_id + rank`。`core_id` 独立保留物理核号，不能用来代替逻辑 program ID。

### Step 3 看设备如何读参数和完成

`device/start.S` 通过 `lui sp, 0x18` 设置 `sp = 0x00018000`，通过 `lui a0, 0x10` 设置 `a0 = 0x00010000`，然后调用 `kernel_entry()`。现有 `zvt.c` 首先检查 `abi` 和 `size`，再按 `bindings[0..2]` 读取 A/B/C。计算并写回 C 后使用下面两行发布完成。[启动汇编](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/start.S) · [完整设备函数](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/zvt.c)

```c
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done=1;
```

当前控制核把 `done` 填成 `SHARED_BASE + 0xc00 + core * 4`，core0 对应 `0x20000c00`。`poll()` 等待选中核的完成槽为 1，同时检查 WFI 和故障状态。`start.S` 会在 `kernel_entry()` 返回后进入 WFI。已有 RVV add 演示继续使用 `kernel_abi.h` 的 `ClusterArgs` v1。给 Triton 生成入口的工作在 [2.4 节](../ch02-scalar-single-core/04-runtime-wrapper.md) 继续。

## 4. 测试与验证代码

从当前 WSL 运行下面这一段。若在 compiler-1 跑，在同一 shell 中先设 `CORAL_DOCS=/home/compiler-1/learn/kaishaoshao.github.io`，再执行下面的命令。

```bash
set -euo pipefail
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
docs="${CORAL_DOCS:-/home/kaikai/private/kaishaoshao.github.io}"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
out=$(mktemp -d /tmp/coral-v2-frame-XXXXXX)
cd "$workspace/coralnpu"

"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -std=c11 -ffreestanding -I experiments/multicore/device \
  -x c -c -o "$out/v2.o" - <<'C'
#include <stddef.h>
#include "task_abi.h"

_Static_assert(NC_KERNEL_ABI == 2u, "version");
_Static_assert(NC_ARGS_ADDRESS == 0x10000u, "frame address");
_Static_assert(sizeof(NcKernelArgs) == 68, "size");
_Static_assert(_Alignof(NcKernelArgs) == 4, "alignment");
_Static_assert(offsetof(NcKernelArgs, abi) == 0, "abi");
_Static_assert(offsetof(NcKernelArgs, size) == 4, "size field");
_Static_assert(offsetof(NcKernelArgs, program_id) == 8, "program_id");
_Static_assert(offsetof(NcKernelArgs, grid) == 20, "grid");
_Static_assert(offsetof(NcKernelArgs, core_id) == 32, "core_id");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "bindings");
_Static_assert(offsetof(NcKernelArgs, scalars) == 48, "scalars");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "done");

__attribute__((section(".nc_v2_frame"), used))
const NcKernelArgs example = {
    .abi = NC_KERNEL_ABI,
    .size = sizeof(NcKernelArgs),
    .program_id = {0, 0, 0},
    .grid = {1, 1, 1},
    .core_id = 0,
    .bindings = {0x20000000u, 0x20000400u, 0x20000800u},
    .scalars = {UINT32_MAX, 0, 0, 0},
    .done = 0x20000c00u,
};
C

"$sdk/bin/llvm-objcopy" -j .nc_v2_frame -O binary "$out/v2.o" "$out/v2.bin"

PYTHONPATH="$docs/docs/codex/triton-coral/examples" PYTHONDONTWRITEBYTECODE=1 \
  python3 - "$out/v2.bin" <<'PY'
from pathlib import Path
import struct
import sys

from abi import pack_frame, unpack_frame

bindings = [0x20000000, 0x20000400, 0x20000800]
options = dict(program_id=[0, 0, 0], grid=[1, 1, 1], core_id=0, done=0x20000C00)
host_frame = pack_frame(2, bindings, [-1], **options)
device_frame = Path(sys.argv[1]).read_bytes()
assert len(host_frame) == len(device_frame) == 68
assert device_frame == host_frame
assert struct.unpack_from("<I", host_frame, 48)[0] == 0xFFFFFFFF
assert struct.unpack_from("<I", host_frame, 64)[0] == options["done"]
assert unpack_frame(host_frame)["bindings"] == bindings
print("PASS: RV32 object and host packer agree on all 68 bytes")

for label, scalars, overrides, expected in (
    ("five scalars", [0, 1, 2, 3, 4], {}, "argument slots"),
    ("unaligned done", [-1], {"done": 0x20000C02}, "word-aligned"),
    ("zero grid", [-1], {"grid": [0, 1, 1]}, "zero grid"),
):
    try:
        pack_frame(2, bindings, scalars, **(options | overrides))
    except ValueError as error:
        assert expected in str(error), error
        print(f"PASS: rejected {label}")
    else:
        raise AssertionError(f"accepted {label}")
PY
printf 'RV32 ABI artifacts: %s\n' "$out"
```

通过时输出四条 `PASS`。`v2.o` 是例子的 RV32 对象，`v2.bin` 是其中的 68 字节实物。例子的 `-1` 用来观察 32 位编码 `0xffffffff`，并未发起 Zvt 执行。原有宿主回归 `test_v2_layout_and_capacity` 可在 [examples/test_suite.py](../../examples/test_suite.py) 中复查。

## 5. 排错及下一步

| 现象 | 先检查 |
| --- | --- |
| `offsetof` 或 `sizeof` 断言失败 | `task_abi.h` 是否来自当前设备分支。数组和字段顺序必须与固件一致。 |
| 长度是 68，二进制内容仍不一致 | 是否用小端 32 位编码，以及 `bindings`、`scalars` 是否从偏移 36、48 开始。 |
| 帧已写入，设备读到空值 | 固件是否使用了目标核的地址窗，`_start` 是否用 `a0 = 0x00010000`。 |
| kernel 返回后等待超时 | 核对 `done` 指向共享槽、kernel 是否先写回并执行 fence，以及完成槽和 WFI。 |

布局与负例通过后，继续 [1.3 节的 CoralOptions 与 TTIR](03-frontend-options.md)。那一节只验证前端选项，无需设备启动。
