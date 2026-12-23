# 1.2 节：Coral RV32 v2 参数帧与设备入口

```text
ABI v2 参数帧（NcKernelArgs）精确内存布局（固定 68 字节，基址 0x0001_0000，小端 uint32 逐字对齐）：
偏移     字段名               大小    说明
┌──────┬────────────────────┬───────┬──────────────────────────────────────────────────┐
│ 0x00 │ abi = 2            │  4 B  │ 协议版本校验字（entry.c 入口首检）               │
│ 0x04 │ size = 68          │  4 B  │ 帧总字节数校验字（sizeof(NcKernelArgs) == 68）   │
│ 0x08 │ program_id[0..2]   │ 12 B  │ 当前逻辑 program 三维坐标 (px, py, pz)           │
│ 0x14 │ grid[0..2]         │ 12 B  │ 逻辑 Grid 尺寸 (gx, gy, gz)                      │
│ 0x20 │ core_id            │  4 B  │ 物理核编号（单核固定为 0）                       │
│ 0x24 │ bindings[0..2]     │ 12 B  │ 最多 3 个 32-bit 设备指针地址（偏移 36）         │
│ 0x30 │ scalars[0..3]      │ 16 B  │ 最多 4 个 32-bit 标量位模式（偏移 48）           │
│ 0x40 │ done               │  4 B  │ 完成标志字设备地址（如 0x10080，偏移 64；总 68B）│
└──────┴────────────────────┴───────┴──────────────────────────────────────────────────┘
```

源码基线为 `coralnpu@f9ab975c`。完成 [1.1 的后端骨架](01-toolchain-discovery.md) 后，这一节先读懂已有的设备调用约定，再用同一份头文件验证宿主打包。把这 68 字节弄清楚，后面的 Triton 入口才知道该从哪里取参数、往哪里写完成标志。

## 1. 这节课做什么

- **看一遍真实调用。** 宿主运行时准备参数，Coral 的 `_start` 把帧地址放进 `a0`，`kernel_entry()` 读参数、计算并通知完成。
- **核对参数的字节位置。** 把真实 `NcKernelArgs` 编译为 RV32 对象，提取其中的 68 字节，与教程宿主打包结果逐字节比较。
- **检查提交前的错误。** 用同一个宿主打包器拒绝第 5 个标量参数、未对齐的 `done` 和零 grid。

本节验证的是参数接口和打包。验收命令在宿主运行，不启动 Coral 设备。

## 2. 找到 Coral 设备端定义

芯片仓库在 `experiments/multicore/device/` 保存了可在 core0 使用的 ABI 定义。本节用其中的 `task_abi.h` 核对字段，用 `start.S` 对照栈、`a0` 和函数入口。2.5 节会为 Triton 标量 kernel 实现对应的入口包装。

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

### Step 2 确认宿主写入的参数

对 `scalar_copy(X, Y)`，宿主把 X、Y 的设备地址分别打包到 `bindings[0]` 和 `bindings[1]`。单核示例把 `core_id` 设为 0。执行单个 program 时，`program_id` 为 `{0, 0, 0}`，`grid` 为 `{1, 1, 1}`。下节验证给出包含这些字段的 C 实例，并逐字节对照宿主的打包结果。

### Step 3 看 Coral 设备入口如何使用参数

Coral 的 `_start` 建立栈，将核内帧地址 `0x00010000` 放入 `a0`，再调用 `kernel_entry()`。入口包装从 ABI 帧读取 X、Y 地址，调用 Triton 生成的标量函数。以 `scalar_copy` 为例，设备函数读取一个 i32 并写入 Y。返回后，入口先保证输出写入可见，再更新 `done` 对应的完成字。完整的启动汇编和包装代码在 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md)。

## 4. 测试与验证代码

在文档仓库顶层目录执行下面这一段（或先设置 `CORAL_DOCS` 指向文档仓库根目录、`CORAL_WORKSPACE` 指向代码工作区）。

```bash
set -euo pipefail
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
docs="${CORAL_DOCS:-$PWD}"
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

通过时输出四条 `PASS`。`v2.o` 是例子的 RV32 对象，`v2.bin` 是其中的 68 字节实物。例子的 `-1` 用来观察 32 位编码 `0xffffffff`。原有宿主回归 `test_v2_layout_and_capacity` 可在 [examples/test_suite.py](../../examples/test_suite.py) 中复查。

## 5. 排错及下一步

| 现象 | 先检查 |
| --- | --- |
| `offsetof` 或 `sizeof` 断言失败 | `task_abi.h` 是否来自当前设备分支。数组和字段顺序必须与设备端定义一致。 |
| 长度是 68，二进制内容仍不一致 | 是否用小端 32 位编码，以及 `bindings`、`scalars` 是否从偏移 36、48 开始。 |
| 帧已写入，设备读到空值 | 宿主是否写到了 core0 的参数帧，`_start` 是否用 `a0 = 0x00010000`。 |
| kernel 返回后等待超时 | 核对 `done` 指向共享槽、kernel 是否先写回并执行 fence，以及完成槽和 WFI。 |

布局与负例通过后，继续 [1.3 节的 CoralOptions 与 TTIR](03-frontend-options.md)。那一节只验证前端选项，无需设备启动。

---

## 导航

- 上一节：[1.1 节：从零接入 Triton Coral 后端骨架](01-toolchain-discovery.md)
- 下一节：[1.3 节：让正式 Coral 前端生成整数加法 TTIR](03-frontend-options.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

### 宿主快速自检

运行 [test_ch01_contract.py](../../examples/ch01/test_ch01_contract.py) 校验 ABI v2（68 B）/ v3（128 B）容量与 `DONE=0x10080` 无重叠契约：

```bash
python3 -B docs/codex/triton-coral/examples/ch01/test_ch01_contract.py
```
