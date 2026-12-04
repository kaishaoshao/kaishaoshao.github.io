# 3.2 节：Block 按 Lane 掩码防越界与显式 other 语义

## 1. 这节课做什么

一维 Block 中最容易出硬件/内存安全 Bug 的地方是**尾块掩码**。以 `masked_other` 为例：输入 `X` 只有 `N=3` 个元素，但 `BLOCK=16`，且 `tl.store` **没有 mask**：

```python
@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    # 只有 lane 0..2 允许读 X；lane 3..15 绝不能碰内存 X，直接产出 other=7！
    x = tl.load(X + offs, mask=offs < N, other=7)
    # store 没有 mask：全部 16 个 lane 都会写入 Y，因此 Y = [X[0], X[1], X[2], 7, 7, ..., 7]。
    tl.store(Y + offs, x)
```

### 本节要写哪些文件

| 位置 | 要写的代码 |
| --- | --- |
| `third_party/coral/unittest/L03/compile_masked_other.py` | 第 3 节的完整 Triton kernel 和编译测试。 |
| `/tmp/coral-ch03/mask_driver.c` | 第 4 节的结果断言，分别运行部分有效掩码和全假掩码。 |
| `/tmp/coral-ch03/qemu_start.S` | 第 4 节的 RV32 测试入口，3.3 也会用到。 |

编译器实现已在前两节完成。[3.1 的 `BlockLowering.cpp`](01-vector-add-loop.md#312-新建-blockloweringcpp) 通过 `mapValue` 传递每个 lane 的 mask 与 other，[2.4 的 `LoadLowering`](../ch02-scalar-single-core/04-full-scalar-and-scf.md) 在 mask 为真时读内存，为假时产出 other。本节新增的是一个把这两层串起来的语义测试。对 `masked_other`，load 有 mask，store 写满整个 BLOCK，因此尾部必须写入 7。

## 2. 追踪 3.1 + 2.4 如何自动保护被屏蔽的 Lane

在 [3.1 节](01-vector-add-loop.md) 的 `scalarize1DBlocks` 配合 [2.4 节](../ch02-scalar-single-core/04-full-scalar-and-scf.md) 的 `LoadLowering`/`StoreLowering` 下，`masked_other` 会经历两步完全透明的降级：

### 第一步：`scalarize1DBlocks` 把张量转成 `scf.for` 内的标量 `tt.load` / `tt.store`

```mlir
scf.for %lane = %c0 to %c16 step %c1 : i32 {
  %ok = arith.cmpi slt, %lane, %N : i32
  %src = tt.addptr %X, %lane : !tt.ptr<i32>, i32
  // 注意：tt.load 携带了 %ok 和 %c7，而 tt.store 没有 mask！
  %val = tt.load %src, %ok, %c7 : !tt.ptr<i32>
  %dst = tt.addptr %Y, %lane : !tt.ptr<i32>, i32
  tt.store %dst, %val : !tt.ptr<i32>
}
```

### 第二步：2.4 节的 `LoadLowering` 把 `tt.load` 包进 `scf.if`，再由 `SCFToControlFlow` 降为条件跳转

```mlir
%val = scf.if %ok -> (i32) {
  // 只有 %ok == true（lane 0..2）才会真正执行 llvm.load！
  %loaded = llvm.load %src_llvm {alignment = 1 : i64} : !llvm.ptr -> i32
  scf.yield %loaded : i32
} else {
  // lane 3..15 不访问 X，直接产出 7。
  scf.yield %c7 : i32
}
// store 没有 mask，在 if 合流（LLVM phi 节点）后无条件写出全部 16 项。
llvm.store %val, %dst_llvm {alignment = 1 : i64} : i32, !llvm.ptr
```

> **核心安全铁律**：如果错误地把 masked load 降成“先无条件 `llvm.load` 再 `llvm.select %ok, %loaded, 7`”，即使最终结果里 lane `3..15` 看起来也是 `7`，硬件在 lane `3..15` 仍然触发了越界物理读（在受保护内存区或只读窗口边界会直接引发总线故障或段错误）！

## 3. 编译 `masked_other` 并保存 LLVM IR

先通过 3.1 的 `compile_vector_add.py`。将下方代码保存为 `third_party/coral/unittest/L03/compile_masked_other.py`，然后在 `triton-coral` 根目录运行。

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    val = tl.load(X + offs, mask=offs < N, other=7)
    tl.store(Y + offs, val)


source = ASTSource(
    masked_other,
    {"X": "*i32", "Y": "*i32", "N": "i32"},
    constexprs={"BLOCK": 16},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "masked_other.ll").write_text(compiled.asm["llir"], encoding="utf-8")
print("PASS: masked_other LLVM IR generated")
```

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/compile_masked_other.py
```

## 4. 在 QEMU 上检查尾块和全假掩码

将下面的驱动保存为 `/tmp/coral-ch03/mask_driver.c`。第一个用例读三个元素，核对后面 13 个元素都填入 7。第二个用例传入空指针和 `N=0`，核对 16 个输出都填入 7。每次运行都检查输出尾部的哨兵。

```c
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

extern void masked_other(const int32_t *x, int32_t *y, int32_t n,
                         const NcKernelArgs *ctx);

int main(void) {
  static const NcKernelArgs ctx = {
      .abi = NC_KERNEL_ABI, .size = sizeof(NcKernelArgs), .grid = {1, 1, 1},
  };
  const int32_t x[3] = {11, -2, 35};
  int32_t y[17];

  for (int i = 0; i < 17; ++i)
    y[i] = -999;
  masked_other(x, y, 3, &ctx);
  for (int i = 0; i < 16; ++i)
    if (y[i] != (i < 3 ? x[i] : 7))
      return 1;
  if (y[16] != -999)
    return 2;

  for (int i = 0; i < 17; ++i)
    y[i] = -999;
  masked_other(NULL, y, 0, &ctx);
  for (int i = 0; i < 16; ++i)
    if (y[i] != 7)
      return 3;
  if (y[16] != -999)
    return 4;

  return 0;
}
```

将退出桩保存为 `/tmp/coral-ch03/qemu_start.S`，3.3 也会复用它。

```asm
.section .text.start,"ax",@progbits
.globl _start
_start:
  call main
  li a7, 94
  ecall
```

在 `triton-coral` 根目录执行。QEMU 的退出码为 0 时才会打印 PASS。

```bash
sdk=../coralnpu-compiler/out/llvm-zvt/install
"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -O0 -ffreestanding -nostdlib --ld-path="$sdk/bin/ld.lld" \
  -Wl,-static,-e,_start -I third_party/coral/backend/runtime \
  /tmp/coral-ch03/qemu_start.S /tmp/coral-ch03/mask_driver.c \
  /tmp/coral-ch03/masked_other.ll -o /tmp/coral-ch03/mask-qemu.elf &&
qemu-riscv32 /tmp/coral-ch03/mask-qemu.elf &&
echo "PASS: masked_other tail, null input and output guard"
```

接下来在同一个 core0 上顺序执行多个逻辑 program。[3.3 节：顺序执行逻辑 Grid](03-sequential-multi-program.md)
