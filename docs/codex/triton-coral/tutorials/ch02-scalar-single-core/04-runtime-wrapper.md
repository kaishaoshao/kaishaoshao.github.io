# 2.4 节：运行时入口包装与 ABI v2 绑定

## 1. 这节课做什么

把 2.3 的 `void scalar_copy(ptr, ptr)` 接到 Coral 核的启动入口。启动汇编设置栈和参数帧地址，C 包装按 ABI v2 读取两个设备指针，再把控制权交给 Triton 生成的函数。这节对应 `S1-02`。

## 2. 在 `third_party/coral/backend/runtime/` 放入设备入口

从 Triton 仓库根目录执行。ABI 头文件采用 [1.2](../ch01-skeleton/02-abi-contract.md) 已核过的芯片端定义。把它放到 backend 下让后续 AOT 编译自包含。

```bash
cd /home/kaikai/work/coral/triton-coral
mkdir -p third_party/coral/backend/runtime
cp ../coralnpu/experiments/multicore/device/task_abi.h third_party/coral/backend/runtime/
```

### A. 写 `runtime/start.S`

启动 PC 由加载器设置为 `_start`。每个核看到自己的 DTCM 局部地址，首章用 core0。`0x18000` 是栈的上界，RISC-V 栈向低地址增长。

```asm
.section .text.start,"ax",@progbits
.globl _start
.type _start,@function
_start:
  lui sp, 0x18
  lui a0, 0x10
  call kernel_entry
1:
  wfi
  j 1b
.size _start, .-_start
```

### B. 写 `runtime/entry.c`

`coral_kernel` 是包装函数调用的固定符号，2.5 链接时再绑定具体 kernel。ABI 中 `done` 是一个指向共享 SRAM 字的设备地址。入口校验版本和帧长，调用成功返回后执行 `fence rw,rw`，随后写 `1`。错误的版本在控制固件也要拒绝，设备入口的校验是第二道保护。

```c
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "RV32 only");
_Static_assert(sizeof(NcKernelArgs) == 68, "unexpected v2 frame size");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "unexpected v2 bindings");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "unexpected v2 done");

extern void coral_kernel(int32_t *x, int32_t *y);

void kernel_entry(const NcKernelArgs *args) {
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;

  coral_kernel((int32_t *)(uintptr_t)args->bindings[0],
               (int32_t *)(uintptr_t)args->bindings[1]);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
```

### C. 固定当前入口能调用的签名

在 `TritonCoralToLLVM.cpp` 的 `FuncLowering::matchAndRewrite()` 中，把下面这段插在已存在的 public/void 检查后面。它依赖 2.2 的 `isGlobalI32Pointer()`。固定签名可以避免错把只接受其他类型或参数数量的 LLVM 符号交给 C 入口。

```cpp
    ArrayRef<Type> inputs = op.getFunctionType().getInputs();
    if (inputs.size() != 2 || !isGlobalI32Pointer(inputs[0]) ||
        !isGlobalI32Pointer(inputs[1]))
      return rewriter.notifyMatchFailure(op, "expected two global i32 pointers");
```

本章的 `empty_kernel` 测试也声明 `X`、`Y` 两个参数。以后新增运行时标量或不同数量的指针时，要同时扩展形参检查、入口和帧绑定。

### 按寄存器跟踪一次调用

| 发生在哪里 | 参数如何流动 |
| --- | --- |
| `_start` | `lui sp, 0x18` 得到 `0x18000`，`lui a0, 0x10` 把 DTCM 帧地址 `0x10000` 放到第一个参数寄存器。 |
| `kernel_entry(args)` | 检查帧头后，把偏移 36、40 的两个槽读成设备指针，再按 RISC-V 调用约定把 X、Y 交给固定符号 `coral_kernel`。`uintptr_t` 做地址到指针的转换。2.5 在链接时把固定符号绑定到本次生成的 Triton 函数。 |
| kernel 返回后 | `fence rw,rw` 排序之前的数据写回与随后的完成字写入。`volatile` 完成写保留为实际访存。入口返回到 `_start` 后再进入 WFI。 |

控制端负责校验 `done` 所在区域并在启动前清零。设备 wrapper 校验失败时直接返回，可能到达 WFI，但完成字不会变成 1。2.7 因此同时检查完成字和 WFI。若改了实参数量，C 声明和 LLVM 函数签名要一起改，避免目标符号存在却传错寄存器。

## 3. 编译入口对象并检查 ABI

先单独编译 `entry.c`。这条命令只生成一个 RV32 对象，`-c` 让 clang 到此为止。

```bash
../coralnpu-compiler/out/llvm-zvt/install/bin/clang \
  --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 -mno-relax \
  -O2 -ffreestanding -c third_party/coral/backend/runtime/entry.c \
  -o /tmp/coral-ch02/entry.o
../coralnpu-compiler/out/llvm-zvt/install/bin/llvm-nm -u /tmp/coral-ch02/entry.o
```

预期看到 `U coral_kernel`。这表示包装函数已经编译完，仍需要链接器告诉它真正该调用哪个 kernel。用 `llvm-objdump -dr` 查看 `entry.o`，可以跟踪两次参数读取、调用、`fence` 和完成字写入。

再编译启动汇编。

```bash
../coralnpu-compiler/out/llvm-zvt/install/bin/clang \
  --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 -mno-relax \
  -c third_party/coral/backend/runtime/start.S -o /tmp/coral-ch02/start.o
../coralnpu-compiler/out/llvm-zvt/install/bin/llvm-nm -u /tmp/coral-ch02/start.o
```

预期看到 `U kernel_entry`。如果刚改了第 2 节 C 的 C++ 签名检查，运行 `./scripts/build-coral.sh` 更新扩展。设备 C 和汇编对象使用上面的 clang 命令独立编译。

## 4. 通过标准

- `start.o` 的未解析符号是 `kernel_entry`，能看到设置 `sp`、`a0` 的指令以及 `wfi`。`entry.o` 只引用 `coral_kernel`，由下一节在最终链接时解析。
- 包装函数从帧布局的 `bindings[0:2]` 取两个地址，先调用 `coral_kernel`，然后执行 `fence rw,rw` 并写完成字。版本或帧长校验失败的路径不调用 kernel。
- 保留 1.2 的帧编码检查。`S1.bad-abi` 的「启动次数不变」仍需 [2.7](07-core0-execution.md) 用真实控制固件验证。

下一节 [2.5 静态 ELF](05-static-elf.md) 将入口、包装和生成的 kernel 链成同一个文件。
