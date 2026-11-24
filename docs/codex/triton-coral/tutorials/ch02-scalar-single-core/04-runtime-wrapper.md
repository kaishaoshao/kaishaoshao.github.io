# 2.4 节：运行时入口包装与 ABI v2 绑定

## 1. 这节课做什么

把 2.3 的 `void scalar_copy(ptr, ptr)` 接到 Coral 核的启动入口。启动汇编设置栈和参数帧地址，C 包装按 ABI v2 读取两个设备指针，再把控制权交给 Triton 生成的函数。这节对应 `S1-02`。

## 2. 在 `third_party/coral/backend/runtime/` 放入设备入口

从 Triton 仓库根目录执行。ABI 头文件采用 [1.2](../ch01-skeleton/02-abi-contract.md) 已核过的芯片端定义。把它放到 backend 下让后续 AOT 编译自包含。

```bash
cd /home/kaikai/work/coral/triton-coral
rt=third_party/coral/backend/runtime
mkdir -p "$rt"
cp ../coralnpu/experiments/multicore/device/task_abi.h "$rt/"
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

`CORAL_KERNEL` 是 2.5 根据 Triton 编译元数据传入的符号。ABI 中 `done` 是一个指向共享 SRAM 字的设备地址。入口校验版本和帧长，调用成功返回后执行 `fence rw,rw`，随后写 `1`。错误的版本在控制固件也要拒绝，设备入口的校验是第二道保护。

```c
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

#ifndef CORAL_KERNEL
#error "CORAL_KERNEL must name the generated Triton function"
#endif

_Static_assert(sizeof(uintptr_t) == 4, "RV32 only");
_Static_assert(sizeof(NcKernelArgs) == 68, "unexpected v2 frame size");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "unexpected v2 bindings");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "unexpected v2 done");

extern void CORAL_KERNEL(int32_t *x, int32_t *y);

void kernel_entry(const NcKernelArgs *args) {
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;

  CORAL_KERNEL((int32_t *)(uintptr_t)args->bindings[0],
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
| `kernel_entry(args)` | 检查帧头后，把偏移 36、40 的两个槽读成设备指针，再按 RISC-V 调用约定把 X、Y 交给生成的 `CORAL_KERNEL`。`uintptr_t` 明确执行设备地址到指针的转换。 |
| kernel 返回后 | `fence rw,rw` 排序之前的数据写回与随后的完成字写入。`volatile` 完成写保留为实际访存。入口返回到 `_start` 后再进入 WFI。 |

控制端负责校验 `done` 所在区域并在启动前清零。设备 wrapper 校验失败时直接返回，可能到达 WFI，但完成字不会变成 1。2.7 因此同时检查完成字和 WFI。若改了实参数量，C 声明和 LLVM 函数签名要一起改，避免目标符号存在却传错寄存器。

## 3. 编译入口对象并检查 ABI

继续使用 2.3 的 `sdk`、`out` 和 `rt`。C++ 变更需要在 Triton 根目录重建插件。汇编和 C 入口是目标核资源，由 AOT 工具链独立编成 RV32 对象。

```bash
./scripts/build-coral.sh
.venv/bin/python "$out/compile_scalar.py" "$out/compiled"

"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -c "$rt/start.S" -o "$out/start.o"
"$sdk/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -ffreestanding -O2 -DCORAL_KERNEL=scalar_copy \
  -c "$rt/entry.c" -o "$out/entry.o"
"$sdk/bin/llvm-nm" -u "$out/start.o" "$out/entry.o"
"$sdk/bin/llvm-objdump" -dr "$out/start.o" "$out/entry.o"
```

## 4. 通过标准

- `start.o` 的未解析符号是 `kernel_entry`，能看到设置 `sp`、`a0` 的指令以及 `wfi`。`entry.o` 的未解析符号是 `scalar_copy`。
- 包装函数从帧布局的 `bindings[0:2]` 取两个地址，先调用 `scalar_copy`，然后执行 `fence rw,rw` 并写完成字。版本或帧长校验失败的路径不调用 kernel。
- 保留 1.2 的帧编码检查。`S1.bad-abi` 的「启动次数不变」仍需 [2.7](07-core0-execution.md) 用真实控制固件验证。

下一节 [2.5 静态 ELF](05-static-elf.md) 将入口、包装和生成的 kernel 链成同一个文件。
