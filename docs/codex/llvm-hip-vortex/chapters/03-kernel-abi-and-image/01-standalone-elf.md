# L03.1 独立 ELF 执行、check_store42.S 解剖与故障定位

一上来就用 SDK 启动，会把两个问题搅在一起：**新 LLVM 生成的设备机器码对不对**，以及 **host 参数区、wrapper、加载器对不对**。这一节先用 25 行裸机汇编 `check_store42.S` 把变量隔离成只有一个，完成第 0～1 级能力的最小闭环。

## 一、`check_store42.S` 逐行解剖

完整夹具见 [`examples/l03/check_store42.S`](../../examples/l03/check_store42.S)；下方是**加了逐行批注的版本**，需要复制粘贴时请用夹具文件本身：

```asm
#include "VX_types.h"
.section .text
.option norelax                 # 禁用链接器松弛，保证反汇编与手写指令一一对应
.globl _start
.type _start, @function
_start:
    la sp, .Lstack_top          # 1. 建立 4KB 栈（绕过 vx_start.S，必须自己设 sp）
    la a0, .Lresult             # 2. 按 RV64 ABI 将输出指针放进 a0
    li t0, -1                   #    先把输出槽写成哨兵 -1，防止 0 值碰巧通过
    sw t0, 0(a0)
    call _Z7store42Pi           # 3. 直接调用新 LLVM 23 编译出的 C++ 修饰符号
    la t0, .Lresult
    lw t1, 0(t0)
    li t2, EXPECTED_STORE       # 4. 与编译期宏 EXPECTED_STORE（42 或 43）异或求退出码
    xor a0, t1, t2
    snez a0, a0                 #    相等 -> a0=0；不等 -> a0=1
    li t0, VX_MEM_IO_EXIT_CODE  #    写 SimX MMIO 退出码寄存器
    sw a0, 0(t0)
    .insn r 0x0b, 7, 0, x0, x0, x0   # wsync（仅作最小启动脚手架，不计作指令支持）
    .insn r 0x0b, 0, 0, x0, x0, x0   # tmc 0 停机
.size _start, .-_start

.section .bss
.p2align 4
.Lresult:  .zero 4
.p2align 4
.Lstack:   .zero 4096
.Lstack_top:
```

**关键观察**：这里之所以不需要参数区，是因为单指针场景下 `a0` 直接就是 `int* out`；一旦 kernel 变成 `vecadd(a, b, c, n)`，就必须像 [L03.2](02-kentry-wrapper-and-abi.md) 那样把 `a0` 变成“参数区指针”。

## 二、自包含编译、链接与 42/43 双镜像实测

以下命令全部使用本仓库 [`examples/l03/`](../../examples/l03/)，同一份 `store42.o` 链接出期望 42 与期望 43 两份 ELF：

```bash
root=/home/kaikai/vortex-word
docs=/home/kaikai/private/kaishaoshao.github.io/docs/codex/llvm-hip-vortex
llvm_bin="$root/build/llvm/bin"
simx="$root/vortex/build64/sim/simx/simx"
mkdir -p "$root/artifacts/tutorial/l03"
out=$(mktemp -d "$root/artifacts/tutorial/l03/direct-elf-XXXXXX")

# 1. 新 LLVM 23 编译 store42.hip -> store42.o
"$llvm_bin/clang" -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-feature +zicsr -target-feature +zifencei -target-feature +zicond -target-feature +xvortex \
  -target-abi lp64d -x hip -fcuda-is-device -emit-llvm -O2 \
  "$docs/examples/l03/store42.hip" -o "$out/store42.ll"
"$llvm_bin/llc" -mtriple=riscv64 -mcpu=vortex -target-abi=lp64d \
  -filetype=obj "$out/store42.ll" -o "$out/store42.o"

# 2. 用同一 store42.o 分别链接期望 42 与期望 43 两份 ELF
for expect in 42 43; do
  "$llvm_bin/clang" --target=riscv64-unknown-elf -march=rv64imfd -mabi=lp64d \
    -I"$root/vortex/build64/sw" -DEXPECTED_STORE="$expect" \
    -c "$docs/examples/l03/check_store42.S" -o "$out/entry-$expect.o"
  "$llvm_bin/ld.lld" -m elf64lriscv --no-relax -Ttext=0x80000000 --entry=_start \
    "$out/entry-$expect.o" "$out/store42.o" -o "$out/store42-expect-$expect.elf"
done

# 3. 核对 ELF 头、装载段、入口符号，再跑 SimX
"$llvm_bin/llvm-readelf" -h -l -s "$out/store42-expect-42.elf"
"$llvm_bin/llvm-objdump" -d "$out/store42-expect-42.elf" | rg -A12 '<_start>'

(
  cd "$out" || exit 1
  timeout 30s "$simx" "$out/store42-expect-42.elf"; printf 'expect42 exit=%d\n' "$?"
  timeout 30s "$simx" "$out/store42-expect-43.elf"; printf 'expect43 exit=%d\n' "$?"
)
```

2026-11-19 实测与 2026-11-20 复跑一致：`expect42` 退出 `0`，`expect43` 退出 `1`。

## 三、四步故障定位顺序

| 位置 | 检查命令 | 必须满足的条件 |
|---|---|---|
| 1. 装载 | `llvm-readelf -h -l` | `ET_EXEC`、`e_entry == _start` 且落在带 `X` 权限的 `PT_LOAD` 内 |
| 2. 启动 | `llvm-objdump -d` | `_start` 正确初始化 `sp` 与 `a0`（未被松弛改写） |
| 3. 调用 | 反汇编 `_Z7store42Pi` | 确实对 `0(a0)` 写了 `42` 并 `ret` 返回 `ra` |
| 4. 退出 | 42/43 双镜像 | 期望 42 退出 0、期望 43 退出 1（证明校验逻辑本身有效） |

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 只跑期望 42、不跑期望 43 | 校验代码写坏或永远返回 0 时也会假绿 |
| 把 `--entry` 直接设成 `_Z7store42Pi` | 跳过建栈与参数准备，`ret` 后 PC 飞掉 |
| 去掉 `--no-relax` | 链接器改写指令序列，导致源码与反汇编对不上 |

## 这一节的产出

- 两份共享 `store42.o` 的 ELF、`readelf`/`objdump` 摘录、以及 0/1 对照退出码。

---

[上一节 · L02.3](../02-riscv-target-and-mc/03-intrinsic-builtin-isel.md) · [本章目录](README.md) · [下一节 · L03.2](02-kentry-wrapper-and-abi.md)
