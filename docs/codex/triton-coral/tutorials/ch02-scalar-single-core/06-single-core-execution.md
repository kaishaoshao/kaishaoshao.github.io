# 2.6 节：单核标量执行验证闭环（RTL 仿真器 / QEMU）

## 1. 这节课做什么

把 2.2–2.4 节生成的标量 LLVM IR 真正跑起来，检查设备内存读回的数值是否正确，完成第 2 章的端到端闭环。

本节提供两条验证路径，用同一组标量 kernel 检查 RV32 代码生成和结果。
- **路径 A（推荐，真实单核 RTL）**：用 `coralnpu` 的独立单核仿真器 `coral-rtl-sim` 直接加载并执行 ELF。
- **路径 B（纯软件快测，无需 RTL 构建）**：用 `qemu-riscv32` 在 Linux user-mode 下直接运行同一份 RV32 目标代码（与第 4/5/8 章参考测试保持一致），1 秒内回归全部标量算例。

| 回归用例 | 来源小节 | 验证目标 | 预期结果 |
| --- | --- | --- | --- |
| `scalar_copy` | 2.2 | 无掩码 `i32` 读写 | 输入 `-37` → 输出 `-37` |
| `scalar_add(DELTA=7)` | 2.3 | `constexpr` 特化与 32 位回绕 | `11 + 7 = 18`；`2147483645 + 7 = -2147483644` |
| `mask_offset_copy_f32` | 2.4 | `tt.addptr` + `mask/other` 防越界 | `cond=0` 传空指针绝不崩溃；`cond=1` 写回目标元素 |
| `scalar_sum_positive` | 2.4 | 动态 `scf.for` + `scf.if` | 输入 `[-3, 4, -1, 9, 5]` → 输出 `18` |
| `scalar_hypot_f32` | 2.4 | RV32F 浮点运算与 `fsqrt.s` | 输入 `3.0, 4.0` → 输出 `5.0` |

## 2. 路径 A：用独立单核 RTL 仿真器 `coral-rtl-sim` 直跑 ELF

`coralnpu` 的 `feat/coralnpu-sim` 分支提供了可直接接收 ELF 并检查 SRAM 符号值的单核 RTL 仿真器。首次使用在 `coralnpu` 目录构建一次：

```bash
./build-sim.sh --target rtl
```

### Step 1 写一个极简 C 测试入口：`/tmp/coral-ch02/rtl_main.c`

把输入、输出放在 ELF 数据段，方便仿真器直接按符号名读回：

```c
#include <stdint.h>

/* 声明由 Triton 生成的标量函数（来自 2.2 和 2.4 导出的 .ll 文件）。 */
extern void scalar_copy(int32_t *x, int32_t *y);
extern void scalar_sum_positive(int32_t *x, int32_t *y, int32_t n);

/* 1. 拷贝用例输入/输出（输出预填哨兵 1，证明确实被 kernel 改写）。 */
int32_t copy_in = -37;
int32_t copy_out = 1;

/* 2. 动态循环 + 条件分支用例输入/输出（若只做到 2.3，可先只保留 copy_in/copy_out）。 */
int32_t arr_in[5] = {-3, 4, -1, 9, 5};
int32_t sum_out = -999;

int main(void) {
  scalar_copy(&copy_in, &copy_out);
  scalar_sum_positive(arr_in, &sum_out, 5);

  /* 全部匹配返回 0，否则返回非零错误码。 */
  if (copy_out != -37) return 1;
  if (sum_out != 18) return 2;
  return 0;
}
```

### Step 2 链接并运行 `coral-rtl-sim`

从 `coralnpu` 只读提取仿真器自带的 `start.S` 和 `link.ld`（不改动芯片仓库工作树）：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"

git -C "$workspace/coralnpu" show feat/coralnpu-sim:utils/coral_sim/examples/start.S   > /tmp/coral-ch02/rtl-start.S
git -C "$workspace/coralnpu" show feat/coralnpu-sim:utils/coral_sim/examples/link.ld   > /tmp/coral-ch02/rtl-link.ld

# 将启动代码、测试 main 与 Triton 生成的 .ll 静态链成一个 ELF。
"$sdk/bin/clang"   --target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32   -O2 -mno-relax -msmall-data-limit=0 -ffreestanding -nostdlib   --ld-path="$sdk/bin/ld.lld"   -Wl,-T,/tmp/coral-ch02/rtl-link.ld   /tmp/coral-ch02/rtl-start.S /tmp/coral-ch02/rtl_main.c   /tmp/coral-ch02/scalar_copy.ll /tmp/coral-ch02/scalar_sum_positive.ll   -o /tmp/coral-ch02/scalar-rtl.elf

# 在真实单核 RTL 上执行并读回 SRAM 符号值。
"$workspace/coralnpu/out/coral-sim/bin/coral-rtl-sim"   /tmp/coral-ch02/scalar-rtl.elf --show copy_out:i32 --show sum_out:i32
```

预期终端输出：

```text
[程序返回] main() = 0
[SRAM] copy_out @ ... (i32): [-37]
[SRAM] sum_out  @ ... (i32): [18]
Exit status: 0; main returned 0
```

## 3. 路径 B：用 `qemu-riscv32` 跑全量标量回归（含回绕、FP32、Mask）

如果当前机器尚未编译 Verilator RTL，可以用 `qemu-riscv32`（Ubuntu/WSL 安装 `qemu-user`）配合极简 Linux-user 退出桩，1 秒内把 2.2–2.4 生成的全部 `.ll` 文件在真实 RV32IMF 指令集下跑一遍。

### Step 1 编写极简 RV32 Linux 退出桩：`/tmp/coral-ch02/qemu_start.S`

```asm
.section .text.start,"ax",@progbits
.globl _start
_start:
  /* Linux user-mode 已替进程设好栈指针 sp，直接调用 C 测试入口 main()。 */
  call main
  /* main 的返回值已在 a0 中；调用 RISC-V Linux exit_group 系统调用（a7 = 94）退出。 */
  li a7, 94
  ecall
```

### Step 2 编写全量标量断言测试：`/tmp/coral-ch02/qemu_main.c`

```c
#include <stdint.h>

extern void scalar_copy(int32_t *x, int32_t *y);
extern void scalar_add(int32_t *x, int32_t *y);
extern void mask_offset_copy_f32(float *x, float *y, int32_t idx, uint32_t cond);
extern void scalar_sum_positive(int32_t *x, int32_t *y, int32_t n);
extern void scalar_hypot_f32(float *x, float *y, float *out);

int main(void) {
  /* 1. 无掩码拷贝 */
  int32_t x1 = -37, y1 = 1;
  scalar_copy(&x1, &y1);
  if (y1 != -37) return 1;

  /* 2. 整数加法（DELTA=7）与 32 位回绕测试（2147483645 + 7 -> -2147483644） */
  int32_t x2 = 11, y2 = 0;
  scalar_add(&x2, &y2);
  if (y2 != 18) return 2;

  int32_t x_wrap = 2147483645, y_wrap = 0;
  scalar_add(&x_wrap, &y_wrap);
  if (y_wrap != (int32_t)((uint32_t)2147483645u + 7u)) return 3;

  /* 3. mask=0 时传空指针绝不触发段错误，且目标保持原值；mask=1 时正常拷贝 */
  float f_in[3] = {1.5f, 2.5f, 3.5f};
  float f_out[3] = {-1.0f, -1.0f, -1.0f};
  mask_offset_copy_f32((float *)0, (float *)0, 100, 0); /* 若误读 NULL 会立刻 SIGSEGV */
  mask_offset_copy_f32(f_in, f_out, 2, 1);
  if (f_out[2] != 3.5f || f_out[0] != -1.0f) return 4;

  /* 4. 动态 for 循环 + if 条件分支 */
  int32_t arr[5] = {-3, 4, -1, 9, 5}, sum = 0;
  scalar_sum_positive(arr, &sum, 5);
  if (sum != 18) return 5;

  /* 5. FP32 算术与硬件 sqrt */
  float a = 3.0f, b = 4.0f, h = 0.0f;
  scalar_hypot_f32(&a, &b, &h);
  if (h != 5.0f) return 6;

  return 0; /* 全部标量用例通过 */
}
```

### Step 3 编译并在 QEMU 中运行（同时覆盖 `-O2` 和 `-O0`）

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"

for opt in O2 O0; do
  "$sdk/bin/clang"     --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 -mno-relax     -"$opt" -ffreestanding -nostdlib     --ld-path="$sdk/bin/ld.lld" -Wl,-static,-e,_start     /tmp/coral-ch02/qemu_start.S /tmp/coral-ch02/qemu_main.c     /tmp/coral-ch02/scalar_copy.ll     /tmp/coral-ch02/scalar_add7.ll     /tmp/coral-ch02/mask_offset_copy_f32.ll     /tmp/coral-ch02/scalar_sum_positive.ll     /tmp/coral-ch02/scalar_hypot_f32.ll     -o "/tmp/coral-ch02/scalar-qemu-$opt.elf"

  qemu-riscv32 "/tmp/coral-ch02/scalar-qemu-$opt.elf"
  echo "PASS: scalar full regression ($opt)"
done
```

注意第 3 项测试：我们在 `cond = 0` 时故意传入了空指针 `(float *)0` 和非法索引 `100`！如果 2.4 节的 `LoadLowering` 没有把 `llvm.load` 放进 `scf.if` 分支里，QEMU 会在这里立刻报 `Segmentation fault`，从而直接验证掩码访存的安全性。

## 4. 本章收口与后续章节衔接

至此，你已经用纯粹的编译器主线打通了**完整的标量 Triton 语法 → RV32 LLVM IR → 静态 RV32 ELF → 仿真执行读回**闭环。

关于原本分散在底层集成中的两部分内容，已按职责归位到更合适的章节：
- **ELF32 `PT_LOAD` 段解析与 `.bss` 清零加载器**：放在 [第 4 章 4.1 节](../ch04-jit-runtime/01-driver-dispatch.md)（`runtime_elf.py`），随 `CoralUtils.load_binary()` 一起实现。
- **多级存储 DMA 与多核队列联调**：放在 [第 9 章](../ch09-single-core-memory/README.md) 与 [第 10 章](../ch10-multicore-rt/README.md)；已有宿主 AOT 打包与整机核验脚本仍保留在 [examples/ch02/check_pack.py](../../examples/ch02/check_pack.py) 与 [examples/ch02/check.py](../../examples/ch02/check.py) 供查阅。（`elf`/`pack`/`core0` 是 2.5 之后的检查点；骨架阶段会因 `make_elf()` 返回占位字节而失败，属预期。）

下一步进入 [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/00-abi-v2-program-context.md)，把单标量扩展到一维规则张量 Block 与三维逻辑 Grid。
