# 0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载

```text
CoralNPU 单核片上紧耦合内存物理布局（无硬件 Cache，全部由链接脚本与运行时精确规划）：

  ITCM (8 KiB 指令内存)                     DTCM (32 KiB 数据与栈内存)
  ┌──────────────────────────┐ 0x0000_0000  ┌────────────────────────────────────┐ 0x0001_0000
  │ _start (start.S 入口)    │              │ ABI 参数帧 (v2: 68B / v3: 128B)    │
  │ coral_kernel_entry       │              ├────────────────────────────────────┤ 0x0001_0080
  │ @your_triton_kernel      │              │ DONE 完成标志字 (4B, 执行完写 1)   │
  │ 静态链接的 libcoral_math │              ├────────────────────────────────────┤ 0x0001_0100
  │ (经 --gc-sections 裁剪)  │              │ .data / .bss / 静态缓冲预留区      │
  ├──────────────────────────┤              ├────────────────────────────────────┤ 0x0001_2000
  │ nop 填充对齐 (256B 边界) │              │ 20 KiB 张量数据池 (Core0RtlTransport)│
  └──────────────────────────┘ 0x0000_2000  ├────────────────────────────────────┤ 0x0001_7000
                                            │ 4 KiB 硬件栈 (sp 从 0x18000 向下长)│
                                            └────────────────────────────────────┘ 0x0001_8000
```

> **适用章节**：第 1–4 章（ABI 帧、启动汇编、静态 ELF、AOT 打包、JIT 运行时）与第 8 章（裸机 FP32 启动）。想从零理解 ABI、寄存器分工、函数栈帧与 v2/v3 参数帧演进，可先看 [0.8 节：ABI、调用约定、栈帧与跨端参数帧基础概念](08-abi-stack-frame-basics.md)。

Triton 后端生成的不是在 Linux 进程里跑的普通程序，而是直接装载到 Coral NPU 紧耦合内存（ITCM/DTCM）的**裸机静态 RV32 ELF**。理解以下底层机制，能帮你快速定位 90% 的链接与设备执行故障。

## 1. RV32IMF 指令集与 ILP32 调用约定

- **ISA 与 ABI 各自独立**：
  - `-march=rv32imf` 表示允许生成 32 位基础整数（`I`）、整数乘除（`M`，如 `mul`/`mulhu`）和单精度浮点（`F`，如 `flw`/`fadd.s`/`fsw`）指令。
  - `-mabi=ilp32` 表示 `int`/`long`/`pointer` 均为 32 位，且采用**软浮点调用约定**（浮点参数通过整数寄存器 `a0–a7` 传递，而不是 `fa0–fa7`）。这让 C 包装层可以用统一的 32 位整数槽位和函数指针接口对接各类 kernel。
- **关键寄存器约定**：
  - `a0`–`a7`：前 8 个函数参数寄存器（超出的压栈）；`a0`/`a1` 兼作返回值。
  - `sp`：栈指针，**16 字节对齐**，向低地址增长（Coral DTCM 栈顶设在 `0x00018000`）。
  - `ra`：返回地址寄存器，`ret` 等价于 `jalr zero, 0(ra)`（机器码 `0x00008067`）。
  - `s0`–`s11`：被调用者保存（callee-saved）寄存器。
- **禁用链接器松弛（`-mno-relax` / `--no-relax`）**：裸机小地址模型下关闭松弛可避免意外的 `gp` 全局指针相对寻址依赖。

## 2. 裸机启动汇编（`_start`）与浮点状态

设备复位置位 PC 到 `_start` 时没有操作系统，启动代码只需做四件事：

```asm
.section .text.start,"ax",@progbits
.globl _start
_start:
  lui sp, 0x18        # 设置栈顶 sp = 0x00018000
  lui a0, 0x10        # 将 DTCM 固定 ABI 帧地址 0x00010000 放入第 1 参数寄存器 a0
  # 若 kernel 使用 RV32F 浮点指令（如第 6.4 节），还需开启 mstatus.FS 并清空 fcsr：
  # li t0, 0x6000
  # csrs mstatus, t0
  # fscsr zero
  call kernel_entry   # 进入 C 包装层解析参数并调用 Triton 生成的 kernel
1:
  wfi                 # 等待中断/停核，控制核据此确认执行结束
  j 1b
```

## 3. 跨端 ABI 帧契约、内存屏障与完成发布

宿主运行时把参数帧放到 Coral 核内 DTCM 的 `0x00010000`。Coral 入口按下面的二进制结构读取参数。

| 版本 | 大小 | 指针槽 `bindings` | 标量槽 `scalars` | 引入章节 | 关键校验字段 |
| --- | ---: | ---: | ---: | --- | --- |
| **ABI v2** (`NcKernelArgs`) | 68 B | 3 槽（偏移 36） | 4 槽（偏移 48） | 第 1–3 章 | `abi==2, size==68`，`done` 在偏移 64 |
| **ABI v3** (`NcKernelArgsV3`) | 128 B | 8 槽（偏移 48） | 12 槽（偏移 80） | 第 4 章 | `abi==3, size==128`，显式 `binding_count`/`scalar_count`，`done` 在偏移 44 |

- **两个版本共享坐标偏移**：`program_id[3]` 都在偏移 8、`grid[3]` 都在偏移 20，因此第 3 章的坐标读取逻辑在升级 v3 后可直接复用。
- **编译期自检**：C 包装层通过 `_Static_assert(sizeof(...) == ...)` 和 `offsetof(...)` 在编译期锁死布局，防止宿主 Python `struct.pack("<I", ...)` 与设备 Clang 结构对齐不一致。
- **可见性与完成发布**：kernel 返回后必须按以下严格顺序发布完成信号：

```c
__asm__ volatile("fence rw,rw" ::: "memory");
*(volatile uint32_t *)(uintptr_t)args->done = 1u;
```

  - `fence rw,rw` 保证所有数据写回在硬件总线上先于完成字可见；
  - `volatile` 防止编译器把对完成槽的写入优化或重排；
  - 控制核同时检查“完成字 == 1”与“核进入 WFI”，若 `abi`/`size` 校验失败直接返回，核虽会进入 WFI 但完成字保持 `0`，从而被控制端识别为异常。

## 4. 链接脚本（`link.ld`）与 ELF32 装载

Coral 核内地址布局通过 `link.ld` 精确约束：
- `MEMORY`：`ITCM (rx)` 位于 `0x00000000`（8 KiB）；`DATA (rw)` 位于 `0x00010100`（`0x6f00` 字节，避开前 256B 参数区 `0x10000–0x100FF` 和顶部 4 KiB 栈区 `0x17000–0x18000`）。
- `PHDRS`：显式定义 `text`（`PT_LOAD FLAGS(5)` = `R E`）与 `data`（`PT_LOAD FLAGS(6)` = `R W`），供打包器/加载器检查段权限和地址范围。
- `KEEP(*(.text.start))` 与 `ENTRY(_start)`：防止链接器垃圾回收入口段，并保证 ELF 入口地址为 `0x0`。
- **`.text` 尾部 NOP 填充的字节序陷阱**：
  - RV32 `nop`（`addi x0, x0, 0`）的小端机器码是 `0x00000013`（低地址到高地址字节为 `13 00 00 00`）。
  - LLD / GNU ld 的 `FILL(0x13000000)` 按**大端字节序**解释 32 位字面量，所以写成 `0x13000000` 才会输出正确的小端 `nop`！
  - `. = ALIGN(256);` 只补齐到下一个 256 字节边界（若已对齐则填 0 字节）；若硬件预取需要强制安全垫，应在对齐前显式加 `. += 256;`。
- **`PT_LOAD` 与 `.bss` 补零**：ELF 中 `.bss (NOLOAD)` 不占文件体积，表现为该段的 `p_memsz > p_filesz`。第 4.1 章的 `runtime_elf.py` 加载器（以及 `examples/ch02/check_pack.py` 参考打包器）装载时，必须把 `[p_filesz, p_memsz)` 区间显式清零。

### 常用检查命令

```bash
llvm-readelf -h -l kernel.elf            # 检查 ELF32 / RISC-V / Entry=0x0 / PT_LOAD 地址与权限
llvm-nm -n kernel.elf                    # 核对 _start、kernel_entry、目标 kernel 符号地址
llvm-objdump -d -M no-aliases kernel.elf # 查看真实机器码编码与指令
```

延伸阅读：[RISC-V Unprivileged ISA](https://docs.riscv.org/reference/isa/v20250508/unpriv/intro.html) · [RISC-V ELF psABI](https://github.com/riscv-non-isa/riscv-elf-psabi-doc)。

下一步学习 [0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](05-rvv-zvt-and-numerics.md)。

---

## 导航

- 上一节：[0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](03-structured-ir-linalg-bufferization.md)
- 下一节：[0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](05-rvv-zvt-and-numerics.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
