# 0.8 节：ABI、调用约定、栈帧与跨端参数帧基础概念

```text
新手最容易混淆的“三个概念”，在 CoralNPU 里各司其职、互不冲突：

  1. ILP32 调用约定 (psABI)    —— CPU 内部“函数调用函数”怎么传参（寄存器 a0–a7 / 返回值 / ra）
  2. 硬件栈帧 (Stack Frame)    —— DTCM 顶部 0x17000–0x18000，每次函数调用时由 sp 向下动态开/收
  3. 跨端参数帧 (ABI v2 / v3)  —— DTCM 固定 0x10000，宿主 Python 打包、设备入口 kernel_entry 拆包
```

> **适用章节**：全书第 1–4 章（尤其是 2.5–2.6 裸机启动与 ELF、3.0 `program_id` 上下文读取、4.1–4.2 `runtime_elf` 与 ABI v3 升级）。与 [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](04-riscv-rv32-abi-elf.md) 配套阅读：0.4 偏“工具链与链接装载实操”，本节从零拆解 **ABI、寄存器、栈帧与跨端参数帧** 的底层原理。

在写 Triton Coral 后端时，“ABI”这个词会反复出现，甚至在 1–4 章里还会看到 ABI v2、ABI v3 的版本演进。本节用图解 + 真实 RV32 Clang 反汇编 + 可直接运行 Python/C 对账脚本，把**函数栈帧**和**跨端参数帧**一次性讲透。

---

## 1. 什么是 ABI？它和 API、ISA 有什么区别？

| 概念 | 全称 | 约定对象 | 发生在哪一层 | 举例 |
| --- | --- | --- | --- | --- |
| **API** | Application Programming Interface | **源码级**：人和编译器/库函数之间的调用写法 | 高级语言 / 头文件 | `void vector_add(int *x, int *y, int *z, int n);` |
| **ISA** | Instruction Set Architecture | **指令级**：软件与硬件 CPU 之间有哪些指令和寄存器 | 机器码 / 硬件解码 | `rv32imf`（32 位整数 + 乘除 + 单精度浮点） |
| **ABI** | Application Binary Interface | **二进制级**：编译好的 `.o`/ELF、宿主与设备之间如何**按字节和寄存器**对接 | 目标文件 / 运行时 / 硬件 | `-mabi=ilp32`、`NcKernelArgs`（68 B）、`NcKernelArgsV3`（128 B） |

一句话总结：
- **API 管“名字和参数怎么写”**；
- **ISA 管“CPU 能执行哪些指令”**；
- **ABI 管“编译成二进制后，字节放哪个偏移、参数放哪个寄存器、谁负责保存寄存器、栈怎么对齐”**。

只要**调用方**和**被调用方**对 ABI 的理解差 4 个字节，程序在编译期可能完全不报错，但一跑到硬件上就会读出垃圾数据、破坏指令内存或直接卡死。

---

## 2. 一张图看清 CoralNPU 片上内存中的“三块区域”

CoralNPU 默认配置是 **8 KiB ITCM**（指令内存）+ **32 KiB DTCM**（数据内存），没有硬件 Cache，也没有 MMU（虚拟内存保护）：

```text
  ITCM (8 KiB, R+X)                         DTCM (32 KiB, R+W)
  ┌──────────────────────────┐ 0x0000_0000  ┌──────────────────────────────────────┐ 0x0001_0000
  │ _start (start.S)         │              │ [3] 跨端任务参数帧 (ABI v2 / v3)      │
  │ kernel_entry (entry.c)   │              │     v2: 68 B / v3: 128 B             │
  │ @your_triton_kernel      │              ├──────────────────────────────────────┤ 0x0001_0080
  │ 静态链接的 math/runtime  │              │ done 完成标志槽 (4 B, 结束时写 1)     │
  ├──────────────────────────┤              ├──────────────────────────────────────┤ 0x0001_0100
  │ 0x00000013 (nop) 对齐填充 │              │ .rodata / .data / .bss / 静态预留区   │
  └──────────────────────────┘ 0x0000_2000  ├──────────────────────────────────────┤ 0x0001_2000
                                            │ 宿主分配的张量 I/O 数据池 (20 KiB)     │
                                            │   (X, Y, Z 等 DeviceBuffer 放这里)    │
                                            ├──────────────────────────────────────┤ 0x0001_7000
                                            │ [2] 硬件栈区 (4 KiB, sp 向下生长 ↓)   │
                                            │     caller 栈帧 -> helper 栈帧 -> ... │
                                            └──────────────────────────────────────┘ 0x0001_8000 (初始 sp)
```

> **关键认知**：默认 32 KiB DTCM 扣除顶部 4 KiB 栈区（`0x17000–0x18000`）和底部 4 KiB 运行时/静态数据区（`0x10000–0x11000`）后，理论可给 tile 使用的最大片上预算是 **24 KiB**；单核参考传输层 `rtl_transport.py` 保守使用 `[0x12000, 0x17000)` 共 **20 KiB**。**硬件栈向下长时没有任何越界保护**，一旦溢出就会悄悄覆盖 `0x16FFF` 附近的张量数据。

---

## 3. RISC-V ILP32 调用约定：寄存器分工

`-mabi=ilp32` 的名字拆开看就是：
- **`i`**：`int` 32 位；
- **`l`**：`long` 32 位；
- **`p`**：pointer 32 位；
- 没有后缀 `f`/`d`：采用**软浮点调用约定**——哪怕函数参数是 `float`，在函数边界也走整数寄存器 `a0–a7`（而不是 `fa0–fa7`），所以即便开了 `-march=rv32imf` 允许内部用 `fadd.s`/`fmul.s` 计算，参数传递依然全部走 `a0–a7`。

| 寄存器 | ABI 别名 | 用途 | 谁负责保存（Caller vs Callee） |
| --- | --- | --- | --- |
| `x0` | `zero` | 恒为 `0`（写入无效） | — |
| `x1` | `ra` | 返回地址（Return Address），`call` 自动写入、`ret` 跳回这里 | **Caller-saved**（但非叶子函数会再 `call` 别人，所以自己必须先存进栈） |
| `x2` | `sp` | 栈指针（Stack Pointer），**必须保持 16 字节对齐**，向低地址增长 | **Callee-saved**（函数返回时 `sp` 必须恢复到进入前的值） |
| `x3` / `x4` | `gp` / `tp` | 全局指针 / 线程指针（Coral 裸机禁用松弛 `--no-relax`，不使用 `gp`） | 特殊 |
| `x5–x7, x28–x31` | `t0–t6` | 临时寄存器（Temporary），表达式求值随用随弃 | **Caller-saved**（调子函数后值可能被改写） |
| `x8–x9, x18–x27` | `s0–s11` | 保存寄存器（Saved），跨函数调用保留的局部变量 | **Callee-saved**（用之前必须压栈，返回前必须弹出） |
| `x10–x17` | `a0–a7` | **前 8 个参数**（超出的压在调用者栈顶）；`a0`/`a1` 同时作返回值 | **Caller-saved** |

> **Caller-saved vs Callee-saved 记忆口诀**：
> - **调用者保存（`t*`, `a*`, `ra`）**：子函数可以随便用、随便踩；如果父函数调用完还想用某个 `t0` 或 `a1`，父函数自己先存起来。
> - **被调用者保存（`s*`, `sp`）**：子函数想用 `s0` 之前，必须在自己开头（Prologue）保存到栈里，返回前（Epilogue）原样恢复，让父函数感觉 `s0` 没变过。

---

## 4. 什么是栈帧（Stack Frame）？用真实 RV32 汇编看懂它

**栈帧（Stack Frame）**就是**一次函数调用期间**在栈上临时切出的一小块私有空间，用来放：
1. 需要保存的 `ra`（如果这个函数还要调别的函数）；
2. 这个函数打算借用的 callee-saved 寄存器 `s0–s11`；
3. 寄存器装不下的局部变量（**Spill / 溢出槽**）或局部数组；
4. 传给下一级子函数的**第 9 个及以上参数**（`a0–a7` 装不下时放栈上）。

### 4.1 叶子函数 vs 非叶子函数（锁定 LLVM 24 Clang 实测）

用 CoralNPU 锁定的 RV32 Clang 编译下面两个函数：

```c
int leaf(int a, int b) {
  return a + b;
}

int helper(int);

int caller(int a, int b, int c, int d, int e, int f, int g, int h, int i, int j) {
  int x = helper(a);
  return x + b + c + d + e + f + g + h + i + j;
}
```

编译命令：
```bash
clang --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 -O2 -S f.c -o -
```

实际生成的 RV32 汇编（完整保留函数指令，省略伪指令）：

```asm
leaf:                       # 叶子函数：不调用别人，只用 2 个参数 (a0, a1)
    add  a0, a1, a0         # 结果直接写进返回值寄存器 a0
    ret                     # 等价于 jalr zero, 0(ra) —— 0 字节栈帧！

caller:                     # 非叶子函数：10 个参数 + 调用 helper()
    # --- Prologue（函数序言：开栈帧 + 保存 ra 与 s0–s8）---
    addi sp, sp, -48        # 向下分配 48 B 栈帧（16 B 对齐：48 % 16 == 0）
    sw   ra, 44(sp)         # 保存返回地址 ra（因为下面的 call helper 会覆盖 ra）
    sw   s0, 40(sp)         # 保存 s0–s8（共 9 个 callee-saved 寄存器 × 4 B = 36 B）
    sw   s1, 36(sp)
    sw   s2, 32(sp)
    sw   s3, 28(sp)
    sw   s4, 24(sp)
    sw   s5, 20(sp)
    sw   s6, 16(sp)
    sw   s7, 12(sp)
    sw   s8, 8(sp)
    # --- 搬运需要跨越 call helper 存活的参数 ---
    mv   s0, a7             # a1–a7 是 caller-saved，调 helper 后可能被踩，
    mv   s1, a6             # 所以先挪进 callee-saved 寄存器 s0–s6！
    mv   s2, a5
    mv   s3, a4
    mv   s4, a3
    mv   s5, a2
    mv   s6, a1
    lw   s7, 52(sp)         # 第 10 个参数 j：在父函数留出的栈槽（原 sp + 4）
    lw   s8, 48(sp)         # 第 9 个参数 i：在父函数留出的栈槽（原 sp + 0）
    # --- 真正发起子调用 ---
    call helper             # 参数 a 已在 a0；返回值写回 a0
    # --- 求和（省略中间配对加法顺序差异外与源码一致）---
    add  s5, s5, s6
    add  s3, s4, s3
    add  s1, s2, s1
    add  s3, s5, s3
    add  s0, s1, s0
    add  s0, s3, s0
    add  s0, s0, s8
    add  a0, s7, a0
    add  a0, s0, a0
    # --- Epilogue（函数尾声：按原位恢复 + 收回栈帧 + 返回）---
    lw   ra, 44(sp)
    lw   s0, 40(sp)
    lw   s1, 36(sp)
    lw   s2, 32(sp)
    lw   s3, 28(sp)
    lw   s4, 24(sp)
    lw   s5, 20(sp)
    lw   s6, 16(sp)
    lw   s7, 12(sp)
    lw   s8, 8(sp)
    addi sp, sp, 48         # 恢复进入前的 sp
    ret
```

### 4.2 画出 `caller` 执行时的栈帧内存图

```text
  高地址
  ┌─────────────────────────┐
  │ 父函数的其它栈内容       │
  ├─────────────────────────┤ sp + 52  (进入前 sp + 4)  第 10 个参数 j（由父函数压入）
  │  arg 10 (j)         4 B │
  ├─────────────────────────┤ sp + 48  (进入前 sp + 0)  第 9 个参数 i（由父函数压入）
  │  arg 9  (i)         4 B │
  ╠═════════════════════════╣ ◄── 进入 caller 时的 sp（假设已 16 B 对齐）
  │  saved ra           4 B │ sp + 44
  ├─────────────────────────┤
  │  saved s0           4 B │ sp + 40
  │  saved s1           4 B │ sp + 36
  │  ...                    │   ...    (9 个 s 寄存器共 36 B)
  │  saved s8           4 B │ sp + 8
  ├─────────────────────────┤
  │  16 B 对齐填充      8 B │ sp + 0 .. sp + 7  (因为 40 B 不是 16 的倍数，向上凑到 48 B!)
  ╚═════════════════════════╝ ◄── caller 运行期间的 sp（调用 helper 时的新栈顶）
  │  (若 call helper，则从  │
  │   这里继续向低地址生长) │  ▼ 向下生长
  低地址
```

> **为什么需要 8 字节填充？** `ra` + `s0–s8` 只需要 `10 × 4 = 40 B`，但 ILP32 强制要求 `sp` 在每次 `call` 时保持 **16 字节对齐**，所以编译器分配了 `48 B`（向上取整到 16 的倍数）。

---

## 5. 跨端任务参数帧（Host ↔ Device ABI Frame）

理解了 CPU 内部函数栈帧后，再看 **CoralNPU 独有的跨端任务参数帧** 就非常自然了。

### 5.1 为什么宿主不能直接“填寄存器 `a0–a7` 调 kernel”？

在 Linux 上执行函数是同一个 CPU 上的指令跳转；但在 CoralNPU 里：
1. **两端物理分离**：发起调用的是宿主 Python（x86-64 / 宿主机内存），执行 kernel 的是 CoralNPU（RV32 / 片上 DTCM）。
2. **没有操作系统装载器**：裸机复位时硬件只把 PC 设到 `_start`（`0x0000_0000`），没有 `execve()` 帮它填 `argc/argv` 或多组参数寄存器。
3. **Triton 需要额外上下文**：除了用户的张量指针和标量，kernel 还要读 `program_id(0..2)`、`num_programs(0..2)`（即 `grid`）、`core_id`；运行结束后还要往一个双方约定的内存槽 `done` 写入 `1`，让宿主确认“真的算完了”。

所以，**统一解法**是在 DTCM 固定地址 `0x0001_0000` 放一块双方共享的二进制结构体（参数帧）：

```text
  宿主 Python (Host)                 CoralNPU 核内 (Device, RV32)
  ───────────────────                ─────────────────────────────
  struct.pack("<17I", ...)           _start (start.S):
      │                                lui sp, 0x18          # sp = 0x18000 (硬件栈顶)
      ▼ 写入 DTCM 0x0001_0000          lui a0, 0x10          # a0 = 0x10000 (参数帧地址)
  ┌─────────────────────────┐          call kernel_entry     # ILP32 调用约定传参!
  │ abi / size / pid / grid │            │
  │ bindings[] / scalars[]  │            ▼
  │ done (= 0x0001_0080)    │        kernel_entry(const NcKernelArgs *args):
  └─────────────────────────┘          1. 校验 args->abi 与 args->size
                                       2. 从 args->bindings[] / scalars[] 拆出参数
                                       3. 按 ILP32 调 @your_kernel(X, Y, Z, N, args)
                                       4. fence rw,rw
                                       5. *(volatile uint32_t *)args->done = 1
                                       6. 返回 _start -> mpause (0x08000073) / wfi 停机
```

### 5.2 ABI v2（68 B）与 ABI v3（128 B）逐字节布局

```text
ABI v2: NcKernelArgs (共 68 B = 17 × uint32_t)
偏移   +0    +4    +8      +12     +16     +20     +24     +28     +32
     ┌─────┬─────┬───────┬───────┬───────┬───────┬───────┬───────┬─────────┐
     │ abi │size │ pid.x │ pid.y │ pid.z │grid.x │grid.y │grid.z │ core_id │  ◄── 共享 36 B 头部
     └─────┴─────┴───────┴───────┴───────┴───────┴───────┴───────┴─────────┘
偏移   +36   +40   +44   +48   +52   +56   +60   +64
     ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬──────┐
     │ b[0]│ b[1]│ b[2]│ s[0]│ s[1]│ s[2]│ s[3]│ done │  (3 bindings + 4 scalars + done)
     └─────┴─────┴─────┴─────┴─────┴─────┴─────┴──────┘

ABI v3: NcKernelArgsV3 (共 128 B = 32 × uint32_t)
偏移   +0    +4    +8      +12     +16     +20     +24     +28     +32
     ┌─────┬─────┬───────┬───────┬───────┬───────┬───────┬───────┬─────────┐
     │ abi │size │ pid.x │ pid.y │ pid.z │grid.x │grid.y │grid.z │ core_id │  ◄── 与 v2 完全相同!
     └─────┴─────┴───────┴───────┴───────┴───────┴───────┴───────┴─────────┘
偏移   +36            +40            +44    +48 .. +79        +80 .. +127
     ┌──────────────┬──────────────┬──────┬─────────────────┬──────────────────┐
     │binding_count │ scalar_count │ done │ bindings[0..7]  │ scalars[0..11]   │
     └──────────────┴──────────────┴──────┴─────────────────┴──────────────────┘
     (显式计数 + done 前移到 +44，后面紧跟 8 个指针槽 + 12 个标量槽)
```

| 特性 | ABI v2 (`NcKernelArgs`) | ABI v3 (`NcKernelArgsV3`) |
| --- | --- | --- |
| 总大小 | `68 B` | `128 B` |
| 前 36 B 头部（`abi`..`core_id`） | 完全一致（`pid` 在 `+8`，`grid` 在 `+20`） | 完全一致（第 3 章 IR 降级无需改偏移！） |
| `done` 槽偏移 | **`+64`**（在 `scalars` 之后） | **`+44`**（在 `scalar_count` 之后、`bindings` 之前） |
| 指针槽 `bindings` | 3 槽（`+36..+47`） | 8 槽（`+48..+79`） |
| 标量槽 `scalars` | 4 槽（`+48..+63`） | 12 槽（`+80..+127`） |

### 5.3 为什么 ABI 会从 v2 演进到 v3（以及后面的扩展方向）？

很多初学者看到“怎么又换了一个 ABI 版本”会疑惑——其实每次升级都是被**明确的新算子需求**推动的：

| 版本 | 出现章节 | 设计容量 | 触发升级的原因 |
| --- | --- | --- | --- |
| **ABI v2** | Ch01–Ch03 | 3 指针 + 4 标量（68 B） | 入门教学聚焦标量与 `vector_add(X, Y, Z, N)`，帧小而直观 |
| **ABI v3** | Ch04–Ch07 | 8 指针 + 12 标量（128 B） | 真实 JIT 算子（如带 bias/stride/scale 的 Matmul）超过 3 指针或 4 标量 |
| **变长参数表（规划方向）** | Ch08+ | 固定头 + DTCM `arg_table[]` | 当算子超过 8 个指针（如带反向统计量的 LayerNorm / Attention / FlagGems）时，固定数组不再够用 |

**关键工程习惯**：帧头永远保留 **`abi`（版本号）** 和 **`size`（字节数）**。设备入口先校验这两个字段再读后面任何偏移，宿主运行时按 `(指针数, 标量数)` 自动选择版本，这样旧章节的用例永远不需要重写。

---

## 6. 结构体对齐、小端序与全书真实踩过的 4 个 ABI 坑

1. **打包顺序错位导致写穿 ITCM（Ch02.6 真实故障）**：
   - 在 ABI v2 里，`done` 在结构体末尾（偏移 `+64`）。如果宿主 Python 误写成 `struct.pack(..., 0, DONE, *b, *s)`（把 `done` 放到了 `bindings` 之前），设备读到的 `args->done` 会变成 `0x0000_0000`——`kernel_entry` 结束时把 `1` 写入 ITCM 0 地址，DTCM `0x10080` 永远是 `0`，**RTL 仿真直接挂死直到 60 秒超时**。
   - **防线**：C 端写 `_Static_assert(sizeof(...) == ... && offsetof(..., field) == ...)`，Python 端用 `ctypes` 对齐检查。
2. **忘记传 `context` 参数导致寄存器读出垃圾（Ch03.0 真实故障）**：
   - `compiler.py` 若仍保留 `with_context=False`，`kernel_entry` 就不会把 `args` 作为最后一个参数放进下一个 `a*` 寄存器。于是 Triton 生成的 `program_id(0)` 读到的其实是上一个不相关指针或未初始化寄存器（实测读出 `792589364`）。
3. **软浮点（`ilp32`）与硬浮点（`ilp32f`）混用**：
   - CoralNPU ABI 帧里的 `scalars[]` 是纯 `uint32_t`。`float` 标量必须由宿主 `struct.unpack("<I", struct.pack("<f", x))[0]` 按位打进 `uint32_t`，再由设备端 `coral_bits_to_f32()`（`memcpy` 位重解释，避免未定义行为）还原为 `float`。若链接了 `-mabi=ilp32f` 的目标文件，链接器会直接拒绝或导致传参寄存器错位。
4. **缺 `fence rw,rw` 或 `volatile` 导致宿主看到旧数据**：
   - `kernel_entry` 发布完成信号前必须执行 `__asm__ volatile("fence rw,rw" ::: "memory");`，确保所有张量 store 都对总线可见之后，再通过 `volatile` 写入 `args->done = 1`。

---

## 7. 动手验证：宿主 Python 与设备 RV32 Clang 双端对账

配套脚本 [examples/ch00/check_abi_frames.py](../../examples/ch00/check_abi_frames.py) 会用 `ctypes.LittleEndianStructure` 打印并断言 v2/v3 的每个字段偏移、演示一次正确打包与 Ch02.6 的错误打包反例；传入 `--clang` 后还会用锁定的 RV32 Clang 编译 [examples/ch04/device/task_abi.h](../../examples/ch04/device/task_abi.h) 执行 `_Static_assert` 双端对账。

```bash
# 仅宿主运行（只依赖 Python 标准库）
python3 -B docs/codex/triton-coral/examples/ch00/check_abi_frames.py

# 加上 RV32 Clang 设备端 _Static_assert 对账
python3 -B docs/codex/triton-coral/examples/ch00/check_abi_frames.py \
  --clang "$LLVM_BUILD/bin/clang"
```

实测输出：

```text
NcKernelArgs: sizeof = 68 B
  +  0  abi              4 B
  +  4  size             4 B
  +  8  program_id      12 B
  + 20  grid            12 B
  + 32  core_id          4 B
  + 36  bindings        12 B
  + 48  scalars         16 B
  + 64  done             4 B
NcKernelArgsV3: sizeof = 128 B
  +  0  abi              4 B
  +  4  size             4 B
  +  8  program_id      12 B
  + 20  grid            12 B
  + 32  core_id          4 B
  + 36  binding_count    4 B
  + 40  scalar_count     4 B
  + 44  done             4 B
  + 48  bindings        32 B
  + 80  scalars         48 B
pack_v2 OK: done 槽 = 0x10080 （偏移 64，指向 DTCM 完成字）
错误打包时设备读到 done = 0x0 -> kernel 会把 1 写到地址 0x0（ITCM），RTL 永远等不到完成
device _Static_assert OK（RV32 Clang 与宿主 ctypes 布局一致）
PASS: ABI v2/v3 frame layout
```

---

## 8. 排障速查清单（写第 1–4 章时对照）

| 现象 | 优先怀疑哪一层 | 第一步检查什么 |
| --- | --- | --- |
| RTL 超时、DTCM `0x10080` 始终为 `0` | 跨端参数帧 / `start.S` | `done` 偏移是否与 `task_abi.h` 一致；`start.S` 末尾是否有 `mpause` (`.word 0x08000073`) |
| `program_id` / `num_programs` 读出大随机数 | `kernel_entry` 实参传递 | `compiler.py` 是否传了 `with_context=True`；`entry.c` 是否把 `args` 放到最后一个参数 |
| `float` 标量数值完全错乱 | 调用约定 / 位转换 | 编译/链接是否统一 `-mabi=ilp32`；是否使用 `struct.pack("<f")` + `coral_bits_to_f32()` |
| 大数组/深调用后末尾数据被悄悄改写 | 硬件栈帧溢出 | `sp` 初始值是否为 `0x18000`；是否超过了 `[0x17000, 0x18000)` 4 KiB 栈窗口 |
| 链接器报 `can't link soft-float with double-float` | ISA/ABI 标志不一致 | 所有 `.o`（`start.o`、`entry.o`、`kernel.o`）是否都使用 `-march=rv32imf -mabi=ilp32` |

---

## 导航

- 上一节：[0.7 节：Triton 常用算子降级全景与 MLIR C++ Pass API 速查](07-api-lowering-cheatsheet.md)
- 下一章：[第 1 章：验证 Triton 后端发现与 C++ 插件骨架](../ch01-skeleton/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
