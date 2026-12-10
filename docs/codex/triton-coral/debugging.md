# 调试实战速查手册（Debugging Cheat Sheet）

写 MLIR / LLVM / 裸机 RISC-V 编译器时，80% 的时间都花在“定位到底是哪一层崩了”。本手册把初学者最常用的 **4 套定位工具** 与 **Top-10 常见报错对照表** 浓缩在一页，方便边写代码边查。

---

## 一、MLIR Pass 排障三板斧（定位 `failed to legalize`）

### 1. 一键打印每个 Pass 前后的 IR（Python 侧）

在跑任何 Triton 脚本前加上环境变量，即可看到从 TTIR 到 LLVM Dialect 每一步 IR 的完整变化：

```bash
export TRITON_BACKENDS_IN_TREE=1
export MLIR_ENABLE_DUMP=1          # 打印每个 Pass 之后的 IR
export MLIR_DUMP_PATH=/tmp/ir_dump # 可选：把每步 IR 写进独立文件，便于 diff
"$CORAL_PYTHON" your_kernel.py
```

### 2. 用 `triton-opt` 单独重放单个 Pass（秒级反馈，不用重跑 Python）

遇到报错时，把崩溃前的 `.mlir` 保存到 `/tmp/repro.mlir`，直接用 `triton-opt` 复现：

```bash
# 打印失败瞬间的完整 IR + Dialect Conversion 匹配失败原因！
"$CORAL_TRITON_OPT" /tmp/repro.mlir \
  --convert-triton-coral-to-llvm \
  --mlir-print-ir-after-failure \
  --debug-only=dialect-conversion
```

> **看懂 `--debug-only=dialect-conversion` 的秘诀**：向上翻找到 `Legalizing operation : 'tt.xxx'`，紧跟其后的 `Pattern ... failed: ...` 会直接告诉你**为什么 Pattern 没匹配上**（常见原因：操作数类型不是 `LLVMTypeConverter` 合法化后的类型，或者 `ConversionTarget` 漏写了 `addLegalDialect`）。

### 3. 用 10 行 `FileCheck` 写最小回归测试

不要每次改一行 C++ 都跑完整 Python 套件！直接把最小 IR 存成 `test.mlir` 并用管道喂给锁定 LLVM 24 的 `FileCheck`：

```bash
"$CORAL_TRITON_OPT" test.mlir --coral-flagtree-canonicalize | "$CORAL_FILECHECK" test.mlir
```

---

## 二、RV32 裸机 ELF 与 ITCM / DTCM 体检四连击

当 [2.5 节](tutorials/ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 之后编译出 `kernel.elf`，但仿真结果不对或链接报错时，按顺序跑这 4 条命令（全部来自锁定 LLVM 24 SDK）：

```bash
OBJDUMP="$CORAL_LLVM_ROOT/bin/llvm-objdump"
READELF="$CORAL_LLVM_ROOT/bin/llvm-readelf"
SIZE="$CORAL_LLVM_ROOT/bin/llvm-size"
NM="$CORAL_LLVM_ROOT/bin/llvm-nm"

# 1. 查体积：.text 必须 <= 8192 B (8 KiB ITCM)，.data+.bss 必须远小于 24 KiB 可用 DTCM
"$SIZE" -A kernel.elf

# 2. 查段装载地址：确认只有 ITCM (0x00000000) 与 DTCM (0x00010000) 两个 PT_LOAD 段
"$READELF" -l kernel.elf

# 3. 查符号表：确认 _start 位于 0x00000000、coral_kernel_entry 和你的核函数都已链接进去
"$NM" -n kernel.elf | head -n 30

# 4. 反汇编：检查有没有 mpause (0x08000073)、mstatus.FS/VS 设置，以及 RVV/Zvt 目标指令
"$OBJDUMP" -d --mattr=+m,+f,+zve32f,+zvl128b kernel.elf | head -n 80
```

---

## 三、Coral 单核 RTL（`coral-rvv-sim`）现场取证

在 [2.6 节](tutorials/ch02-scalar-single-core/06-single-core-execution.md) 及第 3–5 章运行 `rtl_transport.py` 时，如果输出全为 0 或仿真超时：

1. **检查 `DONE` 完成槽（`0x00010080`）**：`coral-rvv-sim --dump_memory` 只导出 ITCM（`0x0..0x2000`）与 DTCM（`0x10000..0x18000`），不导出 `0x20000000` 片外地址。确保你的输入输出缓冲区位于 DTCM 池 `[0x12000, 0x17000)` 且 `entry.c` 在写完输出后执行 `fence rw, rw` 并写入 `*(volatile uint32_t *)0x10080 = 1`。
2. **检查 `mpause` 停机指令**：`start.S` 返回后必须执行 `.word 0x08000073`（`mpause`），否则 CPU 会一路执行到 ITCM 末尾的 `nop` 填充区并跑飞。
3. **检查硬件扩展使能位**：
   - 执行任何 FP32 指令前，`start.S` 必须开启 `mstatus.FS`（`li t0, 0x6000; csrs mstatus, t0`）；
   - 执行任何 RVV 指令（`vsetvli` / `vle32.v`）前，必须同时开启 `mstatus.VS`（`li t0, 0x6600; csrs mstatus, t0`，见 [6.1 节](tutorials/ch06-vector-rvv/01-vlen-vectorization.md)）。

---

## 四、初学者 Top-10 报错速查表

| # | 典型报错 / 症状 | 根本原因 | 一行修复 / 排查方向 |
| --- | --- | --- | --- |
| 1 | `KeyError: 'coral'` | 未导出 `TRITON_BACKENDS_IN_TREE=1` | 先 `source ~/.coral-env` 再跑 Python |
| 2 | `fatal error: lz4.h: No such file or directory` | 构建 `coral-rvv-sim` 缺少 LZ4 开发头 | `sudo apt install -y liblz4-dev zlib1g-dev`（见 [setup.md](setup.md#55-构建单核-verilator-rtl-仿真器coral-rvv-sim26-起必需)） |
| 3 | `clang++ -Werror` 报 LLVM 头文件 `unused parameter` | 用了 `-I"$sdk/include"` 而非 `-isystem` | 改为 `-isystem "$sdk/include"`（忽略系统/SDK 头文件警告） |
| 4 | `failed to legalize operation 'tt.xxx'` | `ConversionTarget` 未标记合法或缺少 `OpConversionPattern` | 用 `--debug-only=dialect-conversion` 查看匹配失败原因 |
| 5 | `index` 位宽不匹配 / 64 位指针溢出 | MLIR 降级 LLVM 默认 `index-bitwidth=64` | 确认 `LowerToLLVMOptions` 设置了 `overrideIndexBitwidth(32)`（见 [0.3 节](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)） |
| 6 | 链接报 `section '.text' will not fit in region 'ITCM'` | 代码体积超过 8 KiB ITCM | 开启 `-ffunction-sections` + `ld.lld --gc-sections` + `-Os`，避免展开标量尾循环（见 [8.2 节](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md) 与 [9.2 节](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md)） |
| 7 | 矩阵乘 K 循环编译成功但结果恒为 `0` | LLVM 22–24 上游 `remove-dead-values` 误删 `scf.for` `iter_args` | 从 `PassManager` 中移除 `createRemoveDeadValuesPass()`，改用 `Canonicalizer + CSE + LICM`（见 [9.1 节](tutorials/ch09-industrial-opt-patterns/01-production-pipeline-and-loop-opt.md)） |
| 8 | RVV 归约在 `N=37` 等非对齐长度下结果随机错 | 向量累加循环用了 `ta`（tail agnostic）破坏了高位 lane | 累加 `vadd.vv` / `vmax.vv` 必须改用 **`tu`（tail undisturbed）**（见 [9.2 节](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md)） |
| 9 | `coral-rvv-sim` 跑出非法指令异常（Illegal Instruction） | `start.S` 未开 `mstatus.FS` / `mstatus.VS`，或编译用了目标不支持的指令 | `llvm-objdump -d` 查异常 PC，核对 `start.S` 是否写 `0x6600` 到 `mstatus` |
| 10 | `qemu-riscv32` 跑第 6 章报非法指令 | Ubuntu 22.04 默认 QEMU 6.2 不含 RVV 1.0 | 仅跑 `VLEN=128` 改用 `coral-rvv-sim`；需要 QEMU 256-bit 对比时按 [README](README.md#第-6-到-10-章参考测试) 下 7.2 静态版 |

---

- 配套查阅：[全书术语与缩写速查表](glossary.md) · [环境搭建与验收清单](setup.md) · [全书总目录](README.md)
