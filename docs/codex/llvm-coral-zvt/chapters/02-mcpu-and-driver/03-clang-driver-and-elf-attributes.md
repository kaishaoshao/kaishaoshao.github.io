# L02.3 Clang Driver、`cc1` 传递链与 ELF `.riscv.attributes` 透传

## 1. 现场问题（Symptom）：`llc` 认识 `coral-rv32` 了，为什么用户敲 `clang -mcpu=coral-rv32` 却发现 `-cc1` 收到了 `-target-feature -zvtbase`？

在真实芯片 SDK 里，业务开发者调用的是 `clang --target=riscv32 -mcpu=coral-rv32 -O2 kernel.c`。而 Clang Driver 和 `llc` 走的是**两条不完全相同的参数解析路径**：
- `llc` 直接把 `-mcpu=coral-rv32` 交给 `MCSubtargetInfo`，展开 `RISCVProcessors.td` 里的整个 `Features` 列表（含 `Zvtbase`/`Zvt8e`/`Zvti8i32mm`）；
- **Clang Driver** 在构造 `-cc1` 子进程命令时，会先查 `RISCVTargetParser::getMArchFromMcpu("coral-rv32")`（即 `RISCVProcessors.td` 的第 5 个参数 `DefaultMarch`！），并按 `DefaultMarch` 显式向 `-cc1` 发出 `+feat` 与 `-feat` 列表！

当 `DefaultMarch` 显式写成 `"rv32imf_zicsr_zve32x"`（不含 `zvt*`）时，Clang Driver 会主动给 `-cc1` 传 `"-target-feature" "-zvtbase"` 等禁用项；而在本教程最新落地的 `01-coral-zvt-backend-enhancements.patch` 中，我们已将 `CORAL_RV32` 的 `DefaultMarch` 留空（`""`），让 `RISCVTargetDefEmitter::printMArch` 自动从 `Features` 推导标准+自定义 march 字符串。在 `compiler-1` 上用最新编译出的 `clang-24` 实测 `-###`：

```bash
clang --target=riscv32 -mcpu=coral-rv32 -c -x c /dev/null -### 2>&1 | grep cc1
```

实测输出（关键参数摘录）：

```text
"/home/compiler-1/work/coral/coralnpu-compiler/out/llvm-zvt/build/bin/clang-24" "-cc1"
  "-triple" "riscv32-unknown-unknown" "-emit-obj"
  "-target-cpu" "coral-rv32"
  "-target-feature" "+i" "-target-feature" "+m" "-target-feature" "+f"
  "-target-feature" "+zicsr" "-target-feature" "+zmmul"
  "-target-feature" "+zve32x" "-target-feature" "+zvl32b"
  "-target-feature" "+zvt8e" "-target-feature" "+zvtbase"
  "-target-feature" "+zvti8i32mm"
  ...
  "-target-feature" "-zve32f"
  "-target-abi" "ilp32f"
```

注意看实测细节：
1. `clang-24` 一步到位向 `-cc1` 传递了 `+zve32x`、`+zvtbase`、`+zvt8e`、`+zvti8i32mm` 与硬浮点 ABI `-target-abi ilp32f`，同时保持 `-zve32f` 关闭；
2. 用户现在只需敲 `clang --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c examples/gemm_zvt.c`，无需手拼冗长的 `-march=..._zvtbase0p3_...`！

## 2. 底层原理（Under the Hood）：一条 `clang` 命令背后的 4 跳传递链

```text
用户命令: clang --target=riscv32 -mcpu=coral-rv32 -O2 -c kernel.c
   │
   ├─ [跳 1] Clang Driver: clang/lib/Driver/ToolChains/Arch/RISCV.cpp
   │     ├─ 调用 RISCV::parseCPU("coral-rv32", /*Is64Bit=*/false) 校验合法性
   │     ├─ 若未显式传 -march，则调用 RISCV::getMArchFromMcpu("coral-rv32")
   │     └─ 经 RISCVISAInfo::parseArchString() 展开为 -target-cpu coral-rv32 + 完整 +/-target-feature 列表
   │
   ├─ [跳 2] Clang Frontend (-cc1): clang/lib/Basic/Targets/RISCV.cpp
   │     ├─ 设定预定义宏（__riscv_zve32x、__riscv_xlen == 32 等）
   │     └─ 把 "target-cpu"="coral-rv32" 和 "target-features"="..." 写入 LLVM IR Function Attributes
   │
   ├─ [跳 3] LLVM 后端: RISCVTargetMachine / RISCVSubtarget
   │     └─ 读取函数级 target-cpu + target-features 构造最终 FeatureBitset 与 CoralZvtModel
   │
   └─ [跳 4] MC / ELF 发射: RISCVTargetELFStreamer::emitTargetAttributes
         └─ 把启用的全部标准与自定义扩展写进 .riscv.attributes（Tag_RISCV_arch = .attribute 5）
```

### `DefaultMarch` 两种工程策略的取舍

| 策略 | `DefaultMarch` 写法 | 实测效果与适用场景 |
| --- | --- | --- |
| **全自动自洽型**（本教程补丁当前默认） | `""`（留空，由 `RISCVTargetDefEmitter::printMArch` 自动生成） | `clang --target=riscv32 -mcpu=coral-rv32` 一步到位向 `-cc1` 传递 `+zvtbase +zvt8e +zvti8i32mm`，配合 `L03.1` Clang Builtins 实现零 `-march` 端到端 C→ELF 编译 |
| **保守兼容型**（需兼容旧 GNU binutils 时） | `"rv32imf_zicsr_zve32x"` | `llc`/`llvm-mc`/`llvm-mca` 直接开启 Zvt；`clang` 默认仅开标准 `rv32imf_zicsr_zve32x`，需要时由用户显式加 `-march=..._zvtbase0p3_...` |

## 3. 可观测验证（Observe）：用 `llvm-readelf -A` 核对目标文件 `.riscv.attributes`

对 `examples/gemm_int8_16x16.ll` 生成目标文件并用 `llvm-readelf -A` 检验 ELF 属性段：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -filetype=obj \
  examples/gemm_int8_16x16.ll -o /tmp/gemm.o
llvm-readelf -A /tmp/gemm.o
```

实测输出：

```text
BuildAttributes {
  FormatVersion: 0x41
  Section 1 {
    SectionLength: 109
    Vendor: riscv
    Tag: Tag_File (0x1)
    Size: 99
    FileAttributes {
      Attribute {
        Tag: 4
        Value: 16
        TagName: stack_align
        Description: Stack alignment is 16-bytes
      }
      Attribute {
        Tag: 5
        TagName: arch
        Value: rv32i2p1_m2p0_f2p2_zicsr2p0_zmmul1p0_zve32x1p0_zvl32b1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3
      }
    }
  }
}
```

可以看到：目标文件已精确记录 `stack_align = 16` 与 `zve32x1p0_zvl32b1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3`，并且**彻底没有污染 `zve32f`**。

## 4. 刻意破坏实验（Break-It Lab）：对比 `DefaultMarch` 留空与显式写死标准串

把 `RISCVProcessors.td` 中 `CORAL_RV32` 的第 5 个参数从留空改回 `"rv32imf_zicsr_zve32x"`，重新编译 `clang` 后再次运行 `-###`：

```bash
clang --target=riscv32 -mcpu=coral-rv32 -O2 -S -emit-llvm -### -x c /dev/null 2>&1 \
  | grep -oE '"-target-feature" "[^"]*zvt[^"]*"'
```

你会看到原本自动开启的 `"+zvtbase"`、`"+zvt8e"`、`"+zvti8i32mm"` 立刻全部翻转成了 `"-zvtbase"`、`"-zvt8e"`、`"-zvti8i32mm"`，且 `examples/gemm_zvt.c` 编译会立即报错拒绝！

## 5. 进阶思考（Deep Dive）

- 在多文件链接或 LTO（Link-Time Optimization）时，`lld` 会如何合并不同 `.o` 的 `.riscv.attributes`（`Tag_RISCV_arch`）？如果 `a.o` 用 `-mcpu=coral-rv32`（`zvt8e0p3`）编译，而 `b.o` 用 `-mcpu=coral-rv32-f`（`zvtf32f32mm0p3`）编译，合并后的最终 ELF 属性是什么？

第 2 章完成了 Target 身份、Clang Driver 与 ELF 属性全链路。下一章进入前端到后端的真正交界处：**Clang Builtins 与 SelectionDAG 指令选择** → [第 3 章 从 Clang Builtins 到 SelectionDAG](../03-builtins-and-isel/README.md)。
