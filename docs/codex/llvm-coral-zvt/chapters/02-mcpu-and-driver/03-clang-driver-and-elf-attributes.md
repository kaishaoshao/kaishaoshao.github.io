# L02.3 Clang Driver、`cc1` 传递链与 ELF `.riscv.attributes` 透传

## 1. 现场问题（Symptom）：`llc` 认识 `coral-rv32` 了，为什么用户敲 `clang -mcpu=coral-rv32` 还要关注 `DefaultMarch`？

在真实芯片 SDK 里，业务开发者不会手写 LLVM IR 去调 `llc`，他们调用的是 `clang --target=riscv32 -mcpu=coral-rv32 -O2 kernel.c`。而 Clang Driver 和 `llc` 走的是**两条不完全相同的参数解析路径**：
- `llc` 直接把 `-mcpu=coral-rv32` 交给 `MCSubtargetInfo`，展开 `RISCVProcessors.td` 里的整个 `Features` 列表；
- **Clang Driver** 在构造 `-cc1` 子进程命令时，会先查 `RISCVTargetParser::getMArchFromMcpu("coral-rv32")`（也就是 `RISCVProcessors.td` 的第 5 个参数 `DefaultMarch`！），把 `DefaultMarch` 解析成 `-target-feature +m +f +zicsr +zve32x ...` 传给 `clang -cc1`！

如果 `DefaultMarch` 里没写 `zvt*`，就会出现一个经典“灵异现象”：
> `llc -mcpu=coral-rv32` 能编译 Zvt，但 `clang --target=riscv32 -mcpu=coral-rv32` 编译内联汇编或 builtin 时却提示 `Zvtbase` 未启用！

## 2. 底层原理（Under the Hood）：一条 `clang` 命令背后的 4 跳传递链

```text
用户命令: clang --target=riscv32 -mcpu=coral-rv32 -O2 -c kernel.c
   │
   ├─ [跳 1] Clang Driver: clang/lib/Driver/ToolChains/Arch/RISCV.cpp
   │     ├─ 调用 RISCV::parseCPU("coral-rv32", /*Is64Bit=*/false) 校验合法性
   │     ├─ 若未显式传 -march，则调用 RISCV::getMArchFromMcpu("coral-rv32")
   │     └─ 经 RISCVISAInfo::parseArchString() 展开为 -target-cpu coral-rv32 + 一系列 -target-feature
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

在 `RISCVProcessors.td` 里定义 `CORAL_RV32` 时，第 5 个参数 `DefaultMarch` 有两种写法：

| 策略 | `DefaultMarch` 写法 | 优点 | 缺点 / 注意点 |
| --- | --- | --- | --- |
| **保守兼容型**（本章默认） | `"rv32imf_zicsr_zve32x"` | 不依赖外部 binutils/linker 认识 `zvt0p3` 字符串；`llc`/`llvm-mc`/`llvm-mca` 仍完整启用 Zvt | 用 `clang` 编译 C 内联 Zvt 汇编时需补充 `-Xclang -target-feature -Xclang +zvtbase` 或把 `zvt` 纳入 `RISCVISAInfo` |
| **全自动自洽型**（端到端 Clang SDK） | `""`（留空，由 `RISCVTargetDefEmitter::printMArch` 自动生成） | `clang --target=riscv32 -mcpu=coral-rv32` 一步到位开启 `zvtbase/zvt8e/zvti8i32mm` 并生成 `__riscv_zvtbase` 宏 | 要求 `RISCVISAInfo` 支持解析 `zvt*` 扩展名（`RISCVExtension` 已自动注册进 `RISCVTargetParserDef.inc`），且下游链接器（推荐 `lld`）能透传该属性串 |

## 3. 动手实现（Implementation）：用 `-###` 透视 Clang Driver 传递链

若已同时重编 `clang`（`ninja -C "$LLVM_BUILD" clang`），可以用 `-###`（dry-run）直接查看 Clang Driver 展开出来的精确 `-cc1` 参数：

```bash
# 查看 Driver 如何把 -mcpu=coral-rv32 翻译为 -cc1 参数
clang --target=riscv32 -mcpu=coral-rv32 -O2 -S -emit-llvm -### /dev/null 2>&1 \
  | grep -E "target-cpu|target-feature"
```

查看产物中写进 ELF 的 `.riscv.attributes`：

```bash
# 从 LLVM IR 直接编译为目标文件，再用 llvm-readelf 检查属性段
llc -mtriple=riscv32 -mcpu=coral-rv32 -filetype=obj \
  examples/gemm_int8_16x16.ll -o /tmp/gemm.o
llvm-readelf -A /tmp/gemm.o
```

在 `.riscv.attributes` 中你会看到 `Tag_RISCV_arch` 与汇编里的 `.attribute 5` 完全一致：
`rv32i2p1_m2p0_f2p2_zicsr2p0_zmmul1p0_zve32x1p0_zvl32b1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3`。

### 补充：Clang `-march=..._zvt...` 自定义扩展解析链

当用户不写 `-mcpu=coral-rv32`，而是直接传 `-march=rv32imf_zve32x_zvtbase0p3_zvt8e0p3_zvti8i32mm0p3` 时，Clang Driver 会先经过 `llvm/lib/TargetParser/RISCVISAInfo.cpp` 的 ISA 字符串解析器，而不是直接透传给 `llc -mattr`：

1. **实验扩展登记表**：在 `RISCVISAInfo.cpp` 的 `SupportedExperimentalExtensions`（或已转正后的 `SupportedExtensions`）中登记 `zvtbase`、`zvt8e`、`zvti8i32mm` 等名称及版本号 `{0, 3}`；
2. **实验开关门控**：未转正的实验扩展在 Clang 命令行需显式加 `-menable-experimental-extensions`，否则解析器会报 `unsupported standard/experimental extension`；如果只在 `clang -Xclang -target-feature -Xclang +zvtbase` 绕过 Driver，则不会触发 ISA 文字列校验，但 ELF `.riscv.attributes` 可能与 `-march` 不一致；
3. **与 `DefaultMarch` 的协同**：若 `CORAL_RV32` 在 `RISCVProcessors.td` 中显式填写了 `DefaultMarch`，必须保证该串能被 `RISCVISAInfo::parseArchString()` 无错解析；否则应像本节策略 B 那样留空 `DefaultMarch`、只用 `Features` 列表注入 Zvt 特征，避免未带 `-menable-experimental-extensions` 时 `clang -mcpu=coral-rv32` 提前失败。

## 4. 刻意破坏实验（Break-It Lab）：对比 `DefaultMarch` 留空与显式指定

把 `RISCVProcessors.td` 中 `CORAL_RV32` 的第 5 个参数从 `"rv32imf_zicsr_zve32x"` 改为 `""`（即省略第 5 参数），重新生成 `RISCVTargetParserDef.inc`：

```bash
ninja -C "$LLVM_BUILD" lib/TargetParser/CMakeFiles/LLVMTargetParser.dir/RISCVTargetParser.cpp.o
grep "CORAL_RV32" "$LLVM_BUILD/include/llvm/TargetParser/RISCVTargetParserDef.inc"
```

观察 `RISCVTargetDefEmitter::printMArch()` 自动帮你合成的规范化 ISA 字符串，里面精确带上了版本号 `zvt8e0p3_zvtbase0p3_zvti8i32mm0p3`。

## 5. 进阶思考（Deep Dive）

- 在多文件 LTO（Link-Time Optimization）或链接多个 `.o` 文件时，`lld` 会如何合并不同目标文件的 `.riscv.attributes`（`Tag_RISCV_arch`）？如果 `a.o` 用 `-mcpu=coral-rv32`（`zvt8e0p3`）编译，而 `b.o` 用 `-mcpu=coral-rv32-f`（`zvtf32f32mm0p3`）编译，链接后的最终 ELF 属性是什么？

第 2 章完成了 Target 身份与 Driver 全链路。下一章进入前端到后端的真正交界处：**Clang Builtins 与 SelectionDAG 指令选择** → [第 3 章 从 Clang Builtins 到 SelectionDAG](../03-builtins-and-isel/README.md)。
