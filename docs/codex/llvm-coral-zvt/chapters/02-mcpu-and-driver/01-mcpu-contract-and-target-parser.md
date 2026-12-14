# L02.1 `-march`/`-mcpu`/`-mattr`/`-mtune` 契约与 `RISCVTargetDefEmitter` 生成链

## 1. 现场问题（Symptom）：为什么只写 `-mattr=+zvtbase` 迟早会在多核/多代产品上失控？

许多早期芯片团队在 bring-up 阶段习惯在 Makefile 里写一长串：
`-march=rv32imf_zicsr_zve32x -mattr=+zvtbase,+zvt8e,+zvti8i32mm`。

一旦进入产品化，这种写法会暴露四个致命问题：
1. **没有调度模型**：`-mattr` 只能开关指令集特性，无法指定 `SchedMachineModel`；
2. **Clang 与 LLVM 行为分裂**：Clang 用户习惯传 `-mcpu=coral-rv32` 或 `-mtune=coral-rv32`，不支持 `-mattr`；
3. **无 Tune 解耦**：无法用 `-mcpu=generic-rv32 -mtune=coral-rv32` 单独测试调度启发式；
4. **多代演进混乱**：Coral v1（纯 INT8）与 Coral v2（加 FP16/BF16）无法通过清晰型号区分。

## 2. 底层原理（Under the Hood）：四个开关的精确分工与 TableGen 生成链

### 2.1 四大命令行开关的契约边界

| 开关 | 适用工具 | 控制范围 | 典型示例 |
| --- | --- | --- | --- |
| **`-march`** | `clang` / `llvm-mc` / `llc`（`llvm-mc` 用 `-mattr`） | 目标 ISA 架构串（基线指令集 + 扩展） | `-march=rv32imf_zve32x` |
| **`-mcpu`** | `clang` / `llc` / `llvm-mc` / `llvm-mca` | 绑定具体处理器的 **ISA Feature 集 + SchedModel + Tune + DefaultMarch** | `-mcpu=coral-rv32` |
| **`-mattr`** | `llc` / `llvm-mc` / `llvm-mca` | 在 `-mcpu` 之上按顺序**最后增删**单个 Feature（`+feat` / `-feat`） | `-mattr=+zvt16e,-zvti8i32mm` |
| **`-mtune`** | `clang` / `llc` | **只换调度模型与优化 Tune 标志，绝不改变 ISA 可用性** | `-mtune=coral-rv32` |

### 2.2 `RISCVProcessorModel` 与 `RISCVTargetDefEmitter.cpp` 源码级追踪

打开 `llvm/lib/Target/RISCV/RISCVProcessors.td`（73–82 行）：

```tablegen
class RISCVProcessorModel<string n,
                          SchedMachineModel m,
                          list<SubtargetFeature> f,
                          list<SubtargetFeature> tunef = [],
                          string default_march = "">
    : ProcessorModel<n, m, f, tunef> {
  string DefaultMarch = default_march;
  int MVendorID = 0;
  int MArchID = 0;
  int MImpID = 0;
}
```

当 `llvm-tblgen -gen-riscv-target-def` 运行时，真正的生成器在 `llvm/utils/TableGen/Basic/RISCVTargetDefEmitter.cpp`（192–214 行）：

```cpp
    OS << "PROC(" << Rec->getName() << ", {\"" << Rec->getValueAsString("Name")
       << "\"}, {\"";

    StringRef MArch = Rec->getValueAsString("DefaultMarch");

    // Compute MArch from features if we don't specify it.
    if (MArch.empty())
      printMArch(OS, Features);
    else
      OS << MArch;
```

这段源码揭示了两个极其关键的机制：
1. **自动注册，无需手改任何 C++ 名单**：`RISCVTargetParserDef.inc` 会自动生成 `PROC(...)` 宏表，被 `llvm/lib/TargetParser/RISCVTargetParser.cpp` 直接 `#include`；
2. **`DefaultMarch` 留空 vs 显式填写的差异**：
   - 若留空（`""`），`printMArch()` 会把 `Features` 里所有 `RISCVExtension` 拼成标准 march 串（包含 `zvt8e0p3_zvtbase0p3_zvti8i32mm0p3`）；
   - 若显式填 `"rv32imf_zicsr_zve32x"`，Clang Driver 拿到的默认 march 只含标准扩展，而 `llc`/`llvm-mc`/`llvm-mca` 仍通过 `RISCVGenSubtargetInfo.inc` 拿到完整的 `Features` 列表（含 Zvt）。这样能避免老版本链接器或外部 ISA 解析器对 draft 扩展版本号报错。

## 3. 两条并行查询路径：TargetParser vs SubtargetInfo

不要把 `RISCVTargetParserDef.inc` 和 `RISCVGenSubtargetInfo.inc` 混为一谈：

```text
RISCVProcessors.td
   ├── llvm-tblgen -gen-riscv-target-def ──► RISCVTargetParserDef.inc
   │       └─ 服务对象：Clang Driver、RISCVISAInfo、parseCPU("coral-rv32")
   │
   └── llvm-tblgen -gen-subtarget        ──► RISCVGenSubtargetInfo.inc
           └─ 服务对象：llc / llvm-mc / llvm-mca 的 MCSubtargetInfo、SchedModel、FeatureBitset
```

这就是为什么你在 `RISCVProcessors.td` 加完 `CORAL_RV32` 后，Ninja 会同时重编 `libLLVMTargetParser.a` 和 `LLVMRISCVDesc` / `LLVMRISCVCodeGen`！

## 4. 可观测验证（Observe）：查看实测生成的 `RISCVTargetParserDef.inc`

```bash
BUILD="${BUILD:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/build}"
grep -n -C 2 "CORAL_RV32" "$BUILD/include/llvm/TargetParser/RISCVTargetParserDef.inc"
```

实测输出：

```cpp
585-PROC(ANDES_NX45, {"andes-nx45"}, {"rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_zicsr2p0_zifencei2p0_xandesperf5p0"}, 1, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
586:PROC(CORAL_RV32, {"coral-rv32"}, {"rv32i2p1_m2p0_f2p2_zicsr2p0_zve32x1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
587-PROC(ESPERANTO_SOC1, {"et-soc1"}, {"rv64m2p0_f2p2_c2p0_xaifet1p0"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
```

## 5. 刻意破坏实验（Break-It Lab）：漏掉 `Feature32Bit` 会发生什么？

思考：在 `CORAL_RV32` 的 `Features` 列表里，如果我们忘了写 `Feature32Bit`，或者在 `riscv64` triple 下传入 `-mcpu=coral-rv32`，LLVM 会报什么错？
- `RISCVTargetParser::hasFastScalarUnalignedAccess` 和 `isCPU64Bit` 都是靠检查 `Feature64Bit` / `Feature32Bit` 判定的；
- 在 `-mtriple=riscv64 -mcpu=coral-rv32` 下，Subtarget 会发现 Triple 为 64 位而 CPU 只有 `Feature32Bit`，立即触发位数不匹配警告/错误。

## 6. 进阶思考（Deep Dive）

- `RISCVTuneProcessorModel`（例如 `def GENERIC : RISCVTuneProcessorModel<"generic", NoSchedModel>`）与 `RISCVProcessorModel` 的区别是什么？为什么有些处理器只出现在 `TUNE_PROC` 里而不允许传给 `-mcpu`？

下一节：动手落地 `CORAL_RV32`，并用完整正负例矩阵验证覆盖优先级 → [L02.2 落地 `CORAL_RV32` 与验收矩阵](02-add-coral-rv32-and-verify.md)。
