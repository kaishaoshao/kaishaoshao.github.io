# L07.2 从零新增一条 Zvt 指令的 8 步走查与 TableGen 排错手册

## 1. 现场问题（Symptom）：当硬件规格升级到 v0.4 新增一条指令时，如何确保 8 个环节一个不漏？

假装补丁里还没有 `vtse64`（或者硬件 v0.4 新加了一条 `vtmma.tvv`），如果你漏掉下面 8 步里的任何一步，就会分别在 MC、反汇编、IR、ISel、VSETVLI、MachineScheduler 或 `llvm-mca` 里埋下隐雷。

## 2. 毕业走查：新增一条 Zvt 指令的完整 8 步清单（以 `vtse64` 为例）

| 步骤 | 改动文件 | 核心内容 | 漏掉时的直接症状 |
| --- | --- | --- | --- |
| **Step 1 Feature** | `RISCVFeatures.td` | 确认 `FeatureStdExtZvt64e` + `HasStdExtZvt64e`（依赖 `Zvtbase`） | `-mattr=+zvt64e` 不识别 |
| **Step 2 MC 指令编码** | `RISCVInstrInfoZvt.td` | `def VTSE64 : ZvtTileStore<0b011, "vtse64">;`（置于 `DecoderNamespace = "Zvt"` 与 `HasStdExtZvt64e` 内） | `llvm-mc` 不识别助记符或位域错误 |
| **Step 3 反汇编表** | `RISCVDisassembler.cpp` | 确认 `DecoderTableZvt32` 已注册（已有 Zvtbase 即可自动覆盖新增指令） | `llvm-objdump -d` 输出 `<unknown>` |
| **Step 4 IR Intrinsic** | `IntrinsicsRISCVZvt.td` | `def int_riscv_zvt_vtse64 : DefaultAttrsIntrinsic<[], [llvm_anyint_ty, llvm_ptr_ty], [IntrWriteMem, IntrHasSideEffects]>;` | IR 报未知 intrinsic 或被 `opt` 误删 |
| **Step 5 Pseudo 与 Lowering** | `RISCVInstrInfoZvt.td`（+ `VPseudos.td`） | `def PseudoVTSE64 : VPseudoZvt_TileStore;`（标 `mayStore = 1`, `Uses = [VTYPE, VL]`），若有特殊后缀同步补 `PseudoToVInst` | `AsmPrinter` 找不到对应 MC 降级规则 |
| **Step 6 ISel 选择** | `RISCVInstrInfoZvt.td` 或 `RISCVISelDAGToDAG.cpp` | `def : PatZvtTileStore<int_riscv_zvt_vtse64, PseudoVTSE64>;`（若含 `ImmArg` tile 号则进 C++ `Select()`） | `llc` 报 `Cannot select` |
| **Step 7 VSETVLI + 调度** | `RISCVInsertVSETVLI.cpp`、`InfoAnalysis.cpp`、`RISCVSchedCoralZvt.td` | 加入 `isZvtMemOp`、`computeInfoForInstr`、以及 `InstRW<[WriteCoralTileMem], (instrs VTSE64, PseudoVTSE64)>` | VSETVLI 漏跟踪或 `llvm-mca` 报缺调度类 |
| **Step 8 四层回归测试** | `llvm/test/{MC,CodeGen,tools/llvm-mca}/RISCV/` | 已落地 `llvm/test/CodeGen/RISCV/zvt-vtse64.ll`（验证 `vsetivli zero, 4, e64, m1, ta, ma` + `vtle64 a0, (a1)` + `vtse64 a0, (a2)`）及 `zvt-basic.s` 黄金字节与 `-mattr=-zvtbase` 负例 | 后续重构静默退化 |

## 3. 实战必备：LLVM 24 TableGen 排错手册（5 把瑞士军刀）

写 `.td` 时最怕遇到“几十行嵌套继承报错看不懂”。下面 5 条命令能解决 95% 的 TableGen 疑难杂症：

### 刀 1：打印某条记录的最终展开值（`-print-records`）
想知道 `VTMMS_TVV` 或 `CORAL_RV32` 经过 5 层类继承之后，每个字段最终到底算成了什么？
```bash
llvm-tblgen -print-records \
  -I "$LLVM/llvm/lib/Target/RISCV" -I "$LLVM/llvm/include" \
  "$LLVM/llvm/lib/Target/RISCV/RISCV.td" \
  | awk '/^def VTMMS_TVV /,/^}/'
```

### 刀 2：单跑某一个后端生成器，秒级定位语法/逻辑错（不经 Ninja）
```bash
# 只检查 Subtarget + SchedModel 是否合法
llvm-tblgen -gen-subtarget \
  -I "$LLVM/llvm/lib/Target/RISCV" -I "$LLVM/llvm/include" \
  "$LLVM/llvm/lib/Target/RISCV/RISCV.td" -o /dev/null

# 只检查反汇编表是否有编码冲突（Decoding conflict）！
llvm-tblgen -gen-disassembler \
  -I "$LLVM/llvm/lib/Target/RISCV" -I "$LLVM/llvm/include" \
  "$LLVM/llvm/lib/Target/RISCV/RISCV.td" -o /dev/null
```
**特别提示**：当你在同一 `DecoderNamespace` 里加新指令时，`-gen-disassembler` 会自动检测是否与已有指令的 bit 掩码重叠，直接打印冲突的两条指令名和重合位！

### 刀 3：检查 `RISCVTargetParserDef.inc` 的 CPU 与 `DefaultMarch`
```bash
llvm-tblgen -gen-riscv-target-def \
  -I "$LLVM/llvm/lib/Target/RISCV" -I "$LLVM/llvm/include" \
  "$LLVM/llvm/lib/Target/RISCV/RISCV.td" | grep -E "CORAL_RV32"
```
实测输出（`compiler-1`，同时 `-gen-disassembler` 与 `-gen-subtarget` 均零警告退出）：
```cpp
PROC(CORAL_RV32, {"coral-rv32"}, {"rv32i2p1_m2p0_f2p2_zicsr2p0_zve32x1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
```
配合 `llvm/test/CodeGen/RISCV/zvt-vtse64.ll` 的实测汇编输出（验证 `vtle64`/`vtse64` 8 步闭环）：
```asm
test_vtle64_vtse64:
  vsetivli zero, 4, e64, m1, ta, ma
  vtle64 a0, (a1)
  vtse64 a0, (a2)
  ret
```

### 刀 4：检查 Pseudo 到 MC 的自动降级是否命中
```bash
llvm-tblgen -gen-pseudo-lowering \
  -I "$LLVM/llvm/lib/Target/RISCV" -I "$LLVM/llvm/include" \
  "$LLVM/llvm/lib/Target/RISCV/RISCV.td" | grep -A 15 "PseudoVTFMM_F32_TVV"
```

### 刀 5：高频报错速查表

| 报错关键词 | 99% 的根因 | 修复方式 |
| --- | --- | --- |
| `Variable not defined: 'ResourceCycles'` | 用了旧版 LLVM 调度字段名 | LLVM 24 统一改为 `ReleaseAtCycles` |
| `ProcResource` 缺少 `SchedModel` | `ProcResource` 定义在了 `let SchedModel = ... in { }` 外面 | 移入 `let SchedModel` 块内 |
| `Decoding conflict` | 新指令固定位与同一命名空间内其他指令重叠 | 核对 `Inst{...}` 位域，或隔离 `DecoderNamespace` |
| `Cannot select: intrinsic %llvm.riscv.zvt...` | Feature 谓词未开启、操作数类型不匹配（如 `v8i8` vs `nxv8i8`）或漏写 `Pat` | 先开 `-debug-only=isel` 查节点类型与 Feature |
| `Too few operands` (`MachineVerifier`) | C++ `getMachineNode` 漏塞了 `FRM` 或 `Chain` | 对照 Pseudo 的 `(ins ...)` 列表逐项核对 |

## 4. 练习：设计一条假想指令 `vtmma.tvv`（累积乘加带标量偏置）

按上面的 8 步表，为你自己设计一条假想的 `vtmma.tvv` 写出完整的 `.td` + `Intrinsics` + `InstRW` + `lit` 草案，并用刀 2（`-gen-disassembler` + `-gen-subtarget`）验证零编码冲突、零调度缺失。

下一节：全书终章——RTL 周期校准、LLVM 上游评审清单以及与 `triton-coral` 编译器的契约交接 → [L07.3 校准、上游化与 Triton 衔接](03-calibration-upstream-and-triton-handoff.md)。
