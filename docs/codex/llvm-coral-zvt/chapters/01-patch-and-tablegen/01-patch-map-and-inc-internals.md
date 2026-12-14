# L01.1 补丁 9 文件地图与 `llvm-tblgen` 生成的 4 份 `.inc` 源码解剖

## 1. 现场问题（Symptom）：为什么读 TableGen 经常“字都认识，连起来不知道谁调用了它”？

在 LLVM 后端里，`.td` 文件本身不参与运行——它只是 DSL（领域特定语言）。真正参与编译、汇编、反汇编、指令选择和调度的，是 `llvm-tblgen` 在构建目录中生成的几十个 `RISCVGen*.inc` C++ 头文件。如果你只看 `.td` 不看 `.inc`，就永远只能靠猜。

## 2. 补丁 9 文件地图与阅读顺序

原始 `llvm-project-0001-add-zvt-support.patch` 共修改 9 个文件（`+824 / -2` 行）：

| 序号 | 文件 | 变更行 | 所属层 | 一句话职责 | 若删掉最先坏哪层 |
| --- | --- | ---: | --- | --- | --- |
| 1 | `llvm/lib/Target/RISCV/RISCVFeatures.td` | +68 | Feature | 定义 8 个 Zvt 扩展与 2 个组合谓词 | MC/CodeGen 均不认识 `-mattr=+zvt*` |
| 2 | `llvm/lib/Target/RISCV/RISCVInstrInfoZvt.td` | +395 | MC + ISel | 定义 20 条 MC 指令、24 条 Pseudo 与 13 条 `Pat` | 汇编器与选择器完全丢失 Zvt |
| 3 | `llvm/lib/Target/RISCV/RISCVInstrInfo.td` | +4 | MC | `include "RISCVInstrInfoZvt.td"` | `RISCVInstrInfoZvt.td` 不参与构建 |
| 4 | `llvm/lib/Target/RISCV/RISCVInstrInfoVPseudos.td` | +2 | MC Lowering | `PseudoToVInst` 增加 `_F32`/`_F16` 映射后缀 | `PseudoVTFMM_F32/F16_TVV` 无法降级为 `VTFMM_TVV` |
| 5 | `llvm/include/llvm/IR/IntrinsicsRISCVZvt.td` | +87 | IR | 声明 18 个 `int_riscv_zvt_*` intrinsic | IR 解析报未知 intrinsic |
| 6 | `llvm/include/llvm/IR/IntrinsicsRISCV.td` | +1 | IR | `include "llvm/IR/IntrinsicsRISCVZvt.td"` | 同上 |
| 7 | `llvm/lib/Target/RISCV/RISCVISelDAGToDAG.cpp` | +55 | ISel | 手写选择 `vtzero` 与 4 条矩阵乘 intrinsic | 选不出 `PseudoVTZERO`/`PseudoVTMMS_TVV` |
| 8 | `llvm/lib/Target/RISCV/RISCVInsertVSETVLI.cpp` | +49/-2 | VSETVLI | 将 Zvt pseudo 纳入 `transferBefore`/`emitVSETVLIs` | Zvt 前后不跟踪 `vsetvli` |
| 9 | `llvm/lib/Target/RISCV/RISCVVSETVLIInfoAnalysis.cpp` | +165 | VSETVLI | 为 Zvt 计算 `DemandedFields` 与 `VSETVLIInfo` | `computeInfoForInstr` 返回无效状态 |

> **补丁刻意缺失的 3 处**：
> 1. **`RISCVDisassembler.cpp`** 未注册 `DecoderTableZvt32`（需补 2 行才能用 `llvm-objdump -d` 反汇编）；
> 2. **`RISCVProcessors.td`** 未定义 `CORAL_RV32`（Ch02 补齐）；
> 3. **`RISCVSchedCoralZvt.td`** 未定义调度模型（Ch06 补齐）。

## 3. 底层原理（Under the Hood）：掀开 4 份核心 `.inc` 生成代码

进入 LLVM 构建目录（本文实测机为 `/home/compiler-1/work/coral/coralnpu-compiler/out/llvm-zvt/build`，下文用 `$BUILD` 指代），看看 `llvm-tblgen` 把我们的 `.td` 编译成了什么 C++ 代码。

### `.inc` #1：`RISCVGenMCCodeEmitter.inc`（指令编码表 + 操作数拼接）

```cpp
// lib/Target/RISCV/RISCVGenMCCodeEmitter.inc（实测截取）
// 1. 固定位模板（InstBits）：把 .td 中所有写死的 0/1 提前压成 64-bit 常量
    UINT64_C(302018567),  // VTLE8       (0x12007007)
    UINT64_C(4060086519), // VTMMS_TVV   (0xf20000f7)
    UINT64_C(4060086391), // VTMMU_TVV   (0xf2000077)

// 2. 动态操作数拼接（getBinaryCodeForInstr）：运行时把 vs2/vs1/rd 移位 OR 进去
    case RISCV::VTFMM_ALT_TVV:
    case RISCV::VTFMM_TVV:
    case RISCV::VTMMS_TVV:
    case RISCV::VTMMU_TVV: {
      // op: vs2 -> bits [24:20]
      op = getMachineOpValue(MI, MI.getOperand(1), Fixups, STI);
      Value |= (op & UINT64_C(31)) << 20;
      // op: vs1 -> bits [19:15]
      op = getMachineOpValue(MI, MI.getOperand(2), Fixups, STI);
      Value |= (op & UINT64_C(31)) << 15;
      // op: rd  -> bits [11:8] (4-bit TR tile register!)
      op = getMachineOpValue(MI, MI.getOperand(0), Fixups, STI);
      Value |= (op & UINT64_C(15)) << 8;
      break;
    }
```

一眼看清：`VTMMS_TVV`（`0xf20000f7`）与 `VTMMU_TVV`（`0xf2000077`）的模板差值正好是 `0x80`（即 bit `[7]` 的 `alt` 位）！

### `.inc` #2：`RISCVGenDisassemblerTables.inc`（字节码解码状态机）

```cpp
// lib/Target/RISCV/RISCVGenDisassemblerTables.inc（实测截取）
static const uint8_t DecoderTableZvt32[327] = {
  32,                                        //   0: BitWidth 32
  OPC_SwitchField, 25, 7,                    //   1: switch Inst[31:25] {
  ...
```

因为 `RISCVInstrInfoZvt.td` 用了 `let DecoderNamespace = "Zvt"`，TableGen 没有把 Zvt 指令塞进默认的 `DecoderTable32`，而是**单独生成了一张 327 字节的 `DecoderTableZvt32`**。这也是为什么不改 `RISCVDisassembler.cpp` 就解不出 Zvt 的根本原因！

### `.inc` #3：`RISCVTargetParserDef.inc`（`-mcpu` 与默认 `-march` 注册表）

```cpp
// include/llvm/TargetParser/RISCVTargetParserDef.inc（Ch02 实测截取）
PROC(CORAL_RV32, {"coral-rv32"},
     {"rv32i2p1_m2p0_f2p2_zicsr2p0_zve32x1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3"},
     0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
```

这就是为什么你在 `RISCVProcessors.td` 加一行 `RISCVProcessorModel`，`llc`、`llvm-mc`、`llvm-mca`、`clang` 四大工具就能自动共享 `coral-rv32`。

### `.inc` #4：`RISCVGenSubtargetInfo.inc`（调度资源表与调度类数组）

```cpp
// lib/Target/RISCV/RISCVGenSubtargetInfo.inc（Ch06 实测截取）
static const llvm::MCProcResourceDesc CoralZvtModelProcResources[] = {
  {"InvalidUnit", 0, 0, 0, 0},
  {"CoralUnitALU",      1, 0, 0, nullptr}, // #1
  {"CoralUnitBranch",   1, 0, 0, nullptr}, // #2
  {"CoralUnitCfg",      1, 0, 0, nullptr}, // #3
  ...
  {"CoralUnitTileMMA",  1, 0, 0, nullptr}, // #7
  {"CoralUnitTileMem",  1, 0, 0, nullptr}, // #8
  {"CoralUnitTileMove", 1, 0, 0, nullptr}, // #9
};

static const llvm::MCSchedClassDesc CoralZvtModelSchedClasses[] = { ... };
```

## 4. 可观测验证（Observe）：亲手查询 `.inc` 文件

在你的构建目录中直接检索这 4 份生成文件：

```bash
BUILD="${BUILD:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/build}"

grep -n -C 2 "VTMMS_TVV" "$BUILD/lib/Target/RISCV/RISCVGenMCCodeEmitter.inc" | head -n 20
grep -n -C 3 "DecoderTableZvt32" "$BUILD/lib/Target/RISCV/RISCVGenDisassemblerTables.inc" | head -n 15
grep -n -C 5 "PseudoVTMMS_TVV" "$BUILD/lib/Target/RISCV/RISCVGenMCPseudoLowering.inc" | head -n 20
```

## 5. 刻意破坏实验（Break-It Lab）：验证 `RISCVInstrInfoVPseudos.td` 两行映射的威力

在 `RISCVInstrInfoVPseudos.td` 里找到 `PseudoToVInst` 中的 `["_F32", ""]` 和 `["_F16", ""]`。思考：如果不加这两行，TableGen 在生成 `RISCVGenMCPseudoLowering.inc` 时，如何把 `PseudoVTFMM_F32_TVV` 映射到 MC 指令名？
- TableGen 的 `PseudoToVInst` 字符串替换会把 `Pseudo` 删掉得到 `VTFMM_F32_TVV`，由于 MC 层并没有叫 `VTFMM_F32_TVV` 的指令（只有 `VTFMM_TVV`），`PseudoVTFMM_F32_TVV` 会直接失去自动降级规则，在 `AsmPrinter` 阶段崩溃或输出非法伪指令名！

## 6. 进阶思考（Deep Dive）

- 为什么 Zvt 选择把指令放进独立的 `DecoderNamespace = "Zvt"` 而不是默认 `DecoderTable32`？（提示：思考与 RISC-V 其他标准或厂商自定义扩展在 `OP-VE` / `OP-V` 编码空间可能发生的编码冲突，以及 `DecoderList32[]` 按 Subtarget Feature 动态择表解码的机制。）

下一节：拆解 8 个 Feature 并解决 `Zve32f` 依赖过宽争议 → [L01.2 8 个 Zvt Feature 与 `Zve32x` 拆分](02-features-and-zve32x-split.md)。
