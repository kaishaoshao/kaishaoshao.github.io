# L06.2 编写 LLVM 24 `RISCVSchedCoralZvt.td`：`ReleaseAtCycles`、标量基线与 `InstRW`

## 1. 现场问题（Symptom）：照搬旧版 LLVM 调度模型教程在 LLVM 24 上直接 TableGen 报错

如果你按 LLVM 16/18 时代的老资料写调度模型，在 LLVM 24 上会立刻撞上 **3 个编译错误**：
1. **`ResourceCycles` 已被彻底移除**：在 LLVM 24 `TargetSchedule.td` 中，占用周期字段统一改名为 **`ReleaseAtCycles`**（旧名直接报未定义变量）；
2. **`ProcResource` 作用域错误**：`ProcResource<1>` 继承自 `SchedMachineModel SchedModel = ?;`，如果写在 `let SchedModel = CoralZvtModel in { ... }` 外面，`llvm-tblgen` 直接失败；
3. **伪指令名拼写与漏挂**：`MachineScheduler` 运行在 Pseudo 展开之前，如果 `InstRW` 只挂了 `VTMMS_TVV` 而没挂 `PseudoVTMMS_TVV`，则 `llvm-mca` 能过，但 `llc` 的 `MachineScheduler` 仍然看不到 Zvt 延迟！同时注意 RISCV 后端不存在叫 `PseudoVSETVL` 的指令（实际名称为 `PseudoVSETVLI`、`PseudoVSETVLIX0`、`PseudoVSETIVLI`）。

## 2. 动手实现（Implementation）：完整可编译的 `RISCVSchedCoralZvt.td`

新建 `llvm/lib/Target/RISCV/RISCVSchedCoralZvt.td`（参考上游最精简的 `RISCVSchedSyntacoreSCR1.td` 风格）：

```tablegen
//==- RISCVSchedCoralZvt.td - Coral RV32 Zvt Scheduling Definitions -*- tablegen -*-=//

def CoralZvtModel : SchedMachineModel {
  let MicroOpBufferSize = 0; // In-order execution
  let IssueWidth = 1;        // Single-issue baseline
  let LoadLatency = 4;
  let MispredictPenalty = 3;
  let CompleteModel = 0;     // Allow unmodeled instructions to fall back
}

def WriteCoralCfg      : SchedWrite;
def WriteCoralTileMem  : SchedWrite;
def WriteCoralTileMove : SchedWrite;
def WriteCoralTileMMA  : SchedWrite;
def WriteCoralVSet     : SchedWrite;

let SchedModel = CoralZvtModel in {

//===----------------------------------------------------------------------===//
// Processor resources (必须位于 let SchedModel = CoralZvtModel 作用域内！)
let BufferSize = 0 in {
  // 标量基线单元
  def CoralUnitALU      : ProcResource<1>; // Scalar Int ALU + VSETVLI
  def CoralUnitLSU      : ProcResource<1>; // Scalar Load/Store
  def CoralUnitMUL      : ProcResource<1>; // Scalar Int Multiply
  def CoralUnitDIV      : ProcResource<1>; // Scalar Int Divide
  def CoralUnitBranch   : ProcResource<1>; // Scalar Branch/Control Flow

  // Zvt 矩阵扩展单元
  def CoralUnitCfg      : ProcResource<1>; // msetmtype / msett*
  def CoralUnitTileMem  : ProcResource<1>; // vtle* / vtse*
  def CoralUnitTileMove : ProcResource<1>; // vtmv* / vtzero / vtdiscard
  def CoralUnitTileMMA  : ProcResource<1>; // vtmms / vtmmu / vtfmm*
}

//===----------------------------------------------------------------------===//
// 1. 标量 RV32IM + Zicsr 基线 WriteRes（保证混合代码在 llvm-mca 零报错）
def : WriteRes<WriteJmp, [CoralUnitBranch]>;
def : WriteRes<WriteJal, [CoralUnitBranch]>;
def : WriteRes<WriteJalr, [CoralUnitBranch]>;

def : WriteRes<WriteIALU32, [CoralUnitALU]>;
def : WriteRes<WriteIALU, [CoralUnitALU]>;
def : WriteRes<WriteShiftImm32, [CoralUnitALU]>;
def : WriteRes<WriteShiftImm, [CoralUnitALU]>;
def : WriteRes<WriteShiftReg32, [CoralUnitALU]>;
def : WriteRes<WriteShiftReg, [CoralUnitALU]>;
def : WriteRes<WriteIMul, [CoralUnitMUL]>;
def : WriteRes<WriteIMul32, [CoralUnitMUL]>;

let Latency = 16, ReleaseAtCycles = [16] in {
  def : WriteRes<WriteIDiv32, [CoralUnitDIV]>;
  def : WriteRes<WriteIDiv, [CoralUnitDIV]>;
  def : WriteRes<WriteIRem32, [CoralUnitDIV]>;
  def : WriteRes<WriteIRem, [CoralUnitDIV]>;
}

let Latency = 4, ReleaseAtCycles = [1] in {
  def : WriteRes<WriteSTB, [CoralUnitLSU]>;
  def : WriteRes<WriteSTH, [CoralUnitLSU]>;
  def : WriteRes<WriteSTW, [CoralUnitLSU]>;
  def : WriteRes<WriteSTD, [CoralUnitLSU]>;
  def : WriteRes<WriteLDB, [CoralUnitLSU]>;
  def : WriteRes<WriteLDH, [CoralUnitLSU]>;
  def : WriteRes<WriteLDW, [CoralUnitLSU]>;
  def : WriteRes<WriteLDD, [CoralUnitLSU]>;
}

def : WriteRes<WriteCSR, []>;
def : WriteRes<WriteNop, []>;
def : InstRW<[WriteIALU], (instrs COPY)>;

// 标量操作数 ReadAdvance（顺序核无前递提前，均为 0）
def : ReadAdvance<ReadJmp, 0>;
def : ReadAdvance<ReadJalr, 0>;
def : ReadAdvance<ReadCSR, 0>;
def : ReadAdvance<ReadStoreData, 0>;
def : ReadAdvance<ReadMemBase, 0>;
def : ReadAdvance<ReadIALU, 0>;
def : ReadAdvance<ReadIALU32, 0>;
def : ReadAdvance<ReadShiftImm, 0>;
def : ReadAdvance<ReadShiftImm32, 0>;
def : ReadAdvance<ReadShiftReg, 0>;
def : ReadAdvance<ReadShiftReg32, 0>;
def : ReadAdvance<ReadIDiv, 0>;
def : ReadAdvance<ReadIDiv32, 0>;
def : ReadAdvance<ReadIRem, 0>;
def : ReadAdvance<ReadIRem32, 0>;
def : ReadAdvance<ReadIMul, 0>;
def : ReadAdvance<ReadIMul32, 0>;

//===----------------------------------------------------------------------===//
// 2. 其他未建模扩展的标准回退
defm : UnsupportedSchedA;
defm : UnsupportedSchedF;
defm : UnsupportedSchedSFB;
defm : UnsupportedSchedV;
defm : UnsupportedSchedZabha;
defm : UnsupportedSchedZba;
defm : UnsupportedSchedZbb;
defm : UnsupportedSchedZbc;
defm : UnsupportedSchedZbs;
defm : UnsupportedSchedZbkb;
defm : UnsupportedSchedZbkx;
defm : UnsupportedSchedZfa;
defm : UnsupportedSchedZvk;
defm : UnsupportedSchedXsf;

//===----------------------------------------------------------------------===//
// 3. Zvt 矩阵扩展 WriteRes（可校准占位值）与 VSETVLI
def : WriteRes<WriteCoralCfg, [CoralUnitCfg]> {
  let Latency = 1;
  let ReleaseAtCycles = [1];
}
def : WriteRes<WriteCoralTileMem, [CoralUnitTileMem]> {
  let Latency = 4;
  let ReleaseAtCycles = [1];
}
def : WriteRes<WriteCoralTileMove, [CoralUnitTileMove]> {
  let Latency = 2;
  let ReleaseAtCycles = [1];
}
def : WriteRes<WriteCoralTileMMA, [CoralUnitTileMMA]> {
  let Latency = 16;
  let ReleaseAtCycles = [16];
}
def : WriteRes<WriteCoralVSet, [CoralUnitALU]> {
  let Latency = 1;
  let ReleaseAtCycles = [1];
}

//===----------------------------------------------------------------------===//
// 4. InstRW：同时映射 MC 真实指令（供 llvm-mca）与 Pseudo（供 MachineScheduler）
def : InstRW<[WriteCoralCfg],
             (instrs MSETMTYPE, MSETTN, MSETTM, MSETTK)>;

def : InstRW<[WriteCoralTileMem],
             (instrs VTLE8, VTLE16, VTLE32, VTLE64,
                     VTSE8, VTSE16, VTSE32, VTSE64,
                     PseudoVTLE8, PseudoVTLE16, PseudoVTLE32, PseudoVTLE64,
                     PseudoVTSE8, PseudoVTSE16, PseudoVTSE32, PseudoVTSE64)>;

def : InstRW<[WriteCoralTileMove],
             (instrs VTMV_V_T, VTMV_T_V, VTZERO, VTDISCARD,
                     PseudoVTMV_V_T_E8, PseudoVTMV_V_T_E16,
                     PseudoVTMV_V_T_E32, PseudoVTMV_V_T_E64,
                     PseudoVTMV_T_V_E8, PseudoVTMV_T_V_E16,
                     PseudoVTMV_T_V_E32, PseudoVTMV_T_V_E64,
                     PseudoVTZERO, PseudoVTDISCARD)>;

def : InstRW<[WriteCoralTileMMA],
             (instrs VTMMS_TVV, VTMMU_TVV, VTFMM_TVV, VTFMM_ALT_TVV,
                     PseudoVTMMS_TVV, PseudoVTMMU_TVV,
                     PseudoVTFMM_F32_TVV, PseudoVTFMM_F16_TVV,
                     PseudoVTFMM_ALT_TVV)>;

// 覆盖 UnsupportedSchedV 对 VSETVLI 的默认标记，使混合代码可被 llvm-mca 分析
def : InstRW<[WriteCoralVSet],
             (instrs VSETVLI, VSETIVLI, VSETVL,
                     PseudoVSETVLI, PseudoVSETVLIX0, PseudoVSETIVLI)>;

} // SchedModel = CoralZvtModel
```

### 挂接到 `RISCV.td` 与 `RISCVProcessors.td`

1. 在 `llvm/lib/Target/RISCV/RISCV.td` 的调度文件 include 区域加入：
   ```tablegen
   include "RISCVSchedCoralZvt.td"
   ```
2. 在 `llvm/lib/Target/RISCV/RISCVProcessors.td` 中将 `CORAL_RV32` 的第 2 个参数从 `NoSchedModel` 改为 `CoralZvtModel`；
3. 增量编译：
   ```bash
   ninja -C "$LLVM_BUILD" -j 24 llc llvm-mc llvm-mca
   ```

### 进阶建模：`SchedRead` / `ReadAdvance`（数据旁路）与多 uop MMA

上面的最小 `CoralZvtModel` 用 `WriteRes` + `ReleaseAtCycles` 先把 `llvm-mca` 和 `MachineScheduler` 跑通（延迟值如 `Latency = 16` 为**初始占位值**，正式芯片交付前须按 [L07.3](../07-verification-and-upstream/03-calibration-upstream-and-triton-handoff.md) 的 RTL 微基准逐项校准）。在需要更高精度的微架构建模时，可在同一模型内补充两项精细刻画：

```tablegen
// 1. 多 uop 矩阵乘累加：若硬件把 1 条 vtmms.tvv 在解码/发射级拆成 4 个微操作
//    分拍占用矩阵引擎端口，可用 NumMicroOps 与多周期 ReleaseAtCycles 联合刻画：
def WriteZvtMMA_MultiUop : SchedWriteRes<[CoralZvtMMA]> {
  let Latency = 16;           // 待 RTL 校准：端到端结果写回延迟
  let NumMicroOps = 4;        // 解码/派发占 4 个 uop 槽位
  let ReleaseAtCycles = [4];  // 吞吐率：每 4 拍可发射下一条独立 MMA
}

// 2. SchedRead + ReadAdvance：若硬件支持背靠背 MMA 累加器内部旁路（accumulator forwarding），
//    允许后继 vtmms.tvv 提前 8 拍读取同一 mt 累加器，而非苦等完整写回：
def ReadZvtAcc : SchedRead;
def : ReadAdvance<ReadZvtAcc, 8, [WriteZvtMMA_MultiUop]>;
```

### 进阶补全：支持 RV32F 与 `Zve32x`（以及 `llvm-mca` 动态 LMUL 改写的深坑！）

如果真实算子不只是 `addi + vsetvli + Zvt`，还包含完整的向量载入/后处理与标量浮点（见 `examples/gemm_epilogue.s`：`vsetvli` + `vle8.v` + `vtmms.tvv` + `vadd.vv` + `vse8.v` + `fadd.s` + `fmul.s`），还需要补齐两项（完整代码见 `examples/patches/01-coral-zvt-backend-enhancements.patch`）：

1. **标量浮点单元**：新增 `CoralUnitFPALU` / `CoralUnitFPDivSqrt`，替换 `UnsupportedSchedF` 为标准 `WriteFAdd32`/`WriteFMul32`/`WriteFMA32`/`WriteFDiv32` 等；
2. **RVV 向量单元与 `PseudoV*` `instregex` 映射**：新增 `CoralUnitVALU` / `CoralUnitVMem`。**关键坑点**：在 LLVM 24 中，单跑 `vle8.v` 时 `llvm-mca` 匹配的是 MC 指令 `VLE8_V`，但一旦前面出现了 `vsetvli ..., m1`，`RISCVCustomBehaviour.cpp` 中的 `RISCVInstrumentManager` 会把 `VLE8_V` 动态改写为对应 LMUL 的 **`PseudoVLE8_V_M1`**！因此必须用 `instregex` 同时覆盖 MC 指令与全系列 `PseudoV*`：
   ```tablegen
   def : InstRW<[WriteCoralVMem], (instrs VLE8_V, VLE16_V, VLE32_V, VSE8_V, VSE16_V, VSE32_V)>;
   def : InstRW<[WriteCoralVMem], (instregex "^PseudoVL(E8|E16|E32)_V_.*$", "^PseudoVS(E8|E16|E32)_V_.*$")>;
   def : InstRW<[WriteCoralVALU], (instregex "^PseudoV(ADD|SUB|AND|OR|XOR)_(VV|VX|VI)_.*$", "^PseudoVMV_V_(V|X|I)_.*$")>;
   ```

实测对 12 条指令的完整 GEMM + RVV + FP32 后处理序列（`examples/gemm_epilogue.s`）运行 `llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 -iterations=50`，零报错输出 13 个资源列（`Total Cycles: 1752`, `Block RThroughput: 16.0`，其中 `CoralUnitFPALU=2.00`, `CoralUnitVALU=1.00`, `CoralUnitVMem=3.00`, `CoralUnitTileMMA=16.00`）！

## 3. 可观测验证（Observe）：混合标量 + `vsetvli` + Zvt 实测报告

运行 `llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 -iterations=100 examples/zvt-mixed.s`，实测输出如下：

```text
Iterations:        100
Instructions:      700
Total Cycles:      2002
Total uOps:        700

Dispatch Width:    1
uOps Per Cycle:    0.35
IPC:               0.35
Block RThroughput: 16.0

[1]    [2]    [3]    [4]    [5]    [6]    Instructions:
 1      1     1.00                        addi	a0, a0, 16
 1      1     1.00                  U     vsetvli	t0, a0, e8, m1, ta, ma
 1      1     1.00                  U     msetmtype	a0, a1
 1      2     1.00                        vtzero	mt0
 1      4     1.00    *                   vtle8	a0, (a1)
 1      16    16.00                       vtmms.tvv	mt0, v8, v10
 1      2     1.00                        vtmv.v.t	v8, a0

Resource pressure per iteration:
[0]    [1]    [2]    [3]    [4]    [5]    [6]    [7]    [8]
2.00    -     1.00    -      -      -     16.00  1.00   2.00
```

其中 `[0]=CoralUnitALU(2.00)`、`[2]=CoralUnitCfg(1.00)`、`[6]=CoralUnitTileMMA(16.00)`、`[7]=CoralUnitTileMem(1.00)`、`[8]=CoralUnitTileMove(2.00)`，每一拍的归属一目了然！

## 4. 刻意破坏实验（Break-It Lab）：验证 `-mtune=coral-rv32` 独立生效

运行：

```bash
llc -mtriple=riscv32 -mcpu=generic-rv32 -mtune=coral-rv32 \
  -mattr=+zvtbase,+zvt8e,+zvti8i32mm -run-pass=machine-scheduler \
  examples/zvt-sched.mir -o /dev/null
```

验证在不改变 `-mcpu=generic-rv32` ISA 的前提下，`-mtune=coral-rv32` 能够单独切换调度模型。

## 5. 进阶思考（Deep Dive）

- `WriteCoralVSet` 用 `InstRW` 覆盖了 `UnsupportedSchedV` 中 `VSETVLI` 的调度类，为什么 TableGen 允许 `InstRW` 覆盖同一 `SchedModel` 下的 `WriteRes`？如果我们在同一模型里对 `VSETVLI` 写了**两条**不同的 `InstRW`，`llvm-tblgen` 会怎么处理？

下一节：全书最具启发性的微架构协同实验——读懂双缓冲 GEMM 循环的 `llvm-mca -timeline` 甘特图！ → [L06.3 双缓冲 GEMM 甘特图与微架构协同实验](03-double-buffer-mca-and-hw-codesign.md)。
