# L04.3 进阶架构设计：如何把静态 `TR` 演进为可分配的虚拟 Tile 寄存器

## 1. 现场问题（Symptom）：什么时候“上层手动编号 `mt0..mt15`”会不够用？

在简单的 GEMM 微核里，上层 MLIR/Triton 手动指定 `mt0`/`mt1` 很轻松。但一旦进入复杂融合算子（如 **FlashAttention** 的 `Q·K^T` → `Softmax` → `P·V` 连续多级矩阵乘、多分支残差连接或自动循环展开），手动硬编码 tile 号会迅速失控：
- 不同算子块互相踩 tile；
- 活跃 tile 超过 16 个时，上层必须手写复杂的片上 DTCM 临时搬出/搬回逻辑；
- 无法享受 LLVM `Greedy Register Allocator` 的 live-range splitting 与 rematerialization（对 `vtzero` 直接重算而免去整块溢出）。

LLVM 上游已经为 **Intel AMX**（`tmm0`–`tmm7`）跑通了完整的“虚拟 Tile 寄存器分配”机制。本节给出把 Coral `TR` 演进为可分配寄存器的 **4 大支柱 + 具体 LLVM 24 C++ 接口骨架**。

## 2. 底层原理（Under the Hood）：让 `Greedy RA` 接管 `TR` 的 4 大支柱

### 支柱 1：IR 一等类型（Opaque Target Extension Type）
不再传 `i32 immarg`，而是像 `x86_amx` 一样定义目标扩展类型 `target("riscv.zvt.tile")`：

```llvm
; 演进后的 SSA 形态：Tile 成为一等 SSA 值！
%t0 = call target("riscv.zvt.tile") @llvm.riscv.zvt.vtzero()
%t1 = call target("riscv.zvt.tile") @llvm.riscv.zvt.vtmms.tvv(
        target("riscv.zvt.tile") %t0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
call void @llvm.riscv.zvt.vtse8(target("riscv.zvt.tile") %t1, ptr %c_ptr)
```

这一步直接从根上消灭了 **Ch01.4 的 GVN 漏洞** 和 **Ch04.2 的跨内联踩 tile 问题**：因为 `%t1` 显式消费 `%t0`，SSA Def-Use 链精确表达了每个 tile 的生命周期，无需再靠粗暴全局副作用串行化。

### 支柱 2：Two-Address 原地累加与可重算标记（TableGen）

```tablegen
// 1. 标记 vtzero 可重算（isReMaterializable）：遇到寄存器压力时直接丢弃重算，省去 1KB 溢出！
let isReMaterializable = 1, isAsCheapAsAMove = 1 in
def PseudoVTZERO_ALLOC : RISCVVPseudo<(outs TR:$rd), (ins)>;

// 2. 矩阵乘原地累加采用 Tied Operand（$rd = $rd_in）
let Constraints = "$rd = $rd_in" in
def PseudoVTMMS_TVV_ALLOC
    : RISCVVPseudo<(outs TR:$rd),
                   (ins TR:$rd_in, VR:$vs2, VR:$vs1)>;
```

`TwoAddressInstructionPass` 与 `RegisterCoalescer` 看到 `$rd = $rd_in` 后，会自动把 `%t0` 和 `%t1` 合并到同一个物理 `mtN` 实现零拷贝累加；仅当 `%t0` 在累加后仍被另一条分支使用时才触发一次 tile 拷贝。

### 支柱 3：解除 Reserved 标记 + 实现 3 个核心 `RISCVInstrInfo` 虚函数

在 `RISCVRegisterInfo.td` 中为 `TR` 声明固定溢出尺寸与对齐（例如 16×16×32-bit = 1024 字节、64 字节对齐）：

```tablegen
def TR : RegisterClass<"RISCV", [untyped], 512, (sequence "T%u", 0, 15)> {
  let Size = 8192; // 1024 bytes per 16x16x32-bit tile
}
```

然后在 `llvm/lib/Target/RISCV/RISCVInstrInfo.cpp` 中实现 RA 必调的 3 个虚函数骨架：

```cpp
// 1. 溢出到栈/DTCM 槽：storeRegToStackSlot
void RISCVInstrInfo::storeRegToStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, Register SrcReg,
    bool IsKill, int FI, const TargetRegisterClass *RC,
    Register VReg, MachineInstr::MIFlag Flags) const {
  if (RISCV::TRRegClass.hasSubClassEq(RC)) {
    DebugLoc DL = (I != MBB.end()) ? I->getDebugLoc() : DebugLoc();
    // 展开为 PseudoVTSE32_SPILL（在 eliminateFrameIndex 阶段把 FI 转为 sp+offset，
    // 并将分配好的物理 tile 号 SrcReg 经 li 装入临时 GPR rs2 后发射 vtse32）
    BuildMI(MBB, I, DL, get(RISCV::PseudoVTSE32_SPILL))
        .addReg(SrcReg, getKillRegState(IsKill))
        .addFrameIndex(FI);
    return;
  }
  ...
}

// 2. 从栈/DTCM 槽回填：loadRegFromStackSlot
void RISCVInstrInfo::loadRegFromStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, Register DestReg,
    int FI, const TargetRegisterClass *RC, Register VReg,
    unsigned SubIdx, MachineInstr::MIFlag Flags) const {
  if (RISCV::TRRegClass.hasSubClassEq(RC)) {
    DebugLoc DL = (I != MBB.end()) ? I->getDebugLoc() : DebugLoc();
    BuildMI(MBB, I, DL, get(RISCV::PseudoVTLE32_RELOAD), DestReg)
        .addFrameIndex(FI);
    return;
  }
  ...
}

// 3. 物理 Tile 间拷贝：copyPhysReg（Zvt 无 mt-to-mt 指令，需借助临时向量或栈中转）
void RISCVInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                 MachineBasicBlock::iterator MBBI,
                                 const DebugLoc &DL, Register DstReg,
                                 Register SrcReg, bool KillSrc,
                                 bool RenamableDest, bool RenamableSrc) const {
  if (RISCV::TRRegClass.contains(DstReg, SrcReg)) {
    // 方案：分配临时 tile 栈槽，经 vtse32(SrcReg) -> vtle32(DstReg) 中转，
    // 或在硬件支持逐行搬运时展开为 16 次 vtmv.v.t + vtmv.t.v
    ...
    return;
  }
  ...
}
```

### 支柱 4：Spill 栈槽与 `mtype` 协同（最隐蔽的硬件约束）
普通标量寄存器宽度恒定（32 bit），但 Zvt 的一个 tile 占多少字节取决于当前的 `mtype`/`tm`/`tn`：
- 若硬件为固定 16×16×32-bit（1024 字节），可在 `TR` 上固定 `Size = 8192` 并按 64 字节对齐分配 `FrameIndex`；
- 若支持动态可变形状，则必须像 Intel AMX 的 `X86PreTileConfig` Pass 一样，在 RA 前把每个 tile 的形状元数据绑定到栈槽，溢出/回填前确保 `mtype` 兼容。

## 3. 方案对比：静态 `TR` vs 虚拟可分配 `TR`

| 维度 | 静态 `TR`（当前补丁） | 虚拟可分配 `TR`（演进方案） |
| --- | --- | --- |
| 实现复杂度 | 极低（~50 行 C++） | 中高（IR 类型 + Tied Pseudo + Spill/Reload + FrameIndex 展开） |
| 谁负责 Tile 分配 | 上层 MLIR/Triton 或手写汇编 | LLVM `Greedy RA` 自动分配、切分与重算 |
| 跨函数调用安全性 | 需上层遵守铁律 | 由 ABI + `RegMask` 自动保护 |
| 融合大算子扩展性 | 超过 16 个 tile 极难手工维护 | 自动 Live-Range Splitting & `vtzero` Rematerialization |
| 适用阶段 | 芯片 bring-up、固定 microkernel | 通用 AI 编译器、FlashAttention 级复杂融合图 |

## 4. 进阶思考（Deep Dive）

1. 在 CoralNPU 片上 DTCM 容量有限的背景下，如果 `storeRegToStackSlot` 把 1KB 的 tile 溢出到了慢速 DDR 栈上，性能可能会暴跌 10 倍。为什么工业界 AI 编译器（如 Triton/IREE）普遍采用“**MLIR 层做全局片上 Scratchpad 规划 + LLVM 层仅在超限时兜底溢出**”的混合分层策略？
2. 查阅 LLVM 上游 `llvm/lib/Target/X86/X86TileConfig.cpp` 和 `X86FastTileConfig.cpp`，对比 AMX 的 `ldtilecfg` 与 Zvt 的 `msetmtype` 如何在寄存器分配前后协同配置寄存器形状。

第 4 章把 Tile 寄存器的现状与演进讲透了。下一章进入全书最硬核的后端 Pass 实战：**吃透 `RISCVInsertVSETVLI` 三阶段数据流格，复现真实 `vadd.vv` 干扰事故，并动手验证我们刚刚编进 LLVM 24 的 `RISCVZvtHazardVerifier` Pass！** → [第 5 章 VSETVLI 数据流与手写 Hazard Pass](../05-vsetvli-and-hazard-pass/README.md)。
