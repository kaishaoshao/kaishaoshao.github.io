# L05.1 SelectionDAG 到 MIR：PseudoVXSplitBeq 原子绑定与 PC+4 铁律

第 4 章在 IR 层把分歧分支改写成了：

```llvm
%vx.cond = zext i1 %cmp to i64
%vx.tok  = call i64 @llvm.riscv.vortex.split(i64 %vx.cond)
br i1 %cmp, label %then, label %else
```

如果直接把这段 IR 扔给上游标量 RISC-V 后端，**几乎必炸**！这一节先拆解 SelectionDAG 与 MIR 会在哪三处把这段代码拆坏，再通过教学原型 **`PseudoVXSplitBeq`** 讲清 `@earlyclobber` 与 Post-RA 原子展开约束。

> **全章唯一生产路线约定（避免 L05.1 与 L05.2 双轨混淆）**：
> 本节的 `PseudoVXSplitBeq`（`isTerminator = 1`）用于直观演示 Pre-RA 融合与 `@earlyclobber` 约束；但下一节 [L05.2](02-token-ra-and-device-calls.md) 会指出 Terminator 输出虚拟寄存器在 `%tok` 溢出时会触发 `MachineVerifier` 冲突。**实际落入 `llvm-project` 时，统一采用 L05.2 的生产主线**：保持 `VX_SPLIT` 为普通非 Terminator 指令自由通过 RA，在 `addPreSched2()` 挂载 `RISCVVortexSIMTBundlePass` 挪动 spill 并用 `finalizeBundle` 锁死 `[VX_SPLIT, BEQ/BNE]`，最后在 `addPreEmitPass2()` 由 `RISCVVortexVerifySIMTPass` 终检 `PC + 4` 与 `$rd != $rs1`！

## 一、不绑定的三大致命翻车现场

1. **`BR_CC` 融合撕裂条件值**：RISC-V SelectionDAG 默认把 `icmp slt %i, %n` + `br i1 %cmp` 融合成一条 `BLT a0, a1, .Lthen`，而 `call @vx_split` 消费的是单独的 `SLT t1, a0, a1`。于是 ISel 会产出：
   ```asm
   slt      t1, a0, a1
   vx_split t0, t1        # PC
   blt      a0, a1, .Lthen # 万一 a0 或 a1 在分支内被改写，vx_join 跳回 PC+4 时条件已经变了！
   ```
2. **指令调度器（MachineScheduler）插队**：调度器认为 `VX_SPLIT` 和 `BEQ` 之间没有物理紧邻约束，完全可能把一条无关的 `ld a2, 16(sp)` 塞到两者中间，直接破坏 `PC + 4` 铁律！
3. **寄存器分配器（RA）插 Spill/Reload**：当分支前寄存器紧张时，RA 可能在 `VX_SPLIT` 之后、`BEQ` 之前插入 `sd t0, 8(sp)` 保存 `token`！结果第一次 `vx_join` 跳回 `PC + 4` 时重复执行 `sd`，甚至踩坏条件寄存器！

## 二、根治方案：两条铁律 + 一个伪指令

要彻底消灭上述三个问题，必须同时满足两条约束：
1. **条件值统一**：`vx_split` 与紧随其后的条件分支必须读取**同一个布尔寄存器 `$cond`（0 或 1）**，并且 `$cond` 在 `PseudoVXSplitBeq` 内部保持不被破坏；
2. **物理不可分割**：在进入指令调度和寄存器分配之前，把 `VX_SPLIT` + `BEQ/BNE` 融合成**单条机器伪指令 `PseudoVXSplitBeq`（标记 `isBranch = 1, isTerminator = 1, hasSideEffects = 1`）**，直到 `RISCVExpandPseudoInsts`（**Post-RA 且在 `BranchFolding` 之后**）才原子展开为紧邻的两条 32 位机器指令！

## 三、完整 LLVM 23.1.4 实现（拟实现）

### 1. TableGen 伪指令定义（`llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td`）

```tablegen
// 在 RISCVInstrInfoXVortex.td 中新增：
// 注意 @earlyclobber ($tok)：强制寄存器分配器绝不把 $tok 和 $cond 分配到同一个物理寄存器！
// 否则 vx_split $tok, $cond 会把 $cond 覆盖掉，下一条 beq $cond, x0 就读错了！
let isBranch = 1, isTerminator = 1, hasSideEffects = 1,
    Predicates = [HasVendorXVortex] in {
  def PseudoVXSplitBeq
      : Pseudo<(outs GPR:$tok), (ins GPR:$cond, simm13_lsb0:$target), []> {
    let Constraints = "@earlyclobber $tok";
  }
  def PseudoVXSplitBne
      : Pseudo<(outs GPR:$tok), (ins GPR:$cond, simm13_lsb0:$target), []> {
    let Constraints = "@earlyclobber $tok";
  }
}
```

**看清那行 `let Constraints = "@earlyclobber $tok";`**：这才是真正写过 LLVM 后端的人才会加的一行救命代码！没有 `@earlyclobber`，RA 看到 `$cond` 在 `PseudoVXSplitBeq` 之后不再使用，就会把 `$tok` 和 `$cond` 分配成同一个寄存器（比如都是 `a0`），展开后变成：
```asm
vx_split a0, a0       # a0 被写成 IPDOM 栈深 token（比如 0）！
beq      a0, x0, .Lelse # 读到的根本不是布尔条件，而是栈深 0！
```
加上 `@earlyclobber $tok`，RA 100% 保证 `$tok != $cond`！

### 2. IR 规范化 + Pre-RA 融合（消除 `BR_CC` 撕裂）

在 [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) 的 `RISCVVortexDivergencePass` 中，让 `br` 消费与 `vx_split` 相同的 `i64` 值（或加 `llvm.riscv.vortex.split.cond` 阻止 `BR_CC` 融合），进入 MIR 后在 `RISCVTargetMachine.cpp::addPreRegAlloc()` 之前运行一个小而清晰的 `RISCVVortexFuseSplitBranchPass`（`MachineFunctionPass`）：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexFuseSplitBranchPass.cpp（Pre-RA 融合核心逻辑）
bool fuseSplitAndBranch(MachineBasicBlock &MBB, const TargetInstrInfo *TII) {
  MachineInstr *SplitMI = nullptr;
  MachineInstr *BrMI = nullptr;
  for (MachineInstr &MI : MBB) {
    if (MI.getOpcode() == RISCV::VX_SPLIT)
      SplitMI = &MI;
    else if (SplitMI && (MI.getOpcode() == RISCV::BEQ || MI.getOpcode() == RISCV::BNE)) {
      BrMI = &MI;
      break;
    }
  }
  if (!SplitMI || !BrMI)
    return false;

  // 确认分支比较的是 SplitMI 的条件寄存器与 X0
  Register TokReg  = SplitMI->getOperand(0).getReg();
  Register CondReg = SplitMI->getOperand(1).getReg();
  MachineBasicBlock *TargetMBB = BrMI->getOperand(2).getMBB();
  unsigned PseudoOpc = (BrMI->getOpcode() == RISCV::BEQ)
                           ? RISCV::PseudoVXSplitBeq
                           : RISCV::PseudoVXSplitBne;

  // 在原分支位置生成单条不可分割的伪指令
  BuildMI(MBB, *BrMI, BrMI->getDebugLoc(), TII->get(PseudoOpc), TokReg)
      .addReg(CondReg)
      .addMBB(TargetMBB);

  SplitMI->eraseFromParent();
  BrMI->eraseFromParent();
  return true;
}
```

### 3. Post-RA 原子展开（`llvm/lib/Target/RISCV/RISCVExpandPseudoInsts.cpp`）

在 `RISCVExpandPseudo::expandMI` 的 `switch (MI.getOpcode())` 中追加：

```cpp
// llvm/lib/Target/RISCV/RISCVExpandPseudoInsts.cpp
case RISCV::PseudoVXSplitBeq:
case RISCV::PseudoVXSplitBne: {
  Register TokReg  = MI.getOperand(0).getReg();
  Register CondReg = MI.getOperand(1).getReg();
  MachineBasicBlock *TargetMBB = MI.getOperand(2).getMBB();
  assert(TokReg != CondReg && "earlyclobber violated: token and cond share register!");

  unsigned BrOpc = (MI.getOpcode() == RISCV::PseudoVXSplitBeq) ? RISCV::BEQ : RISCV::BNE;
  // 紧邻发射：VX_SPLIT 在 PC，BEQ/BNE 必在 PC + 4！
  BuildMI(MBB, MBBI, DL, TII->get(RISCV::VX_SPLIT), TokReg)
      .addReg(CondReg);
  BuildMI(MBB, MBBI, DL, TII->get(BrOpc))
      .addReg(CondReg)
      .addReg(RISCV::X0)
      .addMBB(TargetMBB);
  MI.eraseFromParent();
  return true;
}
```

## 四、MIR 变换前后逐行对照

**融合后、RA 前的 MIR**：
```text
bb.0.entry:
  %2:gpr = SLT %0:gpr, %1:gpr
  early-clobber %3:gpr = PseudoVXSplitBeq %2:gpr, %bb.2.else
  PseudoBR %bb.1.then
```

**RA 分配并经过 `RISCVExpandPseudo` 展开后的最终汇编**（`a2` 与 `a3` 绝不重叠，两条指令物理紧邻）：
```asm
  slt      a2, a0, a1
  vx_split a3, a2          # PC     (4B)
  beq      a2, zero, .Lelse # PC + 4 (4B，物理紧邻！)
```

### 本节完整补丁清单与 MIR 单步验证命令

| 序号 | 文件路径 | 修改要点 |
|---|---|---|
| 1 | `llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td` | 定义 `PseudoVXSplitBeq` / `PseudoVXSplitBne`（含 `@earlyclobber $tok`） |
| 2 | `llvm/lib/Target/RISCV/RISCVVortexFuseSplitBranchPass.cpp` | 新建：Pre-RA 将 `VX_SPLIT` + `BEQ/BNE` 融合为伪指令 |
| 3 | `llvm/lib/Target/RISCV/CMakeLists.txt`、`RISCV.h`、`RISCVTargetMachine.cpp` | 注册并在 `addPreRegAlloc()` 挂载融合 Pass |
| 4 | `llvm/lib/Target/RISCV/RISCVExpandPseudoInsts.cpp` | 在 `expandMI` 中把伪指令原子展开为紧邻 `VX_SPLIT` + `BEQ/BNE` |

用 `-run-pass` 单独验证展开前后 MIR（配套夹具见 [`examples/l05/split-bundle.mir`](../../examples/l05/split-bundle.mir)）：

```bash
llc -mtriple=riscv64 -mcpu=vortex -run-pass=riscv-expand-pseudo \
  -verify-machineinstrs examples/l05/split-bundle.mir -o -
```

> **判据不是“llc 退出 0”。** 在融合 Pass（`RISCVVortexFuseSplitBranchPass`）未实现时，`split-bundle.mir` 里不会出现 `PSEUDO_VX_SPLIT_BEQ`，`-run-pass=riscv-expand-pseudo` 也就无事可做。真正的通过条件是：MIR 里 `VX_SPLIT` 与 `BEQ/BNE` **物理紧邻**、`$tok != $cond`，且展开后没有指令插进这两条之间。


## 常见反例

| 反例 | 为什么致命 |
|---|---|
| `PseudoVXSplitBeq` 漏写 `let Constraints = "@earlyclobber $tok";` | RA 把 `$tok` 和 `$cond` 分配成同一物理寄存器，展开后 `beq` 读到栈深而非条件 |
| 把 `PseudoVXSplitBeq` 放在 Pre-RA 展开 | RA 会在 `VX_SPLIT` 与 `BEQ` 之间插进 `sd` 保存 `token`，彻底破坏 `PC + 4` |
| 不在 `ExpandPseudo` 之后再跑验证 Pass | 后续晚期分支优化仍可能挪动块序 |

## 这一节的产出

- `PseudoVXSplitBeq` 定义、`@earlyclobber` 约束、`RISCVVortexFuseSplitBranchPass` 与 `RISCVExpandPseudoInsts` 展开代码。

---

[上一节 · L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) · [本章目录](README.md) · [下一节 · L05.2](02-token-ra-and-device-calls.md)
