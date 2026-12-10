# L05.3 机器层新增分支治理：emitSelectPseudo、Zicond 与 VerifySIMTPass

这是把标量 RISC-V 后端改造成 SIMT 后端时**最隐蔽、最致命的一类 Bug**：你的 IR 里完全没有条件分支（只有一个无分支的 `select`），`RISCVVortexDivergencePass` 什么也没看见，结果到了机器码生成阶段，上游 RISC-V 后端自己偷偷展开出了真正的条件跳转！

## 一、罪魁祸首：`RISCVISelLowering.cpp::emitSelectPseudo`

看一段极普通的 HIP 代码：

```cpp
float v = (i < n) ? a[i] : 0.0f;
```

Clang 在 `-O2` 下（或 `SimplifyCFG` 之后）常把简单条件赋值折叠成 IR `select`：

```llvm
%cmp = icmp slt i64 %i, %n
%v   = select i1 %cmp, float %x, float 0.000000e+00
```

上游 RISC-V 后端在 `llvm/lib/Target/RISCV/RISCVISelLowering.cpp` 中，对于无法直接用单条条件移动指令完成的 `select`，会先生成伪指令 `Select_GPR_Using_CC_GPR` / `Select_FPR32_Using_CC_GPR`，再在 `emitSelectPseudo` 里**凭空新建三个 `MachineBasicBlock` 并插入条件分支**：

```asm
  beq   a2, zero, .Lfalse     # <-- 未受 vx_split 保护的机器层新分支！
  fmv.s fa0, fa1
  j     .Lend
.Lfalse:
  fmv.s fa0, fa2
.Lend:
```

混合 lane 执行这段机器码时，部分 lane 真、部分 lane 假，没有 `vx_split`/`vx_join`，结果直接静默出错，而且 `llc -verify-machineinstrs` **完全不会报错**！

## 二、分层治理：整数走 `+zicond`，浮点走位选择或禁展开

### 1. 整数 `select`：Vortex 默认开启 `FeatureStdExtZicond`

核对 `VX_config.toml`，`VX_CFG_EXT_ZICOND_ENABLE = true`！因此只要目标开启 `+zicond`，上游 RISC-V 后端会自动把整数 `select` 降成纯无分支指令序列：

```asm
# %v = select i1 %cmp, i64 %a, i64 %b  (开 +zicond)
czero.eqz t0, a0, a2    # cmp == 0 时清零，保留 cmp != 0 时的 a
czero.nez t1, a1, a2    # cmp != 0 时清零，保留 cmp == 0 时的 b
or        a0, t0, t1    # 无任何分支！
```

实测对照命令：
```bash
llc -mtriple=riscv64 -mcpu=vortex select_int.ll -o - | rg 'czero|\bb(ne|eq)\b'
llc -mtriple=riscv64 -mcpu=vortex -mattr=-zicond select_int.ll -o - | rg 'czero|\bb(ne|eq)\b'
```

### 2. 浮点 `select`（`f32`/`f64`）：Zicond 救不了，必须在 Lowering 截断！

**极易遗漏的盲区**：`czero.eqz`/`czero.nez` 只能操作整数通用寄存器 `GPR`，不能操作浮点寄存器 `FPR32`/`FPR64`！所以上面的 `select i1 %cmp, float %x, float %y` 即使开了 `+zicond`，上游 RISC-V 后端依然会退回到 `Select_FPR32_Using_CC_GPR` → `emitSelectPseudo` 生成条件分支！

**在 `RISCVISelLowering.cpp` 中的干净工程解法**（拟实现）：
在 `RISCVTargetLowering::lowerSELECT` 中，当 `Subtarget.hasVendorXVortex() && Subtarget.hasStdExtZicond()` 且遇到 `f32`/`f64` 类型的 `ISD::SELECT` 时，**把两个浮点操作数 bitcast 到整数寄存器（`fmv.x.w` / `fmv.x.d`），用整数 `czero.eqz` + `czero.nez` + `or` 做无分支选择，再 bitcast 回浮点寄存器（`fmv.w.x` / `fmv.d.x`）**！

```cpp
// llvm/lib/Target/RISCV/RISCVISelLowering.cpp（lowerSELECT 中针对 Vortex FP select 拟实现）
if (Subtarget.hasVendorXVortex() && Subtarget.hasStdExtZicond() &&
    (VT == MVT::f32 || VT == MVT::f64)) {
  MVT IntVT = (VT == MVT::f32) ? MVT::i32 : MVT::i64;
  SDValue TrueI  = DAG.getBitcast(IntVT, TrueV);
  SDValue FalseI = DAG.getBitcast(IntVT, FalseV);
  SDValue SelI   = DAG.getNode(ISD::SELECT, DL, IntVT, CondV, TrueI, FalseI);
  return DAG.getBitcast(VT, SelI); // 零条件分支！完全走 Zicond 路径
}
```

这一小段 7 行代码，把浮点 `select` 产生机器层裸分支的隐患彻底消灭在 SelectionDAG 阶段（注意：仅适用于值已算好的纯 `select`；若两侧含条件访存，仍需保留 `if` 分歧避免越界读）。

## 三、防护后期 MIR Pass 与终极守卫：`RISCVVortexVerifySIMTPass`

除了 `emitSelectPseudo`，`-O2` 下的 `BranchFolding` 与 `MachineBlockPlacement` 也可能破坏 `vx_split` 与条件分支的紧邻关系或合并含 `vx_join` 的块。守住底线的最佳方式，是在 `RISCVTargetMachine.cpp::addPreEmitPass2()` 末尾挂一个**零开销静态检查 Pass**——一旦任何上游优化破坏了 SIMT 铁律，**立刻在编译期报错终止，绝不让坏机器码溜进 SimX**：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexVerifySIMTPass.cpp（发射前最终守卫，拟实现）
#include "RISCV.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"

using namespace llvm;

namespace {
class RISCVVortexVerifySIMT : public MachineFunctionPass {
public:
  static char ID;
  RISCVVortexVerifySIMT() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto &ST = MF.getSubtarget<RISCVSubtarget>();
    if (!ST.hasVendorXVortex())
      return false;

    for (const MachineBasicBlock &MBB : MF) {
      const MachineInstr *Prev = nullptr;
      // 使用 MBB.instrs() 穿透 BUNDLE 头部，确保即使单独 -run-pass 未先拆包也不会漏检！
      for (const MachineInstr &MI : MBB.instrs()) {
        if (MI.isBundle() || MI.isDebugInstr() || MI.isMetaInstruction())
          continue;
        // 铁律 1：VX_SPLIT / VX_SPLIT_N 自身禁止 rd == rs1（否则 token 覆写条件寄存器！）
        if (MI.getOpcode() == RISCV::VX_SPLIT ||
            MI.getOpcode() == RISCV::VX_SPLIT_N) {
          if (MI.getOperand(0).getReg() == MI.getOperand(1).getReg()) {
            MF.getFunction().getContext().emitError(
                "Vortex SIMT violation: vx_split rd aliases rs1 (cond clobbered) in " +
                MF.getName());
            return false;
          }
        }
        // 铁律 2：VX_SPLIT / VX_SPLIT_N 的下一条真实机器指令必须是条件分支（PC + 4）
        if (Prev && (Prev->getOpcode() == RISCV::VX_SPLIT ||
                     Prev->getOpcode() == RISCV::VX_SPLIT_N)) {
          if (!MI.isConditionalBranch()) {
            MF.getFunction().getContext().emitError(
                "Vortex SIMT violation: vx_split not immediately followed by branch in " +
                MF.getName());
            return false;
          }
        }
        Prev = &MI;
      }
      // 铁律 3：块尾绝不能以裸 VX_SPLIT 结束（缺紧邻条件分支）
      if (Prev && (Prev->getOpcode() == RISCV::VX_SPLIT ||
                   Prev->getOpcode() == RISCV::VX_SPLIT_N)) {
        MF.getFunction().getContext().emitError(
            "Vortex SIMT violation: block ends with bare vx_split in " + MF.getName());
        return false;
      }
    }
    return false;
  }
};
} // namespace

char RISCVVortexVerifySIMT::ID = 0;
INITIALIZE_PASS(RISCVVortexVerifySIMT, "riscv-vortex-verify-simt",
                "RISCV Vortex SIMT Machine Verification", false, false)

FunctionPass *llvm::createRISCVVortexVerifySIMTPass() {
  return new RISCVVortexVerifySIMT();
}
```

### 挂载点与浮点 `select` 回归测试

1. `llvm/lib/Target/RISCV/CMakeLists.txt` 加入 `RISCVVortexVerifySIMTPass.cpp`；
2. `llvm/lib/Target/RISCV/RISCV.h` 声明 `createRISCVVortexVerifySIMTPass()` 与 `initializeRISCVVortexVerifySIMTPass(PassRegistry &)`；
3. `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`：
   - 在 `LLVMInitializeRISCVTarget` 注册 `initializeRISCVVortexVerifySIMTPass(*PR);`；
   - 在 `RISCVPassConfig::addPreEmitPass2()` **最后两行**（`createRISCVExpandPseudoPass()` 与 `createRISCVExpandAtomicPseudoPass()` 之后）挂载：
   ```cpp
   addPass(&UnpackMachineBundlesID);
   addPass(createRISCVVortexVerifySIMTPass());
   ```

配套完整 `lit` 回归模板见 [`examples/l05/select-fp-zicond.ll`](../../examples/l05/select-fp-zicond.ll)，核对浮点 `select` 生成纯无分支 Zicond 序列：

```asm
# select i1 %cmp, float %x, float %y  (开 +xvortex,+zicond)
fmv.x.w   a1, fa0          # bitcast float -> i32
fmv.x.w   a2, fa1
czero.eqz a1, a1, a0       # cmp == 0 时清零 TrueV
czero.nez a2, a2, a0       # cmp != 0 时清零 FalseV
or        a1, a1, a2
fmv.w.x   fa0, a1          # bitcast i32 -> float（零条件分支！）
```

## 四、四条 Pipeline 不变量自检清单

| 不变量 | 测法 |
|---|---|
| 1. `-O0` / `optnone` 不跳过 SIMT 转换 | 对同一 kernel 分别 `-O0` 与 `-O2` 编译，确认均有配对 `vx_split`/`vx_join` |
| 2. 整数与浮点 `select` 均无机器裸分支 | `llc -mcpu=vortex` 检查整数/浮点 `select` 均出 `czero.*`，无 `beq`/`bne` |
| 3. `vx_split` 物理紧邻条件分支 | `RISCVVortexVerifySIMTPass` 全程开启 |
| 4. `vx_split` / `vx_join` 幂等且未被 O2 吃掉 | O0 与 O2 在 N=37 混合 lane 下的输出经 `cmp` 逐字节一致 |

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 测完整数 `select` 就以为 `+zicond` 覆盖了所有 `select` | 浮点 `select` 仍会回退到 `emitSelectPseudo` 生成未保护机器分支 |
| 把 `RISCVVortexVerifySIMTPass` 放进 `#ifndef NDEBUG` | Release 构建失去最后一道编译期护栏 |
| 仅凭 `llc -verify-machineinstrs` 通过就宣称 SIMT 正确 | LLVM 通用机器验证器不懂 Vortex 的 `PC+4` 与掩码语义 |

## 这一节的产出

- `lowerSELECT` 浮点 bitcast+Zicond 方案与 `RISCVVortexVerifySIMTPass.cpp` 终检代码。

下一章 [L06.1 VortexAddrSpaceMap（addrspace(3)）与 RISCVVortexLowerSharedMemPass](../06-memory-and-sync/01-shared-mem-and-addrspace.md)从寄存器与分支走到地址空间与共享内存。

---

[上一节 · L05.2](02-token-ra-and-device-calls.md) · [本章目录](README.md) · [下一节 · L06.1](../06-memory-and-sync/01-shared-mem-and-addrspace.md)
