# L05.2 token 寄存器活跃期、Post-RA 捆绑、非内联 __device__ 调用与每线程栈帧

把 `vx_split` 与分支绑牢之后，紧接着要直面两个 GPU 后端深水区问题：
1. **寄存器分配（RA）时，`token` 寄存器在分支内被溢出（spill）到栈上安不安全？`Terminator` 输出虚拟寄存器会触发什么 `MachineVerifier` 约束？**
2. **当 `__device__` 辅助函数因为体积太大、加了 `noinline` 或 `-O0` 没有被内联时，在分歧分支内部发生 `call`（`jal`/`jalr`）会发生什么？**

## 一、`token` 虚拟寄存器的活跃期与安全溢出原理

看一段两层嵌套分歧：

```text
%tok1 = VX_SPLIT %c1              # %tok1 定义点（外层，栈深 0 -> 1）
beq     %c1, x0, %exit
  ...（中间有大量浮点计算或函数调用，寄存器不够用，RA 决定把 %tok1 spill 到栈！）
  %tok2 = VX_SPLIT %c2            # %tok2 定义点（内层，栈深 1 -> 2）
  beq     %c2, x0, %exit
  ...
exit:
  VX_JOIN %tok2                   # %tok2 消费点（栈深 2 -> 1）
  VX_JOIN %tok1                   # %tok1 消费点（栈深 1 -> 0）
```

### 为什么在 Vortex 上 RA 把 `%tok1` spill 到栈上是安全的？

核对 [L00.3](../00-hardware-and-boot/03-boot-chain-and-vxbin.md) 的 `vx_start.S` 与 `wctl_unit.cpp`：
- **每线程独立私有栈**：每个硬件 lane（`MHARTID`）启动时都有互不重叠的私有栈指针 `sp = VX_MEM_STACK_BASE_ADDR - (MHARTID << VX_MEM_STACK_LOG2_SIZE)`；
- **全 lane 一致值写入**：`wctl_unit.cpp` 把同一个 `stack_size`（`token`）广播写入了该 warp **所有活跃 lane** 的 `rd`；
- 因此，如果 `%tok1` 在分歧发生后（或在分歧块前）被写入当前 lane 的私有栈槽 `sd a3, 24(sp)`，在汇合点 `%exit` 处活跃 lane 从各自栈槽 `ld a3, 24(sp)` 读回的值都是同一个 `stack_size`，不存在多线程踩踏或读到不一致值的问题！

### 但是：`Terminator` 输出虚拟寄存器与 `RegAllocGreedy` 的真实冲突

在 [L05.1](01-pseudo-split-branch.md) 中，我们把 `PseudoVXSplitBeq` 标成了 `isTerminator = 1` 且 `(outs GPR:$tok)`。但只要你真把它送进开启了 `-verify-machineinstrs` 的 `RegAllocGreedy` / `RegAllocFast`，一旦发生 `%tok` 溢出，会立刻撞上 LLVM 的一条经典硬约束：

> **`MachineVerifier` 约束**：基本块中 `isTerminator = 1` 的指令之后不能再插入普通非 Terminator 指令（如 `sd` spill 指令）！如果寄存器分配器决定把 `PseudoVXSplitBeq` 定义的 `%tok` 立刻 spill 到栈上，它找不到“定义点之后、Terminator 之前”的合法插槽，就会直接触发 `Instruction after terminator` 断言或分配失败！

### 两种工业级工程解法对比

| 维度 | 解法 A（推荐生产路线）：非 Terminator `VX_SPLIT` + Post-RA 捆绑/防插队 | 解法 B（简化原型路线）：`PseudoVXSplitBeq` + 禁止 spill（分配到预留 callee-saved 槽） |
|---|---|---|
| RA 阶段形态 | `VX_SPLIT` 是普通非 Terminator 指令，紧接 `BEQ $cond, x0, MBB` | 单条 `PseudoVXSplitBeq`（`isTerminator = 1`） |
| `%tok` 溢出能力 | **完全支持自由 spill/reload**，兼容任意深层嵌套与 `-O0` `RegAllocFast` | 需把 spill 放到后继块首（复杂）或预留寄存器（浪费寄存器） |
| 如何防 `PC+4` 被插队 | ① `RISCVVortexSIMTBundlePass` 在 Post-RA（`addPreSched2()` 之前）把 `VX_SPLIT` + `BEQ` 钉紧并清理中间 spill；② `finalizeBundle` 锁定防止 `PostRAScheduler` 插队；③ 发射前拆包 + `VerifySIMTPass` 强校验 | 伪指令在 `RISCVExpandPseudo` 展开前天然不可拆 |
| 关键细节 | 必须把 `VX_SPLIT` 后的 `%tok` spill 挪到后继块首，**或**保证 `$cond` 在 `VX_SPLIT` 后仍存活且两者之间零真实指令 | 必须处理 `MachineVerifier` 对 Terminator Def 的 spill 报错 |

下面给出 **解法 A 的核心 Post-RA 捆绑 Pass**（`llvm/lib/Target/RISCV/RISCVVortexSIMTBundlePass.cpp`，拟实现）：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexSIMTBundlePass.cpp
#include "RISCV.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBundle.h"

using namespace llvm;

namespace {
class RISCVVortexSIMTBundle : public MachineFunctionPass {
public:
  static char ID;
  RISCVVortexSIMTBundle() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto &ST = MF.getSubtarget<RISCVSubtarget>();
    if (!ST.hasVendorXVortex())
      return false;

    bool Changed = false;
    for (MachineBasicBlock &MBB : MF) {
      for (auto I = MBB.begin(), E = MBB.end(); I != E;) {
        MachineInstr &MI = *I++;
        if (MI.getOpcode() != RISCV::VX_SPLIT &&
            MI.getOpcode() != RISCV::VX_SPLIT_N)
          continue;

        // 找到块内紧随其后的第一条条件分支（BEQ / BNE）
        auto BrIt = I;
        SmallVector<MachineInstr *, 4> Intervening;
        while (BrIt != E && !BrIt->isConditionalBranch()) {
          if (!BrIt->isDebugInstr() && !BrIt->isMetaInstruction())
            Intervening.push_back(&*BrIt);
          ++BrIt;
        }
        if (BrIt == E)
          continue;

        // 1) 若 RA 在 VX_SPLIT 与 BEQ 之间插了无关指令或 tok 的 spill：
        //    - 不依赖 tok 的指令上移到 VX_SPLIT 之前；
        //    - 消费 tok 的 spill（如 sd tok, off(sp)）下沉到每个单前驱后继块首（安全防关键边污染！）
        Register TokReg = MI.getOperand(0).getReg();
        for (MachineInstr *Mid : Intervening) {
          if (!Mid->readsRegister(TokReg, /*TRI=*/nullptr)) {
            MBB.splice(MI.getIterator(), &MBB, Mid->getIterator());
            Changed = true;
          } else {
            for (MachineBasicBlock *Succ : MBB.successors()) {
              if (Succ->pred_size() != 1) {
                // 关键边保护：若后继块另有其他前驱，严禁直接插 spill 污染无关路径
                MF.getFunction().getContext().emitError(
                    "Vortex SIMT bundle cannot sink token spill across critical edge in " +
                    MF.getName());
                return Changed;
              }
              if (!Succ->isLiveIn(TokReg))
                Succ->addLiveIn(TokReg);
              MachineInstr *Cloned = MF.CloneMachineInstr(Mid);
              Succ->insert(Succ->begin(), Cloned);
            }
            Mid->eraseFromParent();
            Changed = true;
          }
        }

        // 2) 使用 finalizeBundle 将 [VX_SPLIT, BEQ] 捆绑为原子束，
        //    彻底禁止 Post-RA MachineScheduler 往两者之间塞任何指令！
        finalizeBundle(MBB, MI.getIterator(), std::next(BrIt));
        I = std::next(BrIt);
        Changed = true;
      }
    }
    return Changed;
  }
};
} // namespace

char RISCVVortexSIMTBundle::ID = 0;
INITIALIZE_PASS(RISCVVortexSIMTBundle, "riscv-vortex-simt-bundle",
                "RISCV Vortex SIMT Split-Branch Bundling", false, false)

FunctionPass *llvm::createRISCVVortexSIMTBundlePass() {
  return new RISCVVortexSIMTBundle();
}
```

### 完整注册与 LLVM 23 拆包衔接（`RISCVTargetMachine.cpp`）

1. `llvm/lib/Target/RISCV/CMakeLists.txt`：加入 `RISCVVortexSIMTBundlePass.cpp`；
2. `llvm/lib/Target/RISCV/RISCV.h`：声明 `FunctionPass *createRISCVVortexSIMTBundlePass();` 与 `void initializeRISCVVortexSIMTBundlePass(PassRegistry &);`；
3. `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`（核对 LLVM 23 `llvm/include/llvm/CodeGen/Passes.h:464` 的 `UnpackMachineBundlesID`）：
```cpp
// LLVMInitializeRISCVTarget:
initializeRISCVVortexSIMTBundlePass(*PR);

// RISCVPassConfig::addPreSched2()（Post-RA 调度之前锁死 [VX_SPLIT, BEQ]）:
addPass(createRISCVVortexSIMTBundlePass());

// RISCVPassConfig::addPreEmitPass2()（发射前拆包 -> 终检 PC+4 与 rd!=rs1）:
addPass(&UnpackMachineBundlesID);
addPass(createRISCVVortexVerifySIMTPass());
```

### Spill 场景 MIR / 汇编对照（直观验证安全性）

当外层 `%tok1`（分配到 `a3`）因寄存器压力溢出到栈槽 `24(sp)` 时，经上述 Pass 挪动并拆包后的合法汇编为：

```asm
.Louter:
  slt      a2, a0, a1
  vx_split a3, a2          # PC     (4B) —— 所有活跃 lane 的 a3 = 0
  beq      a2, zero, .Lexit # PC + 4 (4B) —— 零插队！
.Lthen_outer:
  sd       a3, 24(sp)      # 落入后继块首：仅活跃 lane 写入各自私有栈槽 24(sp)
  ...                      # a3 被复用去做浮点/地址计算
  slt      a4, a5, a6
  vx_split a3, a4          # 内层分歧：a3 = 1
  beq      a4, zero, .Lexit
  ...
.Lexit:
  vx_join  a3              # 弹出内层（栈深 2 -> 1）
  ld       a3, 24(sp)      # 从各自私有栈读回 tok1 = 0
  vx_join  a3              # 弹出外层（栈深 1 -> 0，所有 lane 重新汇合！）
```

## 二、非内联 `__device__` 函数调用：栈帧、寄存器与分歧继承

在 `-O0` 或递归/大型 helper 下，`__device__` 函数不会被内联，调用方会直接发出 `call _Z14branchy_helperi`：

```cpp
__device__ __attribute__((noinline)) int branchy_helper(int x) {
  if (x > 3) return x * 2;
  return x + 1;
}

__global__ void caller(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {                  // 外层分歧：IPDOM 栈深 0 -> 1
    out[i] = branchy_helper(i); // 在缩小后的 tmask 下进入 helper！
  }
}
```

### 逐指令跟踪硬件现场（`n = 5`，4 lane warp，lane 0..3 中 `i = 3, 4, 5, 6`）

```asm
# 1) caller 外层分歧：lane 0,1 满足 i<5 (tmask=0b0011)，lane 2,3 被压栈待回放
caller:
  vx_split s0, a2          # IPDOM 栈深 0 -> 1, s0 = 0
  beq      a2, zero, .Lcaller_join
  call     branchy_helper  # 带着 tmask=0b0011 跳入！ra/s0 压在 lane 0,1 的私有栈上

# 2) branchy_helper 内部再次分歧：lane 0 (x=3) 走 else，lane 1 (x=4) 走 then
branchy_helper:
  addi     sp, sp, -32     # 仅 lane 0,1 移动各自私有 sp，绝不碰 lane 2,3 的栈！
  sd       ra, 24(sp)
  vx_split t0, a1          # IPDOM 栈深 1 -> 2, t0 = 1（叠加在 caller 的栈顶之上！）
  beq      a1, zero, .Lhelper_else
  ...
.Lhelper_join:
  vx_join  t0              # IPDOM 栈深 2 -> 1，恢复 tmask=0b0011（lane 0,1 汇合）
  ld       ra, 24(sp)
  addi     sp, sp, 32
  ret                      # 返回 caller，tmask 保持 0b0011

# 3) 回到 caller 写内存并弹出外层分歧
  sw       a0, 0(s1)
.Lcaller_join:
  vx_join  s0              # IPDOM 栈深 1 -> 0，恢复 tmask=0b1111！
```

### 关键收口修正：放宽 `RISCVVortexDivergencePass` 的门控范围

从上面的跟踪能一眼看出致命陷阱：如果 [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) 只对带 `vortex-hip-kernel` 的函数运行 SIMT Pass 而漏掉了普通 `__device__` 函数，那么 `-O2` 内联时一切碰巧正常，一开 `-O0` 或加 `noinline`，`branchy_helper` 里的 `if` 就会完全缺失 `vx_split`/`vx_join`，整个分歧语义彻底崩塌！

因此最终正确门控必须区分两类 Pass：
- **`RISCVVortexKEntryPass`**：**仅**针对带 `vortex-hip-kernel` 的函数生成 `__vx_kentry_*` 外部入口；
- **`UnifyFunctionExitNodes` + `StructurizeCFG` + `RISCVVortexDivergencePass`**：针对**所有开启 `ST.hasVendorXVortex()` 且非声明的设备函数**（同时覆盖 `__global__` 与所有非内联 `__device__` helper）！

配套回归模板见 [`examples/l05/noinline-device-call.ll`](../../examples/l05/noinline-device-call.ll)：
```bash
llc -mtriple=riscv64 -mcpu=vortex -O0 -verify-machineinstrs \
  examples/l05/noinline-device-call.ll -o - | rg 'vx_split|vx_join|call'
```
预期同时在 `branchy_helper` 和 `caller` 两个函数体内都看到配对的 `vx_split` 与 `vx_join`。

## 三、硬件栈深与函数调用风险边界

| 风险点 | 根因 | 工程对策 |
|---|---|---|
| 深层递归 + 分歧 | 硬件 IPDOM 栈深度有限，溢出直接 `abort()` | 明确把设备侧递归划入不支持/受限范围，并在支持矩阵声明 |
| 漏对 `__device__` helper 跑 SIMT Pass | `-O2` 内联时碰巧全对，`-O0` 不内联立刻错 | SIMT Pass 覆盖所有 `+xvortex` 设备函数，不仅限 `vortex-hip-kernel` |
| 大型局部数组 `int tmp[4096]` 放私有栈 | 超出 `2^VX_MEM_STACK_LOG2_SIZE` 踩坏相邻 hart 的栈 | 用 `llvm-objdump` 检查每个函数 `addi sp, sp, -N` 的栈帧大小，大缓冲改放 shared/global |

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 让 `isTerminator = 1` 的伪指令输出跨块虚拟寄存器并送进 `RegAllocGreedy` 而不处理 spill | 触发 `MachineVerifier: Instruction after terminator` 报错 |
| `RISCVVortexDivergencePass` 只检查 `hasFnAttribute("vortex-hip-kernel")` | `-O0` 下非内联 `__device__` helper 的 `if` 全漏 `vx_split`/`vx_join` |
| 只在 `-O2` 测试带 `__device__` helper 的 kernel | helper 被内联掩盖了跨函数 SIMT bug |

## 这一节的产出

- 理解 `RegAllocGreedy` 与 Terminator 输出寄存器的真实冲突，掌握 `RISCVVortexSIMTBundlePass`（`finalizeBundle` + spill 挪动）的完整实现。
- 修正 SIMT Pass 作用范围覆盖所有 `+xvortex` 设备函数，并用 `-O0` 非内联 helper 用例验证 IPDOM 跨函数栈深。

---

[上一节 · L05.1](01-pseudo-split-branch.md) · [本章目录](README.md) · [下一节 · L05.3](03-machine-branch-and-zicond.md)
