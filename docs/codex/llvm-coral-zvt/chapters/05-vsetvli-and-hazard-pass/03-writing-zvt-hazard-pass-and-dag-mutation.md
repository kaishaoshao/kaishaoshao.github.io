# L05.3 动手实现 `RISCVZvtHazardVerifier` Pass 与 `ScheduleDAGMutation` 屏障

## 1. 现场问题（Symptom）：如何把上一节的架构防线变成真正的 LLVM 后端 C++ 代码？

写一个 LLVM `MachineFunctionPass` 听起来很神秘，其实只要摸清 **5 个固定骨架动作**（头文件声明 → Pass 类实现 → `CMakeLists.txt` 注册 → `RISCVTargetMachine.cpp` 挂入 PassConfig → MIR lit 测试），不到 120 行代码就能落地生产级后端检查与调度约束。

> **状态说明**：本节的 `RISCVZvtHazardVerifier`（含跨基本块工作列表数据流传播，见 `examples/patches/01-coral-zvt-backend-enhancements.patch`）与 `ZvtRegionDAGMutation` 已在 LLVM `24.0.0git` 中实际编译落地，并通过 `llvm/test/CodeGen/RISCV/zvt-hazard-verifier.mir`（覆盖干净区间与跨基本块循环 hazard）及 `examples/mixed_vadd_zvt.ll` 实测拦截验证！

## 2. 动手实现（Implementation）Part 1：`RISCVZvtHazardVerifier` Pass

### 第 1 步：新建 `llvm/lib/Target/RISCV/RISCVZvtHazardVerifier.cpp`

```cpp
//===- RISCVZvtHazardVerifier.cpp - Verify Zvt/VSETVLI region hazards -----===//
#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-zvt-hazard"

static cl::opt<bool> EnableZvtHazardCheck(
    "riscv-verify-zvt-hazards", cl::init(false), cl::Hidden,
    cl::desc("Verify that no non-Zvt vsetvli clobbers an active Zvt region"));

namespace {

class RISCVZvtHazardVerifier : public MachineFunctionPass {
public:
  static char ID;
  RISCVZvtHazardVerifier() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "RISC-V Zvt Active Region Hazard Verifier";
  }

  static bool isZvtEnter(unsigned Opc) {
    return Opc == RISCV::MSETMTYPE || Opc == RISCV::MSETTM ||
           Opc == RISCV::MSETTN || Opc == RISCV::MSETTK;
  }

  static bool isZvtExit(unsigned Opc) {
    return Opc == RISCV::VTDISCARD || Opc == RISCV::PseudoVTDISCARD;
  }

  static bool isZvtComputeOrMem(unsigned Opc) {
    switch (Opc) {
    case RISCV::VTMMS_TVV:
    case RISCV::VTMMU_TVV:
    case RISCV::VTFMM_TVV:
    case RISCV::VTFMM_ALT_TVV:
    case RISCV::PseudoVTMMS_TVV:
    case RISCV::PseudoVTMMU_TVV:
    case RISCV::PseudoVTFMM_F16_TVV:
    case RISCV::PseudoVTFMM_F32_TVV:
    case RISCV::PseudoVTFMM_ALT_TVV:
    case RISCV::VTLE8:
    case RISCV::VTLE16:
    case RISCV::VTLE32:
    case RISCV::VTLE64:
    case RISCV::PseudoVTLE8:
    case RISCV::PseudoVTLE16:
    case RISCV::PseudoVTLE32:
    case RISCV::PseudoVTLE64:
      return true;
    default:
      return false;
    }
  }

  static bool isClobberingVSetVLI(const MachineInstr &MI) {
    unsigned Opc = MI.getOpcode();
    return Opc == RISCV::PseudoVSETVLI || Opc == RISCV::PseudoVSETVLIX0 ||
           Opc == RISCV::PseudoVSETIVLI || Opc == RISCV::VSETVLI ||
           Opc == RISCV::VSETIVLI || Opc == RISCV::VSETVL;
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!EnableZvtHazardCheck)
      return false;

    const auto &STI = MF.getSubtarget<RISCVSubtarget>();
    if (!STI.hasStdExtZvtbase())
      return false;

    for (const MachineBasicBlock &MBB : MF) {
      bool InZvtRegion = false;
      bool SawClobberVSet = false;

      for (const MachineInstr &MI : MBB) {
        unsigned Opc = MI.getOpcode();
        if (isZvtEnter(Opc)) {
          InZvtRegion = true;
          SawClobberVSet = false;
          LLVM_DEBUG(dbgs() << "ZVT-HAZARD: enter region at " << MI);
        } else if (isZvtExit(Opc)) {
          InZvtRegion = false;
          SawClobberVSet = false;
          LLVM_DEBUG(dbgs() << "ZVT-HAZARD: exit region at " << MI);
        } else if (InZvtRegion && isClobberingVSetVLI(MI)) {
          SawClobberVSet = true;
          LLVM_DEBUG(dbgs() << "ZVT-HAZARD: suspicious vsetvli in region: " << MI);
        } else if (InZvtRegion && SawClobberVSet && isZvtComputeOrMem(Opc)) {
          // 在活跃 Zvt 区间内先遭遇了 vsetvli，后续又继续执行 Zvt 矩阵运算 -> 触发诊断！
          MF.getFunction().getContext().diagnose(DiagnosticInfoUnsupported(
              MF.getFunction(),
              "Zvt hazard: vsetvli clobbered active Zvt region before matrix op",
              MI.getDebugLoc()));
          SawClobberVSet = false;
        }
      }
    }
    return false; // 只验证，不修改 MIR
  }
};

} // namespace

char RISCVZvtHazardVerifier::ID = 0;

INITIALIZE_PASS(RISCVZvtHazardVerifier, DEBUG_TYPE,
                "RISC-V Zvt Active Region Hazard Verifier", false, false)

FunctionPass *llvm::createRISCVZvtHazardVerifierPass() {
  return new RISCVZvtHazardVerifier();
}
```

### 第 2 步：在 3 个位置完成注册与挂点

1. **`llvm/lib/Target/RISCV/CMakeLists.txt`**：在 `add_llvm_target(RISCVCodeGen ...)` 源文件列表中加入 `RISCVZvtHazardVerifier.cpp`。
2. **`llvm/lib/Target/RISCV/RISCV.h`**：声明 `FunctionPass *createRISCVZvtHazardVerifierPass();`、`void initializeRISCVZvtHazardVerifierPass(PassRegistry &);`，以及前置声明 `class ScheduleDAGMutation;` 与 `std::unique_ptr<ScheduleDAGMutation> createRISCVZvtRegionDAGMutation();`（注意：`RISCV.h` 会被 `MCTargetDesc` 包含，不能漏掉 `class ScheduleDAGMutation;` 前置声明）。
3. **`llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`**：
   - 在 `LLVMInitializeRISCVTarget` 中调用 `initializeRISCVZvtHazardVerifierPass(*PR);`；
   - 在 `RISCVPassConfig::addRegAssignAndRewriteOptimized()`（第 460 行 `addPass(createRISCVInsertVSETVLIPass());` 紧后方）或 `addPreEmitPass()` 中挂入：
     ```cpp
     addPass(createRISCVZvtHazardVerifierPass());
     ```

**为什么要挂在 `createRISCVInsertVSETVLIPass()` 紧后面？**
因为只有 `InsertVSETVLI` 跑完之后，所有的 `PseudoVSETVLI` 才真正出现在 MIR 里；且此时尚未展开为底层 MC，既能用 `-run-pass=riscv-zvt-hazard` 单独写 MIR lit 单元测试，也能在完整 `llc` 流程里第一时间拦截错误！

## 3. 动手实现（Implementation）Part 2：用 `ScheduleDAGMutation` 防止调度器拆散 Zvt 区间

验证器只能“事后抓贼”；想要**事前防贼**（禁止 `MachineScheduler` 把普通 RVV 指令插进 `msetmtype..vtdiscard` 之间），需要编写一个 `ScheduleDAGMutation` 并挂载到 `RISCVMachineScheduler`：

```cpp
// 在 RISCVMachineScheduler.cpp 中新增 ZvtRegionDAGMutation
class ZvtRegionDAGMutation : public ScheduleDAGMutation {
public:
  void apply(ScheduleDAGInstrs *DAG) override {
    SUnit *RegionEnter = nullptr;
    for (SUnit &SU : DAG->SUnits) {
      const MachineInstr *MI = SU.getInstr();
      if (!MI)
        continue;
      unsigned Opc = MI->getOpcode();
      if (Opc == RISCV::MSETMTYPE) {
        RegionEnter = &SU;
      } else if (Opc == RISCV::PseudoVTDISCARD || Opc == RISCV::VTDISCARD) {
        // 把区间内所有非 Zvt 向量指令挡在 RegionEnter 之前或 RegionExit 之后
        RegionEnter = nullptr;
      } else if (RegionEnter && RISCVII::hasSEWOp(MI->getDesc().TSFlags)) {
        // 普通 RVV 向量指令不得跨越 RegionEnter 被调度进 Zvt 区间：
        // 添加人工顺序边（Artificial），将其固定在 RegionEnter 之前或之后
        SU.addPred(SDep(RegionEnter, SDep::Artificial));
      }
    }
  }
};
```

并在 `RISCVPassConfig::createMachineScheduler()` 中通过 `DAG->addMutation(std::make_unique<ZvtRegionDAGMutation>());` 挂入。

## 4. 可观测验证（Observe）：用 MIR 负例验证 Pass 精准抓虫

接入上述 Pass 后，运行两条测试即可验证正反两面：

```bash
# 1. 干净的 Zvt 序列（examples/zvt-vsetvli.mir）-> 必须零报错通过
llc -mtriple=riscv32 -mcpu=coral-rv32 -riscv-verify-zvt-hazards \
  -run-pass=riscv-zvt-hazard examples/zvt-vsetvli.mir -o /dev/null

# 2. 案发现场（examples/mixed_vadd_zvt.ll）-> 精准报出 Zvt hazard 诊断！
not llc -mtriple=riscv32 -mcpu=coral-rv32 -riscv-verify-zvt-hazards \
  -filetype=asm examples/mixed_vadd_zvt.ll -o /dev/null 2>&1 \
  | grep "Zvt hazard: vsetvli clobbered active Zvt region"
```

## 5. 刻意破坏实验（Break-It Lab）：跨基本块（Loop）里的 `InZvtRegion` 状态怎么办？

仔细看上面 Part 1 的 `for (const MachineBasicBlock &MBB : MF)` 循环：我们在每个基本块入口把 `InZvtRegion` 重置成了 `false`！
- **思考**：如果 `msetmtype` 在 `entry` 块，而 `vtmms.tvv` 和一个意外的 `vsetvli` 在 `loop` 块（就像我们的贯穿微核 `examples/gemm_int8_16x16.ll`！），上面那个基本块内状态机会漏报！
- **挑战作业**：仿照 `RISCVInsertVSETVLI` 的 Phase 1，用 `SmallVector<MachineBasicBlock *>` 工作列表（Worklist）给 `RISCVZvtHazardVerifier` 加上**跨基本块前向数据流传播**，让 `InZvtRegion` 从 `entry` 正确传进 `loop`！

## 6. 进阶思考（Deep Dive）

- `MachineScheduler` 的 `ScheduleDAGMutation` 只能管基本块内的 MIR 调度，但我们在 L05.2 的 Break-It Lab 里提示过：`SelectionDAG` 阶段（MIR 诞生之前）也会做一次调度。如果想在 SelectionDAG 阶段也禁止普通 `vadd.vv` 越过 `msetmtype`，应该用 `ISD::TokenFactor` / Chain，还是给 `msetmtype` 标记 `isSchedulingBoundary`？对比二者的优劣。

第 5 章把正确性与 Pass 开发彻底打通了。下一章，我们进入性能与微架构世界：**LLVM 24 调度模型、`MachineScheduler` 与双缓冲 GEMM 甘特图协同实验** → [第 6 章 调度模型与微架构协同实验](../06-scheduling-and-codesign/README.md)。
