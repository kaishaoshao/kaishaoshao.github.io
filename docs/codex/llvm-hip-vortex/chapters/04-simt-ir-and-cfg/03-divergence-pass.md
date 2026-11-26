# L04.3 分歧插入 Pass（RISCVVortexDivergencePass）：IPDOM 与共享汇合块逆序

经过 `UnifyFunctionExitNodes` 和 `StructurizeCFG` 规整后，函数里每条 divergent 条件分支都拥有一个唯一的真实 IPDOM 块。现在可以编写核心 IR 转换 Pass——`RISCVVortexDivergencePass`。

这一节重点攻克**两个最容易写挂的工程细节**：
1. **共享 IPDOM 块的 LIFO 逆序插入**：当外层分支 `B_outer` 与内层分支 `B_inner` 共享同一个 IPDOM 块 `M` 时，必须在 `M` 的开头保证 **`vx_join(tok_inner)` 在前、`vx_join(tok_outer)` 在后**；
2. **循环回边（Backedge）分歧与非回边分歧的区别**：普通 `if`/`if-else` 的 IPDOM 是 `PDT.getNode(BB)->getIDom()`；而循环回边 `br i1 %exit_flag, %loop.exit, %loop.header` 需要特殊处理——绝不能在每次迭代里向 IPDOM 栈无限压栈！

## 一、数学证明：如何保证共享 IPDOM 块严格 LIFO 逆序

假设分支块 $B_1$ 支配分支块 $B_2$（即 $B_1$ 是外层分歧，$B_2$ 是内层分歧），且两者的 IPDOM 都是块 $M$：
- 运行时先执行 $B_1$ 的 `vx_split`（压栈深度 0→1，返回 `tok1 = 0`），再执行 $B_2$ 的 `vx_split`（压栈深度 1→2，返回 `tok2 = 1`）；
- 到达块 $M$ 时，硬件 IPDOM 栈顶是 `tok2`，栈底是 `tok1`；
- 因此在 `M` 块首插入 `vx_join` 时，**支配树深度（`DT.getNode(BB)->getLevel()`）更深的块（$B_2$，内层）必须排在深度更浅的块（$B_1$，外层）之前**！

工程实现极其干净：**先按 `DominatorTree` 深度从浅到深排序所有待处理分支，然后依次用 `IRBuilder` 往 `IPDOM->getFirstInsertionPt()` 插入 `vx_join`**——因为后插入的指令会插到先前插入指令的**前面**（或显式按深度从深到浅顺序插入），天然形成严格 LIFO 逆序！

## 二、循环回边（Divergent Loop Exit）如何避免爆栈

看 [L04.2](02-structurize-cfg-walkthrough.md) 中 `%Flow` 的回边分支 `br i1 %exit_flag, label %loop.exit, label %loop.header`：
- 如果把它当普通 `if` 在每轮迭代都做一次 `vx_split`，循环 8 次就会压栈 8 层，直接触发 Vortex SimX 的 `IPDOM stack is full! abort()`！
- 正确做法（也是 Vortex 硬件与 `StructurizeCFG` 配合的标准模式）：
  - **在循环外部（`LoopPreheader`）只压一次栈或保存初始掩码**，进入循环后每轮在 `%Flow` 通过 **`vx_pred_n(%exit_flag, fallback=0)`** 屏蔽掉本轮退出的 lane；
  - 只有当本 warp **所有活跃 lane 都退出**（即 `%exit_flag` 全真，硬件自动用 `vx_join` 或 `vx_tmc` 恢复循环前的 `orig_tmask`）时才跳出到 `%loop.exit`！
  - 初版实现如果暂未编写循环专用 `vx_pred_n` 路径，**必须通过 `LoopInfo` 检测出 divergent loop backedge 并显式报错（或仅支持循环体内分歧、不支持 divergent loop exit）**，绝不能当作普通 `if` 静默插每轮压栈的 `vx_split`！

## 三、`RISCVVortexDivergencePass.cpp` 完整实现（基于 LLVM 23.1.4，拟实现）

新建 `llvm/lib/Target/RISCV/RISCVVortexDivergencePass.cpp`（并加入 `CMakeLists.txt`、`RISCV.h`、`RISCVTargetMachine.cpp`）：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexDivergencePass.cpp
#include "RISCV.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsRISCV.h"
#include "llvm/Pass.h"
#include <algorithm>

using namespace llvm;

namespace {
class RISCVVortexDivergencePass : public FunctionPass {
public:
  static char ID;
  RISCVVortexDivergencePass() : FunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<UniformityInfoWrapperPass>();
    AU.addRequired<DominatorTreeWrapperPass>();
    AU.addRequired<PostDominatorTreeWrapperPass>();
    AU.addRequired<LoopInfoWrapperPass>();
  }

  bool runOnFunction(Function &F) override {
    // 语义转换：严禁被 optnone / -O0 跳过！
    // 注意：此处先演示按 vortex-hip-kernel 门控；在 L05.2 引入非内联 __device__ helper 后，
    // 将统一放宽为“目标 Subtarget 开启 hasVendorXVortex() 的全部非声明设备函数”。
    if (F.isDeclaration() || !F.hasFnAttribute("vortex-hip-kernel"))
      return false;

    const auto &UI  = getAnalysis<UniformityInfoWrapperPass>().getUniformityInfo();
    const auto &DT  = getAnalysis<DominatorTreeWrapperPass>().getDomTree();
    const auto &PDT = getAnalysis<PostDominatorTreeWrapperPass>().getPostDomTree();
    const auto &LI  = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();

    // 幂等性保护：如果该函数已做过分歧插入，不再重复插入
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (auto *II = dyn_cast<IntrinsicInst>(&I))
          if (II->getIntrinsicID() == Intrinsic::riscv_vortex_split)
            return false;

    struct DivSite {
      BranchInst *BI;
      BasicBlock *IPDOM;
      unsigned DomLevel;
    };
    SmallVector<DivSite, 8> Sites;

    for (BasicBlock &BB : F) {
      Instruction *Term = BB.getTerminator();
      if (isa<IndirectBrInst>(Term) || isa<InvokeInst>(Term)) {
        F.getContext().emitError(
            "Vortex SIMT lowering does not support indirectbr/exceptions in " + F.getName());
        return false;
      }
      auto *BI = dyn_cast<BranchInst>(Term);
      if (!BI || !BI->isConditional() || !UI.isDivergent(BI))
        continue;

      // 检测是否为循环回边（latch 跳回 header）
      if (Loop *L = LI.getLoopFor(&BB)) {
        BasicBlock *Header = L->getHeader();
        if (BI->getSuccessor(0) == Header || BI->getSuccessor(1) == Header) {
          // 循环回边不能每轮压 IPDOM 栈！此处需走循环掩码路径（vx_pred_n / preheader split）
          // 在循环掩码路径落地前，显式拒绝而非静默生成会爆栈的机器码：
          F.getContext().emitError(
              "divergent loop backedge requires loop-mask lowering (not yet enabled) in " +
              F.getName());
          return false;
        }
      }

      const DomTreeNode *PNode = PDT.getNode(&BB);
      if (!PNode || !PNode->getIDom() || !PNode->getIDom()->getBlock()) {
        F.getContext().emitError(
            "divergent branch has no valid IPDOM (did StructurizeCFG run?) in " + F.getName());
        return false;
      }
      BasicBlock *IPDOM = PNode->getIDom()->getBlock();
      const DomTreeNode *DNode = DT.getNode(&BB);
      unsigned Level = DNode ? DNode->getLevel() : 0;
      Sites.push_back({BI, IPDOM, Level});
    }

    if (Sites.empty())
      return false;

    // 关键排序：按 DominatorTree 深度从浅到深排；
    // 随后每次把 vx_join 插在 IPDOM->getFirstInsertionPt()（块首最前端），
    // 结果就是深度更深（内层）的 vx_join 自动落在更浅（外层）之前 —— 严格 LIFO！
    llvm::stable_sort(Sites, [](const DivSite &A, const DivSite &B) {
      return A.DomLevel < B.DomLevel;
    });

    Module *M = F.getParent();
    Function *SplitFn = Intrinsic::getOrInsertDeclaration(M, Intrinsic::riscv_vortex_split);
    Function *JoinFn  = Intrinsic::getOrInsertDeclaration(M, Intrinsic::riscv_vortex_join);

    for (const DivSite &S : Sites) {
      IRBuilder<> SplitB(S.BI);
      Value *Cond64 = SplitB.CreateZExt(S.BI->getCondition(), SplitB.getInt64Ty(), "vx.cond");
      Value *Token = SplitB.CreateCall(SplitFn, {Cond64}, "vx.tok");

      // 插在 IPDOM 块首（所有 PHI 之后、第一条非 PHI 指令之前）
      IRBuilder<> JoinB(&*S.IPDOM->getFirstInsertionPt());
      JoinB.CreateCall(JoinFn, {Token});
    }
    return true;
  }
};
} // namespace

char RISCVVortexDivergencePass::ID = 0;
FunctionPass *llvm::createRISCVVortexDivergencePass() {
  return new RISCVVortexDivergencePass();
}
```

### 完整依赖注册与挂载点（避免 `llc` 报分析依赖未初始化）

因为 `RISCVVortexDivergencePass` 依赖了 4 个 LLVM 分析 Pass，**不能**用简写 `INITIALIZE_PASS`，必须使用 `INITIALIZE_PASS_BEGIN` / `INITIALIZE_PASS_DEPENDENCY` / `INITIALIZE_PASS_END` 显式声明依赖，否则执行 `llc -stop-after=riscv-vortex-divergence` 时会直接触发断言崩溃：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexDivergencePass.cpp 末尾
char RISCVVortexDivergencePass::ID = 0;
INITIALIZE_PASS_BEGIN(RISCVVortexDivergencePass, "riscv-vortex-divergence",
                      "RISCV Vortex SIMT Divergence Lowering", false, false)
INITIALIZE_PASS_DEPENDENCY(UniformityInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(DominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(PostDominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_END(RISCVVortexDivergencePass, "riscv-vortex-divergence",
                    "RISCV Vortex SIMT Divergence Lowering", false, false)
```

三处文件注册清单：
1. `llvm/lib/Target/RISCV/CMakeLists.txt`：加入 `RISCVVortexDivergencePass.cpp`；
2. `llvm/lib/Target/RISCV/RISCV.h`：声明 `createRISCVVortexDivergencePass()` 与 `initializeRISCVVortexDivergencePass(PassRegistry &)`；
3. `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`：在 `LLVMInitializeRISCVTarget` 调用 `initializeRISCVVortexDivergencePass(*PR);`，并在 `RISCVPassConfig::addIRPasses()` 按严格顺序挂载：

```cpp
// 放在 if (getOptLevel() != CodeGenOptLevel::None) 之外，确保 -O0 也执行！
addPass(createRISCVVortexKEntryPass());
addPass(createUnifyFunctionExitNodesPass());
addPass(createStructurizeCFGPass(/*SkipUniformRegions=*/true));
addPass(createRISCVVortexDivergencePass());
```

## 四、验证共享 IPDOM 逆序的 `lit` 测试

配套完整可运行 IR 模板见 [`examples/l04/divergence-diamond.ll`](../../examples/l04/divergence-diamond.ll) 与 [`examples/l04/divergence-nested-ipdom.ll`](../../examples/l04/divergence-nested-ipdom.ll)：

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target llc opt FileCheck
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/CodeGen/RISCV/xvortex-nested-shared-ipdom.ll
```

```llvm
; llvm/test/CodeGen/RISCV/xvortex-nested-shared-ipdom.ll
; 验证：外层 entry 与内层 inner 共享同一个 IPDOM (%exit) 时，
; 必须先 vx_join(%tok_inner)，再 vx_join(%tok_outer)！
; CHECK-LABEL: exit:
; CHECK:       call void @llvm.riscv.vortex.join(i64 %vx.tok1)
; CHECK-NEXT:  call void @llvm.riscv.vortex.join(i64 %vx.tok)
; CHECK-NEXT:  ret void
```

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| 按基本块遍历顺序直接插 `vx_join`，不做 `DomLevel` 逆序 | 共享 `%UnifiedReturnBlock` 时外层先 join，直接打爆硬件 IPDOM 栈 |
| 把 divergent 循环回边当普通 `if` 插 `vx_split` | 每迭代一次压栈一层，超过硬件 IPDOM 栈深立刻 `abort()` |
| 忘记给 Pass 加幂等性检查 | Pass 跑两遍生成双套 `vx_split`/`vx_join`，破坏栈配对 |

## 这一节的产出

- 完整 `RISCVVortexDivergencePass.cpp`（含共享 IPDOM LIFO 排序、循环回边保护与幂等检查）。
- 进入下一章的核心悬念：IR 里 `call @llvm.riscv.vortex.split` 和 `br i1 %cmp` 目前还是**两条独立的 IR 指令**——第 5 章解决它们在 SelectionDAG/MIR 中被拆散的致命隐患。

---

[上一节 · L04.2](02-structurize-cfg-walkthrough.md) · [本章目录](README.md) · [下一节 · L05.1](../05-simt-isel-and-mir/01-pseudo-split-branch.md)
