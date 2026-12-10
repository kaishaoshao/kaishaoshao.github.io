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

## 二、循环回边（Divergent Loop Exit / 提前 `break`）零压栈降级原理

看 [L04.2](02-structurize-cfg-walkthrough.md) 中 `%Flow` 的回边分支 `br i1 %exit_flag, label %loop.exit, label %loop.header`（例如 `while (x > 0) { if (cond(tid)) break; ... }`）：
- 如果把它当普通 `if` 在每轮迭代都做一次 `vx_split`，循环 8 次就会压栈 8 层，直接触发 Vortex SimX 的 `IPDOM stack is full! abort()`！

### 核对硬件真源后的零压栈完美方案（`0xCC4` + `vx_vote_all` + `vx_pred_n` + `vx_tmc`）

核对本机 Vortex SimX 两处关键源码：
1. `sim/simx/wctl_unit.cpp`（第 42～50 行）：`vx_pred_n rs1, rs2` 计算 `pred[t] = tmask[t] && !(rs1[t] & 1)`，若 `pred.any()` 则把 `tmask` 收缩为 `tmask & pred`（关闭本轮退出循环的 lane）；若全假则回落到 `rs2`。
2. **`sim/simx/alu_unit.cpp`（第 387 行，极其隐蔽的硬件陷阱！）**：标准 RISC-V 条件分支 `BrType::BR`（`beq`/`bne`）只读取**当前最高活跃 lane `thread_last`** 的寄存器值！
   - 如果你在分支之前就用 `vx_pred_n` 把 `tmask` 恢复成 `orig_tmask`，那些早在第 1 轮就休眠的高位 lane 寄存器里还残留着旧的 `%all_exit = 0`，`bne` 读到旧 `0` 会导致**无限死循环**！
   - **100% 无竞争的正确顺序**（零 IPDOM 压栈、零旧 lane 污染）：
     1. **`LoopPreheader`**（循环前只执行一次）：`%orig_tmask = csrr(0xCC4)`（保存进入循环时的活跃掩码，支持任意外层分歧嵌套）；
     2. **`LoopLatch`**（每轮末尾，此时活跃的都是本轮仍在循环内的 lane）：
        - 计算 `%all_exit = vx_vote_all(%exit_flag)`（所有当前活跃 lane 同时收到一致的 0 或 1，且 `thread_last` 必在其中！）；
        - **先**做 uniform 分支 `br i1 %all_exit, label %loop.exit.restore, label %loop.continue`（因为 `%all_exit` 对全部活跃 lane 一致，**不需要** `vx_split`！）；
     3. **`%loop.continue`**（说明至少一条 lane 还要继续循环，`pred.any()` 必为真）：执行 `vx_pred_n %exit_flag, %orig_tmask` 关闭本轮退出的 lane，然后无条件跳回 `%loop.header`；
     4. **`%loop.exit.restore`**（所有剩余 lane 都已退出）：执行 `vx_tmc %orig_tmask` 恢复进入循环前的完整活跃掩码，再进入 `%loop.exit`！

所需全部 5 条 SIMT 控制流 Intrinsic 与 SelectionDAG 模式（放入 `IntrinsicsRISCVXVortex.td` 与 `RISCVInstrInfoXVortex.td`；**均带 `IntrConvergent, IntrHasSideEffects`，严禁加 `IntrNoMem`**）：

```tablegen
// llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td
let TargetPrefix = "riscv" in {
  def int_riscv_vortex_split          : Intrinsic<[llvm_i64_ty], [llvm_i64_ty], [IntrConvergent, IntrHasSideEffects]>;
  def int_riscv_vortex_join           : Intrinsic<[], [llvm_i64_ty], [IntrConvergent, IntrHasSideEffects]>;
  def int_riscv_vortex_active_threads : Intrinsic<[llvm_i64_ty], [], [IntrConvergent, IntrHasSideEffects]>;
  def int_riscv_vortex_pred_n         : Intrinsic<[], [llvm_i64_ty, llvm_i64_ty], [IntrConvergent, IntrHasSideEffects]>;
  def int_riscv_vortex_tmc            : Intrinsic<[], [llvm_i64_ty], [IntrConvergent, IntrHasSideEffects]>;
}

// llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_split GPR:$cond)), (VX_SPLIT GPR:$cond)>;
  def : Pat<(int_riscv_vortex_join GPR:$tok),         (VX_JOIN GPR:$tok)>;
  def : Pat<(i64 (int_riscv_vortex_active_threads)),  (CSRRS 0xCC4, (XLenVT X0))>;
  def : Pat<(int_riscv_vortex_pred_n GPR:$cond, GPR:$fallback),
            (VX_PRED_N GPR:$cond, GPR:$fallback)>;
  def : Pat<(int_riscv_vortex_tmc GPR:$mask),         (VX_TMC GPR:$mask)>;
}
```

## 三、`RISCVVortexDivergencePass.cpp` 完整实现（含共享 IPDOM 与循环掩码，拟实现）

新建 `llvm/lib/Target/RISCV/RISCVVortexDivergencePass.cpp`（并加入 `CMakeLists.txt`、`RISCV.h`、`RISCVTargetMachine.cpp`）：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexDivergencePass.cpp
#include "RISCV.h"
#include "RISCVSubtarget.h"
#include "RISCVTargetMachine.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsRISCV.h"
#include "llvm/Pass.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include <algorithm>

using namespace llvm;

namespace {

// 零 IPDOM 压栈的 divergent 循环回边降级（支持任意层嵌套循环与提前 break）
static void lowerDivergentLoopLatch(Loop *L, BranchInst *BI, BasicBlock *Header,
                                    BasicBlock *ExitBB, bool ExitOnTrue,
                                    Module *M) {
  BasicBlock *Preheader = L->getLoopPreheader();
  if (!Preheader) {
    M->getContext().emitError(
        "divergent loop missing dedicated preheader (run LoopSimplify AFTER StructurizeCFG) in " +
        BI->getFunction()->getName());
    return;
  }
  BasicBlock *LatchBB = BI->getParent();
  LLVMContext &Ctx = M->getContext();

  Function *ActiveFn = Intrinsic::getOrInsertDeclaration(M, Intrinsic::riscv_vortex_active_threads);
  Function *VoteAllFn = Intrinsic::getOrInsertDeclaration(M, Intrinsic::riscv_vortex_vote_all,
                                                        {Type::getInt64Ty(Ctx)});
  Function *PredNFn  = Intrinsic::getOrInsertDeclaration(M, Intrinsic::riscv_vortex_pred_n);
  Function *TmcFn    = Intrinsic::getOrInsertDeclaration(M, Intrinsic::riscv_vortex_tmc);

  // 1) 在 LoopPreheader 末尾保存进入循环时的活跃掩码 orig_tmask
  IRBuilder<> PreB(Preheader->getTerminator());
  Value *OrigTmask = PreB.CreateCall(ActiveFn, {}, "vx.loop.tmask");

  // 2) 在 Latch 计算归一化退出标志 exit_cond (1=退出, 0=继续) 与全员退出投票 all_exit
  IRBuilder<> LatchB(BI);
  Value *Cond = BI->getCondition();
  Value *ExitFlag1 = ExitOnTrue ? Cond : LatchB.CreateNot(Cond, "vx.exit.i1");
  Value *ExitFlag64 = LatchB.CreateZExt(ExitFlag1, LatchB.getInt64Ty(), "vx.exit.i64");
  Value *AllExit64 = LatchB.CreateCall(VoteAllFn, {ExitFlag64}, "vx.all.exit");
  Value *AllExit1 = LatchB.CreateICmpNE(AllExit64, LatchB.getInt64(0), "vx.all.exit.i1");

  // 3) 构造 %loop.continue（收缩掩码并回跳 header）与 %loop.exit.restore（恢复掩码并进 exit）
  Function *F = LatchBB->getParent();
  BasicBlock *ContBB = BasicBlock::Create(Ctx, LatchBB->getName() + ".vx.cont", F, Header);
  BasicBlock *RestoreBB = BasicBlock::Create(Ctx, LatchBB->getName() + ".vx.restore", F, ExitBB);

  // 修正 Header 与 ExitBB 中的 PHI 前驱块名
  Header->replacePhiUsesWith(LatchBB, ContBB);
  ExitBB->replacePhiUsesWith(LatchBB, RestoreBB);

  // 替换 Latch 原分歧分支为 uniform 分支（先跳，绝不在分支前恢复掩码！）
  LatchB.CreateCondBr(AllExit1, RestoreBB, ContBB);
  BI->eraseFromParent();

  IRBuilder<> ContB(ContBB);
  ContB.CreateCall(PredNFn, {ExitFlag64, OrigTmask});
  ContB.CreateBr(Header);

  IRBuilder<> RestB(RestoreBB);
  RestB.CreateCall(TmcFn, {OrigTmask});
  RestB.CreateBr(ExitBB);
}

class RISCVVortexDivergencePass : public FunctionPass {
  const RISCVTargetMachine *TM = nullptr;
public:
  static char ID;
  explicit RISCVVortexDivergencePass(const RISCVTargetMachine *TM = nullptr)
      : FunctionPass(ID), TM(TM) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<UniformityInfoWrapperPass>();
    AU.addRequired<DominatorTreeWrapperPass>();
    AU.addRequired<PostDominatorTreeWrapperPass>();
    AU.addRequired<LoopInfoWrapperPass>();
  }

  bool runOnFunction(Function &F) override {
    // 语义转换：严禁被 optnone / -O0 跳过！
    // 统一按 Subtarget::hasVendorXVortex() 门控，同时覆盖 __global__ 核函数与
    // -O0 非内联 __device__ helper（详见 L05.2），不再仅限于 vortex-hip-kernel！
    if (F.isDeclaration())
      return false;
    if (TM && !TM->getSubtarget<RISCVSubtarget>(F).hasVendorXVortex())
      return false;

    const auto &UI  = getAnalysis<UniformityInfoWrapperPass>().getUniformityInfo();
    const auto &DT  = getAnalysis<DominatorTreeWrapperPass>().getDomTree();
    const auto &PDT = getAnalysis<PostDominatorTreeWrapperPass>().getPostDomTree();
    const auto &LI  = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();

    // 幂等性保护：如果该函数已做过分歧插入，不再重复插入
    for (BasicBlock &BB : F)
      for (Instruction &I : BB)
        if (auto *II = dyn_cast<IntrinsicInst>(&I))
          if (II->getIntrinsicID() == Intrinsic::riscv_vortex_split ||
              II->getIntrinsicID() == Intrinsic::riscv_vortex_pred_n)
            return false;

    struct DivSite {
      BranchInst *BI;
      BasicBlock *IPDOM;
      unsigned DomLevel;
    };
    struct DivLoopSite {
      Loop *L;
      BranchInst *BI;
      BasicBlock *Header;
      BasicBlock *ExitBB;
      bool ExitOnTrue;
    };
    SmallVector<DivSite, 8> Sites;
    SmallVector<DivLoopSite, 4> LoopSites;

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

      // 分类 1：循环回边（latch 跳回 header）-> 走零 IPDOM 压栈的循环掩码路径！
      if (Loop *L = LI.getLoopFor(&BB)) {
        BasicBlock *Header = L->getHeader();
        if (BI->getSuccessor(0) == Header || BI->getSuccessor(1) == Header) {
          bool ExitOnTrue = (BI->getSuccessor(1) == Header);
          BasicBlock *ExitBB = ExitOnTrue ? BI->getSuccessor(0) : BI->getSuccessor(1);
          LoopSites.push_back({L, BI, Header, ExitBB, ExitOnTrue});
          continue;
        }
      }

      // 分类 2：普通前向分歧分支 -> 走 IPDOM 栈 vx_split / vx_join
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

    if (Sites.empty() && LoopSites.empty())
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

    // 处理所有 divergent 循环回边（注意：须在 StructurizeCFG + LoopSimplify 之后运行）
    for (const DivLoopSite &LS : LoopSites) {
      lowerDivergentLoopLatch(LS.L, LS.BI, LS.Header, LS.ExitBB, LS.ExitOnTrue, M);
    }
    return true;
  }
};
} // namespace

char RISCVVortexDivergencePass::ID = 0;
FunctionPass *llvm::createRISCVVortexDivergencePass(const RISCVTargetMachine *TM) {
  return new RISCVVortexDivergencePass(TM);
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
2. `llvm/lib/Target/RISCV/RISCV.h`：声明 `createRISCVVortexDivergencePass(const RISCVTargetMachine *TM = nullptr)` 与 `initializeRISCVVortexDivergencePass(PassRegistry &)`；
3. `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`：在 `LLVMInitializeRISCVTarget` 调用 `initializeRISCVVortexDivergencePass(*PR);`，并在 `RISCVPassConfig::addIRPasses()` 按严格顺序挂载：

```cpp
// 放在 if (getOptLevel() != CodeGenOptLevel::None) 之外，确保 -O0 也执行！
// 注意两点 LLVM 23 实测铁律：
// 1) 上游 createUnifyFunctionExitNodesPass() 在 LLVM 23 已移除，改用自写 RISCVVortexUnifyExitNodesPass；
// 2) createLoopSimplifyPass() 必须放在 createStructurizeCFGPass() 之后，修复其新建 %Flow 后的 Preheader！
addPass(createRISCVVortexLowerSharedMemPass()); // 先算 static_lmem_bytes 属性
addPass(createRISCVVortexKEntryPass());         // 打包 __vx_kentry_* 与 .vortex_kargs
addPass(createRISCVVortexUnifyExitNodesPass()); // 合并多出口 ret -> %UnifiedReturnBlock
addPass(createStructurizeCFGPass(/*SkipUniformRegions=*/true));
addPass(createLoopSimplifyPass());              // 放在 StructurizeCFG 之后恢复唯一 LoopPreheader
addPass(createRISCVVortexDivergencePass(&getRISCVTargetMachine()));
```

## 四、验证共享 IPDOM 逆序与循环掩码的 `lit` 测试

配套完整可运行 IR 模板见 [`examples/l04/divergence-diamond.ll`](../../examples/l04/divergence-diamond.ll)、[`examples/l04/divergence-nested-ipdom.ll`](../../examples/l04/divergence-nested-ipdom.ll) 与 [`examples/l04/divergence-loop-break.ll`](../../examples/l04/divergence-loop-break.ll)：

> **先看今天会发生什么（重要）。** 在 `RISCVVortexDivergencePass` 尚未注册时，这套夹具会给出两个假信号：
>
> - 直接跑 `llc -mtriple=riscv64 -mcpu=vortex x.ll -o -`：**退出码 0**，但只会生成对未定义符号的普通 `call llvm.riscv.vortex.cta.tid.x`——没有 `vx_split`/`vx_join`，等于什么都没验证；
> - 跑夹具里的 RUN 行 `-stop-after=riscv-vortex-divergence`：直接报 `LLVM ERROR: "riscv-vortex-divergence" pass is not registered.`
>
> 判据只有一个：**汇编里必须出现 `vx_split` 与 `vx_join`，否则说明你还停在实现之前**，而不是“测试通过”。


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
| 在 `bne %all_exit, x0, %exit` **之前**就用 `vx_pred_n` 恢复 `orig_tmask` | 核对 `alu_unit.cpp:387`：`BrType::BR` 读最高活跃 lane `thread_last`，已休眠 lane 残留旧 `0` 会导致无限死循环 |
| 忘记给 Pass 加幂等性检查 | Pass 跑两遍生成双套 `vx_split`/`vx_join`，破坏栈配对 |

## 这一节的产出

- 完整 `RISCVVortexDivergencePass.cpp`（含共享 IPDOM LIFO 排序、循环回边保护与幂等检查）。
- 进入下一章的核心悬念：IR 里 `call @llvm.riscv.vortex.split` 和 `br i1 %cmp` 目前还是**两条独立的 IR 指令**——第 5 章解决它们在 SelectionDAG/MIR 中被拆散的致命隐患。

---

[上一节 · L04.2](02-structurize-cfg-walkthrough.md) · [本章目录](README.md) · [下一节 · L05.1](../05-simt-isel-and-mir/01-pseudo-split-branch.md)
