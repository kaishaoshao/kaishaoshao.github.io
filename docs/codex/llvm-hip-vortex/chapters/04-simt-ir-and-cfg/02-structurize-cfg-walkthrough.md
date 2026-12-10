# L04.2 多出口合并、StructurizeCFG 与变换前后 IR 逐行解剖

拿到 `UniformityInfo` 之后，**绝不能直接去给原始 CFG 里的每个 divergent `br` 插 `vx_split`/`vx_join`**！因为原始 C++ 控制流里充满了**多 `return` 早退**、**带 `break`/`continue` 的多出口循环**、甚至**无唯一汇合点的交叉跳转**——在这些非结构化 CFG 上，根本不存在合法的 IPDOM 块或会让部分 lane 永远绕过 `vx_join`。

LLVM 上游（最初为 AMDGPU 打造）提供了现成的工业级武器：**`UnifyFunctionExitNodes` + `StructurizeCFG`**。这一节不讲空话，直接拿两个真实 kernel 逐行解剖变换前后的 IR。

## 一、两步规整做了什么（含 LLVM 23.1.4 真实 API 避坑）

> **LLVM 23.1.4 实测踩坑提醒**：本机 LLVM 23.1.4 源码中，旧 Legacy PM 工厂 `createUnifyFunctionExitNodesPass()` **已被上游移除**（仅 New PM 保留 `UnifyFunctionExitNodesPass`，AMDGPU 也是用自己的 `AMDGPUUnifyDivergentExitNodes`）。因此在 `RISCVPassConfig::addIRPasses()`（Legacy PM）中，绝不能调用已不存在的 `createUnifyFunctionExitNodesPass()`，而是自己写一个 **35 行零依赖的 `RISCVVortexUnifyExitNodesPass`** 挂在 `createStructurizeCFGPass` 之前！

```text
原始 Clang IR
   │
   ▼ 1. RISCVVortexUnifyExitNodesPass（自写 35 行 Legacy FunctionPass）
   │    把所有早退 ret 收口成唯一的 %UnifiedReturnBlock（非 void 函数插入 PHI），
   │    确保函数只有 1 个物理出口，所有早退分支都存在 PostDominatorTree 里的合法 IPDOM！
   ▼ 2. StructurizeCFG（createStructurizeCFGPass(/*SkipUniformRegions=*/true)）
        对每个含 divergent 分支的区域做结构化改写：
        - 消除交叉边与多出口循环；
        - 引入中继块 %Flow，把 if/else 与循环退出规整为严格的“单入口、单出口、嵌套树状”区域；
        - 跳过全 uniform 区域，避免给标量循环制造多余基本块开销。
   ▼ 3. LoopSimplify（createLoopSimplifyPass() —— 必须放在 StructurizeCFG 之后！）
        修复 StructurizeCFG 新建 %Flow 后可能破坏的 LoopPreheader，
        确保下游 L04.3 的循环掩码降级拿到唯一的前置块！
```

### 完整 `RISCVVortexUnifyExitNodesPass` 封装与注册（零上游版本依赖）

```cpp
// 可直接放在 llvm/lib/Target/RISCV/RISCVVortexDivergencePass.cpp 中，并在 RISCV.h 声明：
//   FunctionPass *createRISCVVortexUnifyExitNodesPass();
//   void initializeRISCVVortexUnifyExitNodesPass(PassRegistry &);
namespace {
class RISCVVortexUnifyExitNodes : public FunctionPass {
public:
  static char ID;
  RISCVVortexUnifyExitNodes() : FunctionPass(ID) {}

  bool runOnFunction(Function &F) override {
    if (F.isDeclaration())
      return false;
    SmallVector<ReturnInst *, 4> Rets;
    for (BasicBlock &BB : F)
      if (auto *RI = dyn_cast<ReturnInst>(BB.getTerminator()))
        Rets.push_back(RI);
    if (Rets.size() <= 1)
      return false;

    LLVMContext &Ctx = F.getContext();
    BasicBlock *Unified = BasicBlock::Create(Ctx, "UnifiedReturnBlock", &F);
    PHINode *RetPHI = nullptr;
    if (!F.getReturnType()->isVoidTy())
      RetPHI = PHINode::Create(F.getReturnType(), Rets.size(), "UnifiedRetVal", Unified);
    ReturnInst::Create(Ctx, RetPHI, Unified);

    for (ReturnInst *RI : Rets) {
      BasicBlock *BB = RI->getParent();
      if (RetPHI)
        RetPHI->addIncoming(RI->getReturnValue(), BB);
      BranchInst::Create(Unified, RI->getIterator());
      RI->eraseFromParent();
    }
    return true;
  }
};
} // namespace

char RISCVVortexUnifyExitNodes::ID = 0;
INITIALIZE_PASS(RISCVVortexUnifyExitNodes, "riscv-vortex-unify-exits",
                "RISCV Vortex Unify Function Exit Nodes", false, false)

FunctionPass *llvm::createRISCVVortexUnifyExitNodesPass() {
  return new RISCVVortexUnifyExitNodes();
}
```

## 二、真实 IR 变换解剖 1：带早退的 `guard` kernel

原始 HIP 源码：

```cpp
__global__ void guard(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;     // 早退出口 1
  if (i == 0) return;     // 早退出口 2
  out[i] = i;
}
```

### 变换前 IR（存在 3 个 `ret void`，`PostDominatorTree` 中 `%entry` 的 IPDOM 是虚拟根节点而非真实基本块！）

```llvm
entry:
  %c1 = icmp sge i64 %i, %n
  br i1 %c1, label %ret1, label %chk2
ret1:
  ret void                 ; <-- 出口 1
chk2:
  %c2 = icmp eq i64 %i, 0
  br i1 %c2, label %ret2, label %work
ret2:
  ret void                 ; <-- 出口 2
work:
  store i32 %i32, ptr %p
  ret void                 ; <-- 出口 3
```

### 经 `UnifyFunctionExitNodes` 合并后（所有出口统一跳向 `%UnifiedReturnBlock`）

```llvm
entry:
  %c1 = icmp sge i64 %i, %n
  br i1 %c1, label %UnifiedReturnBlock, label %chk2
chk2:
  %c2 = icmp eq i64 %i, 0
  br i1 %c2, label %UnifiedReturnBlock, label %work
work:
  store i32 %i32, ptr %p
  br label %UnifiedReturnBlock
UnifiedReturnBlock:
  ret void                 ; <-- 唯一出口！注意：entry 和 chk2 的 IPDOM 都是 UnifiedReturnBlock！
```

**看清这个极易踩坑的结构**：合并后，`entry`（外层分歧）和 `chk2`（内层分歧）的 **IPDOM 竟然是同一个基本块 `%UnifiedReturnBlock`**！下一节 [L04.3](03-divergence-pass.md) 必须保证在 `%UnifiedReturnBlock` 块首：**先插 `vx_join(%tok_chk2)`，再插 `vx_join(%tok_entry)`**，次序反了硬件栈立刻崩溃！

## 三、真实 IR 变换解剖 2：带 `if/else` 与 divergent `break` 的循环

原始 HIP 源码：

```cpp
__global__ void div_loop(int* out, int n) {
  int i = threadIdx.x;
  int acc = 0;
  for (int r = 0; r < 8; ++r) {
    if (r >= i) break;      // divergent break：lane 0 第 0 轮退、lane 1 第 1 轮退...
    acc += r;
  }
  out[i] = acc;
}
```

### 变换前（循环体有两个后继跳出循环：条件自然结束 + `break`，直接插 `vx_split` 会导致每轮回边不断压栈直到 IPDOM 栈溢出！）

### 经 `StructurizeCFG` 变换后（核心特征：引入布尔退出标志 `%Flow` 与统一出口块 `%loop.exit`）

```llvm
loop.header:
  %r   = phi i32 [ 0, %entry ], [ %r.next, %Flow ]
  %acc = phi i32 [ 0, %entry ], [ %acc.flow, %Flow ]
  %early_break = icmp sge i32 %r, %i
  br i1 %early_break, label %Flow, label %loop.body   ; <-- divergent 分支 1（决定本轮是否干活）

loop.body:
  %acc.new = add i32 %acc, %r
  %r.inc   = add i32 %r, 1
  %done    = icmp sge i32 %r.inc, 8
  br label %Flow

Flow:
  ; %Flow 既是 loop.header 分支的 IPDOM，也是唯一的循环回边决策点！
  %acc.flow  = phi i32 [ %acc.new, %loop.body ], [ %acc, %loop.header ]
  %r.next    = phi i32 [ %r.inc,   %loop.body ], [ %r,   %loop.header ]
  %exit_flag = phi i1  [ %done,    %loop.body ], [ true, %loop.header ]
  ; 只要还有任意 lane 的 %exit_flag 为 false，就会走回边继续迭代；已退出的 lane 被 mask 屏蔽！
  br i1 %exit_flag, label %loop.exit, label %loop.header  ; <-- 循环回边分支

loop.exit:
  ; 在此处放循环整体的 vx_join，所有 lane 重新汇合并写出各自的 %acc.flow！
  store i32 %acc.flow, ptr %out_p
  ret void
```

**读懂这段变换就真正入门 GPU 编译器了**：
1. `StructurizeCFG` 把循环内的 `break` 变成了 `%exit_flag = true` 的数据流，把“多出口循环”改成了**单回边、单出口循环**；
2. 你可以直接用本机 `opt` 亲手观察它的输出：

```bash
/home/kaikai/vortex-word/build/llvm/bin/opt -mtriple=riscv64 -mcpu=vortex \
  -passes='mergereturn,structurizecfg,print<uniformity>' -S test.ll -o structurized.ll
```

## 四、深入陷阱：`StructurizeCFG` 与 `vortex-hip-kernel` 的作用域

- **不能对普通宿主或非 Vortex RV64 函数跑 `StructurizeCFG`**，否则会给普通标量循环强行塞入多余 `%Flow` 块拖慢标量代码。在 `RISCVTargetMachine.cpp` 中，应仅在 `Subtarget->hasVendorXVortex()` 开启（或包装一层检查 `F.hasFnAttribute("vortex-hip-kernel")`）时触发；
- **必须拒绝 `indirectbr`（计算 goto）**：`StructurizeCFG` 无法处理不可规约的间接跳转，后端必须在进入分歧插入前直接报错。

## 常见反例

| 反例 | 现象 | 为什么危险 |
|---|---|---|
| 不跑 `UnifyFunctionExitNodes` 直接查 `PostDominatorTree` | `PDT.getNode(BB)->getIDom()` 指向空块（虚拟退出根） | Pass 崩溃或漏插 `vx_join`，早退后 mask 永远不恢复 |
| `StructurizeCFG` 设为 `SkipUniformRegions = false` | 所有标量循环都被强塞 `%Flow` 块 | 代码膨胀且破坏后续标量循环优化 |
| 以为跑了 `StructurizeCFG` 就不会有共享 IPDOM 块 | 连续早退仍会汇聚到 `%UnifiedReturnBlock` | 不按支配深度逆序插 `vx_join` 会直接炸硬件栈 |

## 这一节的产出

- 用 `opt -passes='mergereturn,structurizecfg'` 跑出早退与 divergent 循环两份真实前后 IR 对照，确认每个 divergent 分支在 `PostDominatorTree` 中都有唯一真实基本块作为 IPDOM。

---

[上一节 · L04.1](01-cta-and-uniformity.md) · [本章目录](README.md) · [下一节 · L04.3](03-divergence-pass.md)
