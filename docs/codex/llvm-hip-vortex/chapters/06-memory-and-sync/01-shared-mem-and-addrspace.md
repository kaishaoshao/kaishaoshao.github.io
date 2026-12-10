# L06.1 VortexAddrSpaceMap（addrspace(3)）与 RISCVVortexLowerSharedMemPass

上游 LLVM `RISCV` 后端默认只有单一地址空间 `addrspace(0)`。当 HIP 代码写出：

```cpp
__shared__ float tile_a[16];     // 静态共享内存（64 字节）
extern __shared__ float dyn[];   // 动态共享内存（launch 时指定字节数）
```

Clang 需要把 `__shared__` 标进独立的 LLVM `addrspace(3)`，再由后端 Pass 把它降级成每个 CTA 独享的硬件 LMEM 地址（[L00.2](../00-hardware-and-boot/02-isa-csr-and-ipdom.md) 已查明由 `VX_CSR_CTA_LMEM_ADDR = 0xCDF` 提供），最后转回 `addrspace(0)` 交给标准 RV64 `flw`/`fsw`/`lw`/`sw` 指令选择。

## 一、步骤 1：Clang `VortexAddrSpaceMap`（`clang/lib/Basic/Targets/RISCV.cpp`）

参考 `clang/lib/Basic/Targets/SPIR.h` 的 `adjust()` 写法，在 `RISCVTargetInfo::adjust(...)` 中仅当 `Opts.CUDAIsDevice && hasFeature("xvortex")` 时切入 Vortex 地址空间映射表（拟实现）：

```cpp
// clang/lib/Basic/Targets/RISCV.cpp
// 严格对齐 Clang 23.1.4 clang/include/clang/Basic/AddressSpaces.h（共 27 项 == LangAS::FirstTargetAddressSpace）
static constexpr unsigned VortexAddrSpaceMap[] = {
    0, // Default (generic / flat 64-bit pointer)
    1, // opencl_global
    3, // opencl_local
    4, // opencl_constant
    5, // opencl_private
    0, // opencl_generic
    1, // opencl_global_device
    1, // opencl_global_host
    1, // cuda_device
    4, // cuda_constant
    3, // cuda_shared  <-- HIP __shared__ 落入 LLVM addrspace(3)
    1, // sycl_global
    1, // sycl_global_device
    1, // sycl_global_host
    3, // sycl_local
    5, // sycl_private
    0, // ptr32_sptr
    0, // ptr32_uptr
    0, // ptr64
    3, // hlsl_groupshared
    0, // hlsl_constant
    0, // hlsl_private
    0, // hlsl_device
    0, // hlsl_input
    0, // hlsl_output
    0, // hlsl_push_constant
    0, // wasm_funcref
};
static_assert(std::size(VortexAddrSpaceMap) ==
                  static_cast<unsigned>(LangAS::FirstTargetAddressSpace),
              "VortexAddrSpaceMap must match LangAS::FirstTargetAddressSpace");

// 在 RISCVTargetInfo::adjust(DiagnosticsEngine &Diags, LangOptions &Opts, const TargetInfo *Aux) 中：
if (Opts.CUDAIsDevice && hasFeature("xvortex"))
  AddrSpaceMap = &VortexAddrSpaceMap;
```

同时在 `RISCVTargetTransformInfo.cpp` 中重写 `isValidAddrSpaceCast(unsigned FromAS, unsigned ToAS)` 返回 `true`（Vortex 的 LMEM 与 Global 共享同一 64 位统一编址空间，只是物理基址不同，`addrspacecast ptr addrspace(3) to ptr` 在硬件上是零开销 no-op！）。

## 二、步骤 2：变换前后 IR 逐行解剖

**变换前（Clang 发射）**：

```llvm
@_ZZ5kfuncPfE6tile_a = internal addrspace(3) global [16 x float] undef, align 4
@dyn = external addrspace(3) global [0 x float], align 16

define void @__vx_kentry_kfunc(ptr %arg) "vortex-hip-kernel" {
entry:
  %p0 = getelementptr inbounds [16 x float], ptr addrspace(3) @_ZZ5kfuncPfE6tile_a, i64 0, i64 %t
  store float 1.0, ptr addrspace(3) %p0, align 4
  %p1 = getelementptr inbounds float, ptr addrspace(3) @dyn, i64 %t
  %v  = load float, ptr addrspace(3) %p1, align 4
  ret void
}
```

**变换后（`RISCVVortexLowerSharedMemPass` 输出）**：

```llvm
define void @__vx_kentry_kfunc(ptr %arg) "vortex-hip-kernel" "vortex-static-lmem-bytes"="64" {
entry:
  %lmem.base = call i64 @llvm.riscv.vortex.cta.lmem.addr()    ; -> csrr rd, 0xCDF
  %tile.ptr  = inttoptr i64 %lmem.base to ptr                 ; offset = 0
  %dyn.addr  = add i64 %lmem.base, 64                         ; 静态区后按 16B 对齐 -> offset = 64
  %dyn.ptr   = inttoptr i64 %dyn.addr to ptr

  %p0 = getelementptr inbounds [16 x float], ptr %tile.ptr, i64 0, i64 %t
  store float 1.0, ptr %p0, align 4
  %p1 = getelementptr inbounds float, ptr %dyn.ptr, i64 %t
  %v  = load float, ptr %p1, align 4
  ret void
}
```

**看清架构之美**：静态区 + 动态区全按 `DataLayout` 对齐规则拼在同一块 `0xCDF` 基址上，且所有 `addrspace(3)` 指针在进入 SelectionDAG 前被彻底归零成普通 `ptr (addrspace 0)`——上游 RISC-V 的所有访存指令选择（`lw/sw/flw/fsw`、基址+偏移寻址合并 `RISCVMergeBaseOffsetOptPass`）**一字不改直接复用**！

## 三、步骤 3：`RISCVVortexLowerSharedMemPass.cpp` 完整实现（含 `ConstantExpr` 展开与彻底去 `addrspace(3)`，拟实现）

新建 `llvm/lib/Target/RISCV/RISCVVortexLowerSharedMemPass.cpp`（IR `ModulePass`，**必须挂在 `RISCVVortexKEntryPass` 之前**，让 `KEntryPass` 把本 Pass 写下的 `vortex-static-lmem-bytes` 属性一并序列化进 `.vortex_kargs`）：

```cpp
// llvm/lib/Target/RISCV/RISCVVortexLowerSharedMemPass.cpp
#include "RISCV.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsRISCV.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Pass.h"
#include "llvm/Support/Alignment.h"

using namespace llvm;

namespace {
// 递归把 addrspace(3) 指针使用链（GEP / addrspacecast / load / store / atomic）
// 彻底重建为 flat addrspace(0) 指针，函数内零 addrspace(3) 残留！
static void rewriteAS3ValueToFlat(Value *OldV, Value *NewFlatPtr, Function &F) {
  SmallVector<Use *, 16> Uses;
  for (Use &U : OldV->uses()) {
    if (auto *I = dyn_cast<Instruction>(U.getUser())) {
      if (I->getFunction() == &F)
        Uses.push_back(&U);
    }
  }

  for (Use *U : Uses) {
    Instruction *UserI = cast<Instruction>(U->getUser());
    if (auto *ASC = dyn_cast<AddrSpaceCastInst>(UserI)) {
      if (ASC->getDestAddressSpace() == 0) {
        ASC->replaceAllUsesWith(NewFlatPtr);
        ASC->eraseFromParent();
      } else {
        U->set(NewFlatPtr);
      }
    } else if (auto *GEP = dyn_cast<GetElementPtrInst>(UserI)) {
      // 重建同类型索引、但基址为 flat ptr (addrspace 0) 的新 GEP，再递归替换其所有用户
      IRBuilder<> B(GEP);
      SmallVector<Value *, 4> Idx(GEP->indices());
      Value *NewGEP = GEP->isInBounds()
                          ? B.CreateInBoundsGEP(GEP->getSourceElementType(),
                                                NewFlatPtr, Idx, GEP->getName())
                          : B.CreateGEP(GEP->getSourceElementType(),
                                        NewFlatPtr, Idx, GEP->getName());
      rewriteAS3ValueToFlat(GEP, NewGEP, F);
      if (GEP->use_empty())
        GEP->eraseFromParent();
    } else if (auto *LI = dyn_cast<LoadInst>(UserI)) {
      U->set(NewFlatPtr); // Opaque pointers: load 指针操作数直接切换为 flat ptr
      (void)LI;
    } else if (auto *SI = dyn_cast<StoreInst>(UserI)) {
      if (U->getOperandNo() == StoreInst::getPointerOperandIndex())
        U->set(NewFlatPtr);
      (void)SI;
    } else if (isa<AtomicRMWInst>(UserI) || isa<AtomicCmpXchgInst>(UserI)) {
      U->set(NewFlatPtr);
    } else if (auto *PHI = dyn_cast<PHINode>(UserI)) {
      // 若循环内存在 addrspace(3) PHI，需先将 PHI 类型重建为 flat ptr（此处报错提醒扩展）
      F.getContext().emitError(
          "unsupported addrspace(3) PHI lowering in " + F.getName());
      (void)PHI;
    } else {
      // 其他少见指令（如 memcpy intrinsic 指针参数）直接替换为 flat ptr
      U->set(NewFlatPtr);
    }
  }
}

class RISCVVortexLowerSharedMem : public ModulePass {
public:
  static char ID;
  RISCVVortexLowerSharedMem() : ModulePass(ID) {}

  bool runOnModule(Module &M) override {
    const DataLayout &DL = M.getDataLayout();
    bool Changed = false;
    SmallVector<GlobalVariable *, 8> AS3Globals;
    SmallVector<Constant *, 8> AS3Consts;
    for (GlobalVariable &GV : M.globals()) {
      if (GV.getAddressSpace() == 3) {
        AS3Globals.push_back(&GV);
        AS3Consts.push_back(&GV);
      }
    }
    if (AS3Globals.empty())
      return false;

    // 关键：先用 LLVM 23 内置工具把 -O0 常见的 ConstantExpr GEP/cast 全部展开成普通指令！
    convertUsersOfConstantsToInstructions(AS3Consts);

    Function *LmemFn = Intrinsic::getOrInsertDeclaration(
        &M, Intrinsic::riscv_vortex_cta_lmem_addr);

    for (Function &F : M) {
      if (F.isDeclaration() || !F.hasFnAttribute("vortex-hip-kernel"))
        continue;

      SmallVector<GlobalVariable *, 8> StaticVars;
      SmallVector<GlobalVariable *, 4> DynVars;
      for (GlobalVariable *GV : AS3Globals) {
        bool Used = llvm::any_of(GV->users(), [&](User *U) {
          auto *I = dyn_cast<Instruction>(U);
          return I && I->getFunction() == &F;
        });
        if (!Used)
          continue;
        if (GV->hasExternalLinkage() && !GV->hasInitializer())
          DynVars.push_back(GV);
        else
          StaticVars.push_back(GV);
      }
      if (StaticVars.empty() && DynVars.empty())
        continue;

      IRBuilder<> B(&*F.getEntryBlock().getFirstInsertionPt());
      Value *BaseAddr = B.CreateCall(LmemFn, {}, "lmem.base");
      Type *FlatPtrTy = PointerType::get(M.getContext(), 0);

      uint64_t Offset = 0;
      for (GlobalVariable *GV : StaticVars) {
        uint64_t Align = GV->getAlign().valueOrOne().value();
        Offset = alignTo(Offset, Align);
        Value *Addr = Offset ? B.CreateAdd(BaseAddr, B.getInt64(Offset)) : BaseAddr;
        Value *Ptr = B.CreateIntToPtr(Addr, FlatPtrTy, GV->getName() + ".lmem");
        rewriteAS3ValueToFlat(GV, Ptr, F);
        Offset += DL.getTypeAllocSize(GV->getValueType());
      }

      // 所有 extern __shared__ 别名共享静态区末尾（按 16B 对齐）的同一动态起点
      uint64_t DynOffset = alignTo(Offset, 16);
      if (!DynVars.empty()) {
        Value *DynAddr = DynOffset ? B.CreateAdd(BaseAddr, B.getInt64(DynOffset)) : BaseAddr;
        Value *DynPtr = B.CreateIntToPtr(DynAddr, FlatPtrTy, "dyn.lmem");
        for (GlobalVariable *GV : DynVars)
          rewriteAS3ValueToFlat(GV, DynPtr, F);
      }

      F.addFnAttr("vortex-static-lmem-bytes", std::to_string(DynOffset));
      Changed = true;
    }

    // 清理已无用户的 addrspace(3) 全局声明，避免 ELF 发射器遇到非法地址空间符号报错
    for (GlobalVariable *GV : AS3Globals)
      if (GV->use_empty())
        GV->eraseFromParent();

    return Changed;
  }
};
} // namespace

char RISCVVortexLowerSharedMem::ID = 0;
INITIALIZE_PASS(RISCVVortexLowerSharedMem, "riscv-vortex-lower-shared",
                "RISCV Vortex Lower Shared Memory (addrspace 3 -> LMEM)", false, false)

ModulePass *llvm::createRISCVVortexLowerSharedMemPass() {
  return new RISCVVortexLowerSharedMem();
}
```

### 完整注册清单与 `lit` 单测

1. `llvm/lib/Target/RISCV/CMakeLists.txt`：加入 `RISCVVortexLowerSharedMemPass.cpp`；
2. `llvm/lib/Target/RISCV/RISCV.h`：声明 `ModulePass *createRISCVVortexLowerSharedMemPass();` 与 `void initializeRISCVVortexLowerSharedMemPass(PassRegistry &);`；
3. `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`：在 `LLVMInitializeRISCVTarget` 注册 `initializeRISCVVortexLowerSharedMemPass(*PR);`，并在 `RISCVPassConfig::addIRPasses()` 中排在 `createRISCVVortexKEntryPass()` **之前**（与 [L04.3](../04-simt-ir-and-cfg/03-divergence-pass.md) 完全对齐）。

配套回归模板见 [`examples/l06/shared-lmem.ll`](../../examples/l06/shared-lmem.ll)：
```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target llc FileCheck
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/CodeGen/RISCV/xvortex-shared-lmem.ll
```

**容量越界硬防护与硬件 LMEM 槽位联动**：
1. **Pass 顺序**：在 `RISCVPassConfig::addIRPasses()` 中让 `RISCVVortexLowerSharedMemPass` 跑在 `RISCVVortexKEntryPass` **之前**（或在 `KEntryPass` 之后同步回写），这样 `vortex-static-lmem-bytes` 属性直接被 [L03.2](../03-kernel-abi-and-image/02-kentry-wrapper-and-abi.md) 序列化进 `.vortex_kargs` 的 `VxKArgsKernelHeader::static_lmem_bytes`（共享格式见 [`examples/include/vortex_fatbin_format.h`](../../examples/include/vortex_fatbin_format.h)）；
2. **运行时总容量分配与校验**：第 7 章 `libhipvortex` 在 `hipLaunchKernel(..., sharedMemBytes, ...)` 时读取 `rk.static_lmem_bytes`，计算总需求 `total_lmem = rk.static_lmem_bytes + sharedMemBytes`：
   - 若 `total_lmem > prop.sharedMemPerBlock` 立刻返回 `hipErrorInvalidValue`；
   - 否则把 `total_lmem` 传入 Vortex CTA 派发配置（确保硬件 `CtaDispatcher` 为每个并发 CTA 分配互不重叠的 `total_lmem` 槽位，避免多 CTA 同核并发时动态 `__shared__` 互相踩踏）。

配套 IR 模板 [`examples/l06/shared-lmem.ll`](../../examples/l06/shared-lmem.ll) 的 RUN 行用 `-stop-after=riscv-vortex-lower-shared` 同时检查两件事：出现 `call i64 @llvm.riscv.vortex.cta.lmem.addr()`，且 `CHECK-NOT: addrspace(3)` 成立。

> **判据不是“llc 退出 0”。** 该 Pass 未实现时，`-stop-after=riscv-vortex-lower-shared` 会报 `pass is not registered`；不带该参数时 `llc` 退出 0，但 `addrspace(3)` 仍在输出里 —— 两种情况都不算通过。

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| 忘记删除已替换完的 `addrspace(3)` 全局变量 | ELF `AsmPrinter` 把它们当普通 `.bss` 发射，导致跨 block 共享同一份全局 RAM（完全丧失块间隔离！） |
| 不处理 `ConstantExpr` 形式的 `getelementptr`（常量表达式套壳） | Clang `-O0` 常生成 `store float 1.0, ptr addrspace(3) getelementptr (...)`，若只遍历 `Instruction` 用户会漏替换（Pass 入口应先做 `ConstantExpr` 展开为普通 `Instruction`） |
| 忽略 `extern __shared__` 的 16B 对齐 | 用户声明 `extern __shared__ float4 buf[]` 时产生非对齐访存 |
| `-O0` 下让非内联 `__device__` helper 直接引用文件级静态 `__shared__` 变量 | 按函数独立累加 `Offset` 时，`__global__` 与 helper 可能算出不同偏移；跨函数共享应把 `__shared__` 指针作为普通 flat `ptr` 参数传入 helper（或改按模块/调用图统一分配偏移） |

## 这一节的产出

- `VortexAddrSpaceMap`、`RISCVVortexLowerSharedMemPass.cpp` 与静态/动态 LMEM 偏移布局契约。

---

[上一节 · L05.3](../05-simt-isel-and-mir/03-machine-branch-and-zicond.md) · [本章目录](README.md) · [下一节 · L06.2](02-barrier-and-memory-order.md)
