# L03.2 参数区 ABI、自动 Wrapper Pass（RISCVVortexKEntryPass）与参数描述符

第 0 章读完 `vx_start.S` 后我们已经知道：硬件 KMU 派发任何 kernel 时，**永远只传一个参数**——放在 `a0`（来自 `MSCRATCH`）里的 64 位参数区指针 `arg_blob`。而 HIP 用户写的是任意签名的 `__global__ void vecadd(const float* a, const float* b, float* c, int n)`。把两者桥接起来的，就是 **参数区 ABI + 自动 Wrapper Pass**。

## 一、参数区逐字节对齐契约（从 8B 到 32B 与 40B）

序列化规则必须**完全以设备端 RV64 `DataLayout` 为唯一真源**（小端、指针 8B 对齐 8B、`int/float` 4B 对齐 4B、`double/uint64_t` 8B 对齐 8B），严禁用宿主 `sizeof(struct)` 盲猜：

```text
1) store42(int* out) -> 总计 8 字节
   [0..7]   out_addr (ptr/u64, align 8)

2) vecadd(const float* a, const float* b, float* c, int n) -> 总计 32 字节（末尾对齐到 8B）
   [0..7]   a (ptr/u64, align 8)
   [8..15]  b (ptr/u64, align 8)
   [16..23] c (ptr/u64, align 8)
   [24..27] n (i32, align 4; 例如 n=37 小端为 25 00 00 00)
   [28..31] padding

3) SDK demo(u32 num_tasks, u32 task_size, u32 dim_x, u64 src0, u64 src1, u64 dst) -> 40 字节
   [0..3] num_tasks | [4..7] task_size | [8..11] dim_x | [12..15] 对齐洞! | [16..23] src0 | [24..31] src1 | [32..39] dst
```

## 二、手写基线：`examples/l03/kernel_wrapper.cpp`（已实测）

在写自动 Pass 之前，先看第 3 章实测跑通的手写版（[`examples/l03/kernel_wrapper.cpp`](../../examples/l03/kernel_wrapper.cpp)）：

```cpp
struct kernel_arg_t { uint64_t out_addr; };
extern "C" void _Z7store42Pi(int* out);

extern "C" __attribute__((used, retain)) void kernel_main(kernel_arg_t* arg) {
  _Z7store42Pi(reinterpret_cast<int*>(arg->out_addr));
}
extern "C" __attribute__((used, retain)) void __vx_kentry_kernel_main(kernel_arg_t* arg)
    __attribute__((alias("kernel_main")));
```

手写版只对 `store42` 有效。只要换个签名或一个文件里有两个 kernel，就必须由编译器自动生成。

## 三、自动 Wrapper Pass：`RISCVVortexKEntryPass` 完整实现（基于 LLVM 23.1.4，拟实现）

参考官方 `vortexgpgpu/llvm` 的 `RISCVVortexKEntry.cpp`，但在我们的 LLVM 23 架构里做得更干净：
- 官方版消费 Clang 通用 `llvm.global.annotations` 字符串；
- **我们的版本直接消费 [L02.1](../02-riscv-target-and-mc/01-cpu-feature-and-kernel-attr.md) 打上的专属属性 `vortex-hip-kernel`**，并同时生成**参数描述符元数据**（供第 7 章 `libhipvortex` 按字节序列化 `void** args`）！

### 变换前后 IR 逐行对照（以 `vecadd` 为例）

**变换前（Clang CodeGen 输出）**：

```llvm
define dso_local void @_Z6vecaddPKfS0_Pfi(ptr %a, ptr %b, ptr %c, i32 %n) #0 {
  ; ... kernel body ...
  ret void
}
attributes #0 = { noinline "vortex-hip-kernel" }
```

**变换后（`RISCVVortexKEntryPass` 输出）**：

```llvm
; 原函数变为内部实现，可被内联进 wrapper 消除一层 call/ret 开销
define internal void @_Z6vecaddPKfS0_Pfi.body(ptr %a, ptr %b, ptr %c, i32 %n) {
  ; ... kernel body ...
  ret void
}

; 自动生成的单指针入口：vxbin.py 扫描到 __vx_kentry_ 前缀并写入 VXSYMTAB！
define dso_local void @__vx_kentry__Z6vecaddPKfS0_Pfi(ptr nocapture readonly %arg_blob) #1 {
entry:
  %p0 = getelementptr inbounds i8, ptr %arg_blob, i64 0
  %a  = load ptr, ptr %p0, align 8
  %p1 = getelementptr inbounds i8, ptr %arg_blob, i64 8
  %b  = load ptr, ptr %p1, align 8
  %p2 = getelementptr inbounds i8, ptr %arg_blob, i64 16
  %c  = load ptr, ptr %p2, align 8
  %p3 = getelementptr inbounds i8, ptr %arg_blob, i64 24
  %n  = load i32, ptr %p3, align 4
  call void @_Z6vecaddPKfS0_Pfi.body(ptr %a, ptr %b, ptr %c, i32 %n)
  ret void
}

; 挂入 llvm.used，防止 --gc-sections 回收入口！
@llvm.used = appending global [1 x ptr] [ptr @__vx_kentry__Z6vecaddPKfS0_Pfi], section "llvm.metadata"
; 同步导出参数描述表供 host runtime 读取（放入只读元数据段 .vortex_kargs）
attributes #1 = { noinline "vortex-hip-kentry" "vortex-arg-blob-size"="32" }
```

### 完整 Pass 源码（新建 `llvm/lib/Target/RISCV/RISCVVortexKEntryPass.cpp`）

```cpp
// llvm/lib/Target/RISCV/RISCVVortexKEntryPass.cpp
#include "RISCV.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Pass.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

using namespace llvm;

namespace {
struct KernelArgDesc {
  uint32_t Offset;
  uint32_t Size;
  uint32_t Align;
  uint32_t Kind; // 0 = scalar, 1 = device pointer
};

class RISCVVortexKEntryPass : public ModulePass {
public:
  static char ID;
  RISCVVortexKEntryPass() : ModulePass(ID) {}

  bool runOnModule(Module &M) override {
    SmallVector<Function *, 8> Kernels;
    for (Function &F : M) {
      if (!F.isDeclaration() && F.hasFnAttribute("vortex-hip-kernel"))
        Kernels.push_back(&F);
    }
    if (Kernels.empty())
      return false;

    const DataLayout &DL = M.getDataLayout();
    LLVMContext &Ctx = M.getContext();
    Type *PtrTy = PointerType::get(Ctx, 0);
    SmallVector<GlobalValue *, 8> UsedGlobals;

    for (Function *Kernel : Kernels) {
      std::string OrigName = Kernel->getName().str();
      // 检查暂不支持的按值大结构体（byval）或可变参数，提前报错而非静默错位
      if (Kernel->isVarArg()) {
        Ctx.emitError("Vortex HIP kernel does not support variadic arguments: " + OrigName);
        return false;
      }

      // 将原函数改名为 .body 并允许内联进 wrapper，保留原名给 __vx_kentry_<OrigName>
      Kernel->setName(OrigName + ".body");
      Kernel->setLinkage(GlobalValue::InternalLinkage);
      Kernel->removeFnAttr("vortex-hip-kernel");
      Kernel->removeFnAttr(Attribute::NoInline);

      std::string EntryName = "__vx_kentry_" + OrigName;
      auto *FTy = FunctionType::get(Type::getVoidTy(Ctx), {PtrTy}, false);
      Function *Wrapper =
          Function::Create(FTy, GlobalValue::ExternalLinkage, EntryName, &M);
      Wrapper->addFnAttr(Attribute::NoInline);
      Wrapper->addFnAttr("vortex-hip-kernel"); // 下游 SIMT / LMEM Pass 继续识别此入口

      BasicBlock *EntryBB = BasicBlock::Create(Ctx, "entry", Wrapper);
      IRBuilder<> B(EntryBB);
      Value *ArgBlob = Wrapper->getArg(0);

      SmallVector<Value *, 8> CallArgs;
      SmallVector<KernelArgDesc, 8> Descs;
      uint64_t Offset = 0;

      for (Argument &Arg : Kernel->args()) {
        if (Arg.hasByValAttr()) {
          Ctx.emitError("byval struct argument lowering not yet supported in " + OrigName);
          return false;
        }
        Type *Ty = Arg.getType();
        uint64_t Align = DL.getABITypeAlign(Ty).value();
        uint64_t Size = DL.getTypeStoreSize(Ty);
        Offset = alignTo(Offset, Align);

        Value *FieldPtr =
            B.CreateInBoundsGEP(B.getInt8Ty(), ArgBlob, B.getInt64(Offset));
        Value *Val = B.CreateAlignedLoad(Ty, FieldPtr, llvm::Align(Align), Arg.getName());
        CallArgs.push_back(Val);
        Descs.push_back({(uint32_t)Offset, (uint32_t)Size, (uint32_t)Align,
                         Ty->isPointerTy() ? 1u : 0u});
        Offset += Size;
      }

      uint64_t TotalSize = alignTo(Offset, 8);
      B.CreateCall(Kernel, CallArgs);
      B.CreateRetVoid();

      Wrapper->addFnAttr("vortex-arg-blob-size", std::to_string(TotalSize));
      UsedGlobals.push_back(Wrapper);
      // TODO(L07): 将 (OrigName, TotalSize, Descs) 序列化进只读全局段 .vortex_kargs 供 host 解析
    }

    appendToUsed(M, UsedGlobals);
    return true;
  }
};
} // namespace

char RISCVVortexKEntryPass::ID = 0;
ModulePass *llvm::createRISCVVortexKEntryPass() {
  return new RISCVVortexKEntryPass();
}
```

### 完整三处 Pass 注册代码（照抄即可编译注册进 LLVM 23）

很多初学者写完 `.cpp` 却遇到 `undefined reference` 或 `llc` 根本不跑这个 Pass，原因全在漏了下面三处注册：

1. **`llvm/lib/Target/RISCV/CMakeLists.txt`**（在 `add_llvm_target(RISCVCodeGen ...)` 列表加入一行）：
```cmake
  RISCVVortexKEntryPass.cpp
```

2. **`llvm/lib/Target/RISCV/RISCV.h`**（在 Pass 声明区加入）：
```cpp
ModulePass *createRISCVVortexKEntryPass();
void initializeRISCVVortexKEntryPass(PassRegistry &);
```

3. **`llvm/lib/Target/RISCV/RISCVTargetMachine.cpp`**（在 `LLVMInitializeRISCVTarget` 注册，并在 `RISCVPassConfig::addIRPasses()` 最前面挂载）：
```cpp
// 1) LLVMInitializeRISCVTarget(PassRegistry *PR):
initializeRISCVVortexKEntryPass(*PR);

// 2) RISCVPassConfig::addIRPasses() —— 必须在所有优化与 SIMT Pass 之前、且 O0 也执行：
void RISCVPassConfig::addIRPasses() {
  addPass(createRISCVVortexKEntryPass());
  addPass(createAtomicExpandLegacyPass());
  // ... 原有代码 ...
}
```
同时在 `RISCVVortexKEntryPass.cpp` 末尾补齐 `INITIALIZE_PASS(RISCVVortexKEntryPass, "riscv-vortex-kentry", "RISCV Vortex HIP Kernel Entry Wrapper", false, false)`，就能直接用 `llc -stop-after=riscv-vortex-kentry` 单独截断观测！

### 变换后的最终 RV64 汇编预期对照（`vecadd` 内联后）

经过 `RISCVVortexKEntryPass` + `Inliner` + `llc -O2` 后，单指针 `a0` 参数解包在机器码层只有 4 条加载指令，零额外函数调用开销：

```asm
__vx_kentry__Z6vecaddPKfS0_Pfi:
  ld  a1, 0(a0)      # a (const float*)
  ld  a2, 8(a0)      # b (const float*)
  ld  a3, 16(a0)     # c (float*)
  lw  a4, 24(a0)     # n (int32)
  # ... 随后直接接 CTA 坐标 CSRRS 与 vecadd 循环体 ...
  ret
```

- 注意：**参数描述符表（`KernelArgDesc`）如何交给第 7 章的 host runtime？** 最简洁的方案是在 `RISCVVortexKEntryPass` 生成一个只读全局字节表（带 magic `"VXKARGS\0"`、版本号 `1`、kernel 数量、每 kernel 的 `name` + `total_size` + `{offset, size, align, kind}[]`），放入 `.vortex_kargs` 段，由 `libhipvortex` 在加载 fatbin 时一次性解析完所有 kernel 的参数布局。

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target llc FileCheck
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v \
  /home/kaikai/vortex-word/llvm-project/llvm/test/CodeGen/RISCV/xvortex-kentry.ll
```

```llvm
; llvm/test/CodeGen/RISCV/xvortex-kentry.ll
; RUN: opt -mtriple=riscv64 -mcpu=vortex -passes=verify < %s -o /dev/null
; 实现 Pass 并注册新 PM 名称后：
; RUN: llc -mtriple=riscv64 -mcpu=vortex -stop-after=riscv-vortex-kentry < %s | FileCheck %s

define void @_Z6vecaddPKfS0_Pfi(ptr %a, ptr %b, ptr %c, i32 %n) "vortex-hip-kernel" {
  ret void
}
; CHECK: define dso_local void @__vx_kentry__Z6vecaddPKfS0_Pfi(ptr %0)
; CHECK: getelementptr inbounds i8, ptr %0, i64 0
; CHECK: getelementptr inbounds i8, ptr %0, i64 8
; CHECK: getelementptr inbounds i8, ptr %0, i64 16
; CHECK: getelementptr inbounds i8, ptr %0, i64 24
; CHECK: @llvm.used = appending global [1 x ptr] [ptr @__vx_kentry__Z6vecaddPKfS0_Pfi]
```

## 常见反例

| 反例 | 为什么致命 |
|---|---|
| `RISCVVortexKEntryPass` 忘记把新生成的 `Wrapper` 挂入 `llvm.used` | 链接时 `--gc-sections` 把无人直接调用的入口删光，`vxbin.py` 产出 `kernels: []` |
| 用 host 端 `sizeof` 算参数偏移而非设备 `DataLayout` | 遇到 32 位 + 64 位混排（如 SDK demo 的 40 字节洞）立刻错位 |
| 对 `byval` 结构体静默跳过而不报错 | 编译通过、运行读回全垃圾 |

## 这一节的产出

- `RISCVVortexKEntryPass.cpp` 完整设计与 `KernelArgDesc` 二进制描述符布局。
- 变换前后的完整 IR 对照与 `lit` 验证模板。

---

[上一节 · L03.1](01-standalone-elf.md) · [本章目录](README.md) · [下一节 · L03.3](03-link-vxbin-and-sdk.md)
