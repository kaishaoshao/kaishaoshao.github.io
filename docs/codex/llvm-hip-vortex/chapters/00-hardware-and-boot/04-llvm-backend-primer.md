# L00.4 后面开发必备的 LLVM 23 后端背景

后面第 1～7 章会反复修改 Clang 与 LLVM 23 的 `RISCV` 后端。如果你此前只写过业务 C++、没改过 LLVM，这一节把整套开发中一定会用到的 **4 块核心背景** 一次性讲清楚：**编译流水线与分层、TableGen 生成机制、IR/MIR Pass 开发基础、以及七层调试与 `lit/FileCheck` 工具箱**。

## 一、LLVM/Clang 完整编译流水线：你在哪一层改代码？

从 `.hip` 到最终可执行文件，代码会流经 6 个清晰阶段；记住“**每类需求改哪一层**”，就不会找错目录：

```text
  .hip 源码
     │
     ▼ [1. Clang Driver]  clang/lib/Driver/
     │    解析 -mcpu=vortex / --offload-arch=vortex，拆出 Host 与 Device 两个编译作业
     ▼ [2. Clang Front-End (-cc1)]  clang/lib/{Basic,Sema,CodeGen}/
     │    词法/语法 → AST → Sema 检查非法跨端调用 → CodeGen 发射 LLVM IR
     │    (本教程改动：addrspace(3) 映射、vortex-hip-kernel 属性、BuiltinsRISCV)
     ▼ [3. LLVM IR 与中端/后端 IR Pass]  llvm/lib/Target/RISCV/ (addIRPasses)
     │    目标无关 SSA IR，所有结构性语义变换在此发生
     │    (本教程改动：RISCVVortexKEntryPass、Uniformity、StructurizeCFG、
     │                RISCVVortexDivergencePass、RISCVVortexLowerSharedMemPass)
     ▼ [4. SelectionDAG 指令选择 (ISel)]  llvm/lib/Target/RISCV/RISCVISel*
     │    把每个基本块的 IR 建成有向无环图 (SDNode) → 类型合法化 (如 RV64 i32→i64)
     │    → 操作合法化 → 模式匹配 (TableGen Pat) 生成目标机器指令
     ▼ [5. MIR 机器层优化与寄存器分配]  llvm/lib/CodeGen/ + Target/RISCV/
     │    虚拟寄存器 MIR → 寄存器分配 (RA) → 栈帧插入 → 伪指令展开 (ExpandPseudo)
     │    → 调度与发射前校验 (本教程改动：PseudoVXSplitBeq、RISCVVortexVerifySIMTPass)
     ▼ [6. MC 层与 LLD 链接]  llvm/lib/Target/RISCV/{MCTargetDesc,AsmParser,Disassembler}/
          MCInst → 32 位机器码编码 / 汇编打印 / ELF 反汇编 → ld.lld 链接 + vxbin.py 打包
```

**初学 LLVM 最关键的一个分水岭**：
- **IR 层**（`.ll`）：有无限虚拟寄存器、类型严格（`i1`/`i32`/`i64`/`ptr`）、有 `Module`/`Function`/`BasicBlock`/`Instruction` 四层对象，适合写**结构性改写**（自动 wrapper、CFG 规整、分歧插入、LMEM 地址替换）；
- **MIR 层**（`MachineFunction`/`MachineBasicBlock`/`MachineInstr`）：已经变成具体的 RISC-V 指令（`ADD`/`BEQ`/`CSRRS`/`VX_SPLIT`）和物理寄存器（`X10`/`a0`），适合做**精确控制指令紧邻关系与防止标量优化破坏 SIMT 约束**。

## 二、TableGen（`.td`）实战速览：为什么写几行 `.td` 就能改四处 C++？

LLVM 后端里大量重复代码（CPU 特性表、指令编码表、汇编解析表、反汇编表、指令选择表）不是手写 C++，而是写声明式的 **TableGen (`.td`)** 文件，编译时由 `llvm-tblgen` 自动生成 `.inc` 头文件再 `#include` 进 C++ 源码。

本书最常打交道的 5 类 `.td` 文件与它们的产物：

| `.td` 文件 | 写什么 | `llvm-tblgen` 生成什么（在 `build/llvm/lib/Target/RISCV/`） |
|---|---|---|
| `RISCVFeatures.td` | 扩展特性与谓词（`FeatureVendorXVortex`、`HasVendorXVortex`） | `RISCVGenSubtargetInfo.inc`（`Subtarget->hasVendorXVortex()`） |
| `RISCVProcessors.td` | CPU 模型（`def VORTEX : RISCVProcessorModel<...>`） | `RISCVGenSubtargetInfo.inc`（`-mcpu=vortex` 默认 ISA 列表） |
| `RISCVInstrInfoXVortex.td` | 指令位段（`RVInstR`）、汇编格式、ISel `Pat`、伪指令 `Pseudo` | `RISCVGenAsmMatcher.inc`、`MCCodeEmitter.inc`、`DisassemblerTables.inc`、`DAGISel.inc` |
| `IntrinsicsRISCVXVortex.td` | IR 内建函数（`int_riscv_vortex_*` 与 `IntrConvergent` 属性） | `llvm/IR/IntrinsicsRISCV.h`（`Intrinsic::riscv_vortex_*` 枚举） |
| `BuiltinsRISCV.td` | C/HIP 源码可见的 `__builtin_riscv_*` | `clang/Basic/BuiltinsRISCV.inc`（`RISCV::BI__builtin_riscv_*`） |

**看懂一段 `.td` 的最小语法**（以第 2 章 `VX_VOTE_ALL` 为例）：

```tablegen
// let ... in { ... } 表示给块内所有定义批量设字段
let Predicates = [HasVendorXVortex], DecoderNamespace = "XVortex" in {
  // RVInstR<funct7, funct3, opcode, (outs 输出操作数), (ins 输入操作数), 助记符, 参数格式>
  def VX_VOTE_ALL : RVInstR<0b0000001, 0b000, OPC_CUSTOM_0,
                            (outs GPR:$rd), (ins GPR:$rs1),
                            "vx_vote_all", "$rd, $rs1"> {
    let rs2 = 0;  // 不在 (ins) 里的位段必须显式定死，否则编码不确定
  }
}

// Pat<(输入的 SelectionDAG 模式), (输出的机器指令)>
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_vote_all GPR:$rs1)),
            (VX_VOTE_ALL GPR:$rs1)>;
}
```

## 三、写一个 LLVM Pass 需要掌握的 5 个核心概念

后面第 3～6 章你要亲手写 4 个自定义 Pass（`KEntryPass`、`DivergencePass`、`LowerSharedMemPass`、`VerifySIMTPass`），它们共用完全相同的套路：

1. **选对 Pass 粒度**：
   - `ModulePass`：要新建函数、改全局符号表、往 `@llvm.used` 追加元素（如 `RISCVVortexKEntryPass`、`RISCVVortexLowerSharedMemPass`）；
   - `FunctionPass`：只在单个函数内改 IR 指令和基本块（如 `RISCVVortexDivergencePass`）；
   - `MachineFunctionPass`：在 MIR 层读写 `MachineInstr`（如 `RISCVVortexVerifySIMTPass`）。
2. **用 `IRBuilder<>` 造指令**：永远不要手工 `new CallInst(...)` 拼链表，用 `IRBuilder<> B(InsertPoint)` 调 `B.CreateCall` / `B.CreateInBoundsGEP` / `B.CreateAlignedLoad`，安全且不易漏插点。
3. **查分析结果靠 `getAnalysisUsage`**：在 Legacy PassConfig 流水线（`RISCVTargetMachine.cpp` 后端当前仍使用 `TargetPassConfig`）里，通过 `AU.addRequired<UniformityInfoWrapperPass>()` 与 `AU.addRequired<PostDominatorTreeWrapperPass>()` 声明依赖，在 `runOnFunction` 里用 `getAnalysis<...>()` 拿到结果。
4. **把新 Pass 接进编译系统的固定 4 步**：
   - ① 在 `llvm/lib/Target/RISCV/CMakeLists.txt` 加入新 `.cpp` 文件名；
   - ② 在 `llvm/lib/Target/RISCV/RISCV.h` 声明工厂函数 `createRISCVVortex...Pass()` 与 `initialize...Pass(PassRegistry &)`；
   - ③ 在 `llvm/lib/Target/RISCV/RISCVTargetMachine.cpp` 的 `LLVMInitializeRISCVTarget` 里调 `initialize...Pass(*PassRegistry::getPassRegistry())`；
   - ④ 在 `RISCVPassConfig::addIRPasses()`（IR 层）或 `addPreEmitPass2()`（MIR 层）里调 `addPass(createRISCVVortex...Pass())`——**语义转换 Pass 必须放在 `if (getOptLevel() != CodeGenOptLevel::None)` 之外，确保 `-O0` 绝不跳过！**
5. **LLVM 23 接口变化提醒**：网上大量旧教程写的是 `isSourceOfDivergence`（LLVM 16 及以前）或带类型指针 `i32*`（LLVM 14 及以前）。**LLVM 23 已全面使用不透明指针 `ptr`**，且 TTI 分歧接口为 `hasBranchDivergence` + `getValueUniformity`（返回 `ValueUniformity::{Default, AlwaysUniform, NeverUniform}`），本书所有代码均严格对齐 LLVM 23.1.4。

## 四、开发调试五件套与 `lit / FileCheck` 写法

后端排障靠**切开阶段单步看**，不要一上来就跑整条链接再猜哪错了：

| 工具与命令 | 什么时候用 | 看到什么算定位成功 |
|---|---|---|
| `clang++ -### ...` | 查 Driver 到底拆出什么 host/device 命令 | 核对 `-triple`、`-target-cpu`、`-target-feature`、`-fcuda-is-device` |
| `opt -passes='verify,print<uniformity>'` | 验手写/Pass 生成的 IR 合法性与分歧传播 | 无 verifier 报错；`DIVERGENT:` 精准标在 `threadIdx` 派生链上 |
| `llc -mtriple=riscv64 -mcpu=vortex -print-after-all` | 追踪 Pass 在哪一步把 IR/MIR 改坏 | 可用 `-print-after=riscv-isel` 或 `-stop-after=prologepilog` 精确截断 |
| `llc -debug-only=isel,riscv-expand-pseudo` | 看 SelectionDAG 为什么没匹配到你的 `Pat` | 需要 assertions=ON 构建（本书默认开启），逐行打印 DAG 节点匹配过程 |
| `llvm-mc -triple=riscv64 -mattr=+xvortex -show-encoding` | 单独验证汇编与 32 位编码 | 输出小端 4 字节并与手算结果核对 |

**写一份正式 `lit / FileCheck` 回归测试的固定模板**（放在 `llvm/test/MC/RISCV/`、`llvm/test/CodeGen/RISCV/`、`clang/test/CodeGenHIP/`、`clang/test/Driver/`）：

```llvm
; RUN: llc -mtriple=riscv64 -mcpu=vortex -verify-machineinstrs < %s | FileCheck %s
; RUN: 命令把输出通过管道交给 FileCheck；CHECK 匹配顺序，CHECK-NEXT 要求紧邻下一行，
; CHECK-NOT 断言绝不出现，[[REG:[a-z0-9]+]] 捕获寄存器名并在后续行复用校验！
define i32 @demo(i32 %a, i32 %b) {
; CHECK-LABEL: demo:
; CHECK:       addw a0, a0, a1
; CHECK-NEXT:  ret
  %r = add i32 %a, %b
  ret i32 %r
}
```

增量构建后，只跑你改动的单个测试文件（几秒内出结果，不要全量跑数万个 LLVM 测试）：

```bash
cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target clang llc opt llvm-mc FileCheck
/home/kaikai/vortex-word/build/llvm/bin/llvm-lit -v llvm/test/CodeGen/RISCV/vortex-cpu.ll
```

## 常见反例

| 反例 | 为什么浪费时间 |
|---|---|
| 改完一行 `.td` 就跑全量 `ninja` 或全量 `check-llvm` | 链接无关目标耗掉十几分钟；应始终指定 `--target clang llc llvm-mc FileCheck` 并定向跑 `llvm-lit` |
| 照抄网上 LLVM 14/16 旧文章的 `i32*` 指针或 `isSourceOfDivergence` | 在 LLVM 23.1.4 上直接编译报错；始终以本机 `/home/kaikai/vortex-word/llvm-project` 头文件为准 |
| 遇到 ISel 失败不看 `-debug-only=isel` 而靠盲猜改 `.td` | `isel` 日志会直接告诉你某个 `SDNode` 的合法化类型（比如 `i32` 被提升成 `i64`）为什么没命中 `Pat` |
| 把语义转换 Pass 放进 `if (getOptLevel() != CodeGenOptLevel::None)` 里 | `-O2` 全对、`-O0` 直接生成错误机器码 |

## 这一节的产出

- 熟悉 LLVM 23 六阶段编译流水线、5 类 `.td` 文件与 4 步 Pass 注册套路。
- 能熟练使用 `-###`、`opt`、`llc -print-after=...`、`-debug-only=isel`、`llvm-mc` 与 `llvm-lit / FileCheck` 做分层定位。

下一章 [L01.1 双端编译模型、宏属性 AST 与 Sema 双向诊断](../01-hip-frontend/01-dual-frontend-and-sema.md)把这些流水线知识用到真实的 `.hip` 双端编译上。

---

[上一节 · L00.3](03-boot-chain-and-vxbin.md) · [本章目录](README.md) · [下一节 · L01.1](../01-hip-frontend/01-dual-frontend-and-sema.md)
