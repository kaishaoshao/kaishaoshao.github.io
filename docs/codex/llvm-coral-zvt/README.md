# 《LLVM RISC-V 矩阵扩展深度实战：从 Zvt 补丁到 `-mcpu`、Hazard Pass 与微架构调度》

> **基线**：LLVM `24.0.0git`（`iree-org/llvm-project` `6cce5bca3b`）；CoralNPU Zvt 补丁（9 文件、824 行）；Zvt draft spec v0.3（`zvt-20260427`）。

这是一套面向 **LLVM 后端工程师、AI 芯片编译器工程师与体系结构协同设计者** 的深度实战教材。它以 CoralNPU 的 `llvm-project-0001-add-zvt-support.patch` 为解剖样本，不只教你“抄几行 TableGen 让测试变绿”，而是用**一个贯穿全书的 INT8 Tiled GEMM 微核**，带你从 Clang Builtins / Driver 一路穿透到 SelectionDAG、寄存器分配、VSETVLI 数据流格、手写 `MachineFunctionPass`、`MachineScheduler` 与 `llvm-mca` 微架构甘特图。

## 为什么这套教程值得通读

原始 Zvt 补丁让工具链具备了“汇编和选出 Zvt 指令”的能力，但它刻意留下了四个工程鸿沟：

```text
# 缺口 1：没有 Target 身份（-mcpu 不被识别）
$ llvm-mc -triple=riscv32 -mcpu=coral-rv32
'coral-rv32' is not a recognized processor for this target

$ llc -mtriple=riscv32 -mcpu=help 2>&1 | grep coral-rv32
（无输出）

# 缺口 2：反汇编表未挂接（DecoderNamespace="Zvt" 未进 RISCVDisassembler.cpp）
$ llvm-objdump -d zvt.o
（若只打原始 9 文件补丁，无法把编码回读为 Zvt 助记符）

# 缺口 3：隐藏的语义与状态机漏洞
# - int_riscv_zvt_vtmv_v_t 标了 IntrNoMem 却没标副作用，opt -passes=gvn 会把跨 vtmms 的二次读取直接折叠成 0！
# - 普通 RVV 指令（vadd.vv）被调度进 msetmtype..vtmms 区间时，InsertVSETVLI 会在活跃区段内插 vsetvli！

# 缺口 4：没有调度模型，llvm-mca 直接失败
$ llvm-mca -mtriple=riscv32 -mcpu=generic-rv32 -mattr=+zvtbase,+zvt8e,+zvti8i32mm zvt.s
error: unable to resolve scheduling class for write variant.
note: instruction: msetmtype a0, a1
```

全书 8 章围绕这四个真实缺口展开，每节都遵循统一的 **六段式工程节奏**：

1. **现场问题（Symptom）**：真实报错、静默错误编译或低效流水线甘特图；
2. **底层原理（Under the Hood）**：LLVM 内部数据结构、Pass 算法与 `llvm-tblgen` 生成的 `.inc` C++ 源码剖析；
3. **动手实现（Implementation）**：完整可编译代码与关键字段设计取舍；
4. **可观测验证（Observe）**：实测的 `-debug-only=...`、`-stop-after=...`、`-verify-machineinstrs` 与 `llvm-mca -timeline` 输出解读；
5. **刻意破坏实验（Break-It Lab）**：故意改坏 1 行，观察编译器如何崩溃或静默错编，建立排错肌肉记忆；
6. **进阶思考（Deep Dive）**：面向真实 AI 芯片与上游社区的开放架构议题。

## 8 章全景与核心交付物

| 章 | 主题 | 离开本章时的硬核产物 |
| --- | --- | --- |
| [Ch00](chapters/00-background/README.md) | 背景、Zvt 硬件与贯穿微核 | 理解 `mt0-mt15`/`mtype`/`vtype`/`vl` 状态机，拿到贯穿全书的 `gemm_int8_16x16.ll` |
| [Ch01](chapters/01-patch-and-tablegen/README.md) | 补丁解剖与 `.inc` 内部机制 | 读懂 4 份 `.inc` 生成代码；修复反汇编表；亲手复现 `vtmv.v.t` 的 GVN 静默错编漏洞 |
| [Ch02](chapters/02-mcpu-and-driver/README.md) | `-mcpu=coral-rv32` 与 Clang Driver | 拆分 `Zvtbase -> Zve32x`；落地 `CORAL_RV32`；打通 Clang Driver 到 `.riscv.attributes` |
| [Ch03](chapters/03-builtins-and-isel/README.md) | Clang Builtins 到 SelectionDAG | 掌握 `BuiltinsRISCV.td` 降级、RVV `TypeLegalizer`（定长 vs `vscale`）、Chain/FRM 与 Pseudo |
| [Ch04](chapters/04-tile-registers-and-ra/README.md) | Tile 寄存器与寄存器分配 | 看透 `TR` 物理寄存器与 `-verify-machineinstrs`；掌握“可分配 Tile 寄存器”的 Spill/Reload/ABI 设计 |
| [Ch05](chapters/05-vsetvli-and-hazard-pass/README.md) | VSETVLI 数据流与手写 Hazard Pass | 吃透三阶段 VSETVLI 数据流格；复现 `vadd.vv` 干扰现场；手写 `RISCVZvtHazardVerifier` 与 `ScheduleDAGMutation` |
| [Ch06](chapters/06-scheduling-and-codesign/README.md) | 调度模型与微架构协同实验 | 落地 LLVM 24 `CoralZvtModel`（`ReleaseAtCycles`）；读懂 `MachineScheduler` 与双缓冲 GEMM 甘特图对比 |
| [Ch07](chapters/07-verification-and-upstream/README.md) | 回归矩阵、调试大全与上游/Triton 衔接 | 建立 7 项 Zvt lit + 936 项上游零回归门禁；掌握 TableGen 调试术、RTL 校准与 Triton-Coral 契约 |

## 读者与前置

- **能力前置**：能读 C++、TableGen 与 LLVM IR；了解基础 RISC-V（RV32IMF）与 RVV（`vsetvli`/SEW/LMUL）概念。
- **环境前置**：一套可增量编译的 LLVM 24 RISCV 后端构建目录（`llc`、`llvm-mc`、`llvm-mca`、`llvm-objdump`、`opt`、`llvm-lit`、`FileCheck`）。
- **示例文件**：[examples/](examples/) 下提供全部实测通过的 `.s`、`.ll`、`.mir` 输入与文档一致性检查脚本 `check_docs.py`。

## 四条阅读路径

- **系统学透 LLVM 后端（推荐）**：Ch00 → Ch07 按序通读并完成每节 Break-It Lab。
- **快速给自研芯片加 `-mcpu` 与调度模型**：Ch00 → Ch01.2 → Ch02 → Ch06 → Ch07.1。
- **专攻 RVV / 矩阵扩展 Pass 与正确性**：Ch01.4（GVN 漏洞）→ Ch03.2（可伸缩向量）→ Ch04 → Ch05（VSETVLI + Hazard Pass）。
- **对接上层 Triton / MLIR 后端**：Ch00.3 → Ch02.2 → Ch03.3 → Ch07.3（衔接 `triton-coral` 教程）。

> **说明**：Ch01~Ch02、Ch06~Ch07 的核心命令、`.inc` 片段、GVN 漏洞复现、`mixed_vadd_zvt` 现象、7 项 Zvt lit 用例及 `MC/RISCV`（618 项）/`llvm-mca/RISCV`（318 项）回归均已在 Coral LLVM 24 上实测核对；Ch03 的 Clang Builtin 扩展、Ch04 的可分配 `TR` 演进与 Ch05 的 `RISCVZvtHazardPass` 给出面向 LLVM 24 API 的完整设计实现与验收方案，并在正文中明确标注基线与演进边界。

开始阅读：[全书目录与验收矩阵](tutorial.md) · [第 0 章](chapters/00-background/README.md)
