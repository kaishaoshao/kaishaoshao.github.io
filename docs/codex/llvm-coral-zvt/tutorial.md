# 《LLVM RISC-V 矩阵扩展深度实战》全书目录与验收矩阵

> 基线：LLVM `24.0.0git`（`6cce5bca3b`）+ CoralNPU Zvt 补丁（`zvt-20260427`）。构建步骤见 [build.md](build.md)，一键验证运行 `bash examples/verify_examples.sh`，参考补丁位于 [examples/patches/](examples/patches/)。
>
> **状态口径**：`[已验证]` 表示已按本节命令在宿主机跑通并留下可复现产物（构建、`llc`/`llvm-mc`/`llvm-mca`/`llvm-lit` 输出），**不代表已上 Coral RTL/硅片**；`[待工程落地]` 表示给出方案与设计约束、尚无端到端执行产物。逐节状态以本目录为准，并与各章 README 同步。
>
> **完成度（2026-12-14）**：25 节中 **23 节 `[已验证]`**，2 节 `[待工程落地]`（L04.3、L07.3）。

## 最终验收命令行

完成全书后，以下命令应全部成立（零报错、零未建模指令）：

```bash
# 1. CPU 身份可识别（注意 -mcpu=help 输出到 stderr）
llc -mtriple=riscv32 -mcpu=help 2>&1 | grep coral-rv32

# 2. MC 编码与反汇编闭环（直接使用 coral-rv32 内置的 zvtbase/zvt8e/zvti8i32mm）
llvm-mc -triple=riscv32 -mcpu=coral-rv32 -show-encoding examples/zvt.s
llvm-mc -triple=riscv32 -mcpu=coral-rv32 -filetype=obj examples/zvt.s -o /tmp/zvt.o
llvm-objdump -d --mcpu=coral-rv32 /tmp/zvt.o

# 3. 纯 C (<riscv_zvt.h>) 一步编出 ELF 并反汇编（无需手动拼 -march）
clang --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c examples/gemm_zvt.c -o /tmp/gemm_zvt.o
llvm-objdump -d --mcpu=coral-rv32 /tmp/gemm_zvt.o

# 4. 贯穿全书的 INT8 Tiled GEMM 微核端到端编译 + MachineVerifier 零警告
llc -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -filetype=asm examples/gemm_int8_16x16.ll -o -

# 4. 混合标量 + vsetvli + Zvt 调度模型与双缓冲甘特图
llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 -iterations=100 examples/zvt-mixed.s
llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 -iterations=10 \
  -timeline -timeline-max-iterations=2 examples/gemm_tile_loop.s

# 5. 全量 lit 回归门禁
llvm-lit -v \
  llvm/test/MC/RISCV/rvv/zvt.s \
  llvm/test/MC/RISCV/zvt-basic.s \
  llvm/test/MC/RISCV/zvt-matmul.s \
  llvm/test/CodeGen/RISCV/zvt-cpu.ll \
  llvm/test/CodeGen/RISCV/zvt-vsetvli.mir \
  llvm/test/CodeGen/RISCV/zvt-sched.mir \
  llvm/test/CodeGen/RISCV/zvt-hazard-verifier.mir \
  llvm/test/Transforms/GVN/RISCV/zvt-vtmv-side-effects.ll \
  llvm/test/tools/llvm-mca/RISCV/coral-zvt.s
```

---

## 全书 8 章详细目录

### [第 0 章 背景、Zvt 硬件与贯穿全书的 GEMM 微核](chapters/00-background/README.md)（Ch00）

- [L00.1 目标、四个真实缺口与四层验收边界](chapters/00-background/01-goal-and-verification.md) `[已验证]`
- [L00.2 Zvt 硬件状态机：`mt0-mt15`、`mtype`/`vtype`/`vl` 与指令族](chapters/00-background/02-zvt-hardware.md) `[已验证]`
- [L00.3 贯穿全书的 INT8 Tiled GEMM 微核与 LLVM 后端全景流水线](chapters/00-background/03-running-kernel-and-pipeline.md) `[已验证]`

### [第 1 章 补丁解剖与 TableGen `.inc` 内部机制](chapters/01-patch-and-tablegen/README.md)（Ch01）

- [L01.1 补丁 9 文件地图与 `llvm-tblgen` 生成的 4 份 `.inc` 源码解剖](chapters/01-patch-and-tablegen/01-patch-map-and-inc-internals.md) `[已验证]`
- [L01.2 8 个 Zvt Feature、`Zve32f` 依赖过宽争议与 `Zve32x` 拆分](chapters/01-patch-and-tablegen/02-features-and-zve32x-split.md) `[已验证]`
- [L01.3 位域编码、`nf` 复用、`alt` 位与 `RISCVDisassembler` 反汇编注册](chapters/01-patch-and-tablegen/03-instructions-encoding-and-disasm.md) `[已验证]`
- [L01.4 Intrinsic 内存属性、Chain 与实战复现 `vtmv.v.t` 的 GVN 静默错编漏洞](chapters/01-patch-and-tablegen/04-intrinsics-side-effects-and-gvn-lab.md) `[已验证]`

### [第 2 章 Target 身份、`-mcpu=coral-rv32` 与 Clang Driver 全链路](chapters/02-mcpu-and-driver/README.md)（Ch02）

- [L02.1 `-march`/`-mcpu`/`-mattr`/`-mtune` 契约与 `RISCVTargetDefEmitter` 生成链](chapters/02-mcpu-and-driver/01-mcpu-contract-and-target-parser.md) `[已验证]`
- [L02.2 落地 `CORAL_RV32`、Feature 覆盖优先级与正负例验收矩阵](chapters/02-mcpu-and-driver/02-add-coral-rv32-and-verify.md) `[已验证]`
- [L02.3 Clang Driver、`cc1` 传递链与 ELF `.riscv.attributes` 透传](chapters/02-mcpu-and-driver/03-clang-driver-and-elf-attributes.md) `[已验证]`

### [第 3 章 从 Clang Builtins 到 SelectionDAG 指令选择](chapters/03-builtins-and-isel/README.md)（Ch03）

- [L03.1 在 Clang 中暴露 Zvt C Builtins：`BuiltinsRISCV.td`、`SemaRISCV` 与端到端 C→ELF](chapters/03-builtins-and-isel/01-clang-builtins-lowering.md) `[已验证]`
- [L03.2 SelectionDAG 类型合法化：为什么 `<8 x i8>` 崩溃而 `<vscale x 8 x i8>` 通过](chapters/03-builtins-and-isel/02-type-legalizer-scalable-vs-fixed.md) `[已验证]`
- [L03.3 `Pat` 与手写 `Select` 分工：Chain、FRM、`PseudoToVInst` 与 DAG 追踪](chapters/03-builtins-and-isel/03-dag-isel-chains-and-pseudos.md) `[已验证]`

### [第 4 章 Tile 寄存器表示、MachineVerifier 与寄存器分配](chapters/04-tile-registers-and-ra/README.md)（Ch04）

- [L04.1 `TR` 寄存器类、`getTileReg` 与 `-verify-machineinstrs` 门禁](chapters/04-tile-registers-and-ra/01-tr-physical-regs-and-verifier.md) `[已验证]`
- [L04.2 物理寄存器在 `LiveIntervals`、Coalescing 与调用约定（ABI）中的语义](chapters/04-tile-registers-and-ra/02-liveness-coalescing-and-abi.md) `[已验证]`
- [L04.3 进阶架构设计：如何把静态 `TR` 演进为可分配的虚拟 Tile 寄存器](chapters/04-tile-registers-and-ra/03-designing-allocatable-tile-regs.md) `[待工程落地]`

### [第 5 章 VSETVLI 数据流格与手写 Zvt Hazard Pass](chapters/05-vsetvli-and-hazard-pass/README.md)（Ch05）

- [L05.1 `RISCVInsertVSETVLI` 三阶段数据流格、`TWiden` 与两处硬编码审查](chapters/05-vsetvli-and-hazard-pass/01-vsetvli-dataflow-lattice.md) `[已验证]`
- [L05.2 真实事故现场：当 `vadd.vv` 混入 Zvt 区间触发 `vsetvli a0, zero, 1536`](chapters/05-vsetvli-and-hazard-pass/02-zvt-vsetvli-interleaving-bug.md) `[已验证]`
- [L05.3 动手实现 `RISCVZvtHazardVerifier` Pass 与 `ScheduleDAGMutation` 屏障](chapters/05-vsetvli-and-hazard-pass/03-writing-zvt-hazard-pass-and-dag-mutation.md) `[已验证]`

### [第 6 章 LLVM 24 调度模型、`MachineScheduler` 与微架构协同实验](chapters/06-scheduling-and-codesign/README.md)（Ch06）

- [L06.1 `MachineScheduler` 原理：`ScheduleDAGMI`、`SUnit` 与 `MicroOpBufferSize`](chapters/06-scheduling-and-codesign/01-machine-scheduler-and-sched-model.md) `[已验证]`
- [L06.2 编写 LLVM 24 `RISCVSchedCoralZvt.td`：`ReleaseAtCycles`、标量基线与 `InstRW`](chapters/06-scheduling-and-codesign/02-coral-zvt-sched-model-llvm24.md) `[已验证]`
- [L06.3 双缓冲 GEMM 甘特图实战：顺序单发射 vs 乱序队列 vs 共享/独立端口协同实验](chapters/06-scheduling-and-codesign/03-double-buffer-mca-and-hw-codesign.md) `[已验证]`

### [第 7 章 回归门禁、TableGen 调试大全、校准与衔接 Triton](chapters/07-verification-and-upstream/README.md)（Ch07）

- [L07.1 四层 lit 回归矩阵与 936 项 RISCV MC/MCA 全量零回归 CI 门禁](chapters/07-verification-and-upstream/01-regression-matrix-and-ci.md) `[已验证]`
- [L07.2 从零新增一条 Zvt 指令的 8 步走查与 TableGen 排错手册](chapters/07-verification-and-upstream/02-add-instruction-and-tablegen-debug.md) `[已验证]`
- [L07.3 RTL/QEMU 周期校准、上游评审红线与 `triton-coral` 契约衔接](chapters/07-verification-and-upstream/03-calibration-upstream-and-triton-handoff.md) `[待工程落地]`

---

## 全书验收矩阵

| 维度 | 核心验证命令 | 实测通过信号 |
| --- | --- | --- |
| CPU 识别 | `llc -mtriple=riscv32 -mcpu=help 2>&1 \| grep coral-rv32` | 输出 `coral-rv32 - Select the coral-rv32 processor.` |
| MC 编解码 | `llvm-lit llvm/test/MC/RISCV/zvt-basic.s llvm/test/MC/RISCV/zvt-matmul.s llvm/test/MC/RISCV/rvv/zvt.s` | 黄金字节 + `llvm-objdump` 反汇编回读 + 负例全绿 |
| GVN 漏洞修复 | `opt -passes=gvn -S examples/vtmv_gvn_bug.ll` | 修复后两次 `vtmv.v.t` 与 `sub` 完整保留（`zvt-vtmv-side-effects.ll` 通过） |
| CodeGen + Verifier | `llc -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs examples/gemm_int8_16x16.ll` | 零警告产出完整 K-loop 汇编，属性含 `zve32x` 而非 `zve32f` |
| VSETVLI + Hazard Pass | `llc -mtriple=riscv32 -mcpu=coral-rv32 -riscv-verify-zvt-hazards examples/mixed_vadd_zvt.ll` | 精准拦截区间干扰 `vsetvli`（`zvt-hazard-verifier.mir` 跨块测试通过） |
| 调度与甘特图 | `llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 -timeline examples/gemm_tile_loop.s` | 零 scheduling class 报错，`Block RThroughput: 32.0`，输出完整甘特图 |
| Clang Zvt SDK | `clang --target=riscv32 -mcpu=coral-rv32 -ffreestanding -O2 -c examples/gemm_zvt.c` | 23 个 Builtin + `<riscv_zvt.h>` + `__riscv_zvt*` 预定义宏 + 7+1 项 Sema/Feature 门禁 + 端到端 C→ELF 全绿 |
| VSETVLI 精度修复 | `llvm-lit llvm/test/CodeGen/RISCV/zvt-vsetvli.mir llvm/test/CodeGen/RISCV/zvt-alt-fmm.ll` | 纯 Zvt 函数触发、`isZvtZero`（`528`）、FP8（`1536`）vs FP16（`1032`）全部通过 |
| 全量无回归 | `llvm-lit llvm/test/MC/RISCV llvm/test/tools/llvm-mca/RISCV` | 12 项 LLVM Zvt + 2 项 Clang Zvt + **17/17 `verify_examples.sh`** + `MC/RISCV` 618 + `llvm-mca/RISCV` 318（936 项零退化） |
