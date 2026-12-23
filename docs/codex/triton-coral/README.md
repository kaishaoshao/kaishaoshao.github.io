# 《Triton Coral 后端开发实战：从编译器骨架到硬件执行》全书目录

更新日期：2026-12-22（Asia/Shanghai）。

这是一套面向边缘 NPU / AI 芯片编译器开发者的实战教程，系统记录并演示如何在 OpenAI Triton 编译器体系下，从零实现开源 RISC-V **Google Coral NPU（RV32IMF_Zve32x + Zvt 矩阵加速扩展）** 的专用计算后端与执行运行时。

全书采用**“大课（章节）包含小课（小节）”**的书籍化结构，包含 **第 0 章前置知识（8 节）** 与 **12 章、50 节实施课**。每节聚焦一个可验证的增量目标，包含目标与约束、核心代码实现、原理说明及验证步骤。

## 教程目的与核心定位

- **为什么要写这套教程**：开源 AI 编译器资料多停留在 GPU 或高层 IR 演示，很少有人把 **“Triton Python `@triton.jit` → MLIR 方言/优化 Pass → 静态 RV32 ELF → 真实芯片 RTL 仿真执行与硬件周期读回”** 这条全链路从零打通。本教程旨在帮助编译器工程师与 NPU 开发者，在**不魔改硬件**的前提下，亲手在官方开源单核 **Google CoralNPU**（`RV32IMF_Zve32f + Zvt`，8 KiB ITCM / 32 KiB DTCM）上完整实现一个可编译、可验证、可扩展的 Triton 后端。
- **三个仓库各司其职（初学者务必分清）**：
  1. **本教程文档（`docs/codex/triton-coral/tutorials/`）**：设计原理、逐节改动说明与可复制代码；
  2. **你的动手实践仓（`triton-coral`）**：你真正敲代码、改 C++ Pass、跑 `coral-rvv-sim` RTL 的工作区；
  3. **独立参考与校验套件（`examples/`）**：零修改即可自检的宿主/LLVM 24/RVV/Zvt/RTL 参考实现，用来对账而非直接照搬成唯一主线。
- **两条清晰的学习路径**：
  - **主线（第 1–9 章 · 官方单核）**：从后端骨架、标量、Block/Mask、JIT、结构化 `tts`/`linalg`、RVV 向量（以官方 `01-vector-add.py` 收官）、Zvt 矩阵到单核算子覆盖与工业级优化（第 9 章），学完即可完整收口官方单核 CoralNPU；
  - **可选实验篇（第 10–12 章 · 魔改多核与片外分层存储）**：仅在你想探索 HBF/3D DRAM 显式 DMA（`coral_mem`）和 4 核物理集群调度（`coral_rt`）时按需推进。


> **完成度快照（2026-12-23 · 单核正式版 v1.0）**：完整后端已推送至 `Learn-Compiler/triton` 分支 **`coral-tutorial-v1 @ a340cda660`**（支持**零环境变量**直接用 `.venv/bin/python` 跑 `torch.Tensor` + `kernel[grid](...)`、官方教程 `01–08` Live RTL、单算子 FlagGems `9/9`），默认启用 **`CORAL_PIPELINE=auto`**（可结构化 1D 仿射核自动走 `structured` + `CoralMidEndSliceFusionPass`，官方 `01-vector-add` 实测 `439 → 199` cycles / **`9.39×` vs 标量**，`FlagGems relu` `478 → 180` cycles，其余算子零噪音自动回退 `direct`）；上游 FlagGems 达 **`174 / 231`（75.3%）+ 3 row kernel**，Zvt 代码生成已对齐官方 `zvt.c`（`10,600 B` ELF 零警告）。最短上手见 **[30 分钟快速跑通与 v1.0 能力边界表](tutorials/QUICKSTART-30MIN.md)**。
>
> `examples/` 的主机自检与 ch04–ch10 参考套件现在就能跑，不依赖 Coral 硬件（实测 44 个 unittest、ch04 11 项、ch05 7 项、ch06 22 项、ch07 方言编译、ch08 19 项、ch09 RVV/Roofline 与 12 Pass、ch10 68 项全部通过）。第 3 章起的阶段门禁（G2–G10）需要真实执行适配器与 Coral 设备/RTL；教程提供 [adapter_stub.py](examples/adapter_stub.py) 验证调用链，但它不会让门禁通过。环境从零搭建见 [环境搭建与验收清单](setup.md)。
>
> **关于阶段代号与实现形态**：
> - **阶段号对照**：为优先在单核上收口全部 Triton 可移植语义，第 7–11 章调整了学习与实施顺序，但沿用 `run_stage.py --stage` 中已固定的阶段编号：`第 7 章 = S8`、`第 8 章 = S9`、`第 9 章 = 官方单核工业优化收官`、`第 10 章 = S7（实验）`、`第 11 章 = S6（实验）`、`第 12 章 = S10（实验）`。
> - **主线实现与参考原型**：第 1–3 章直接给出可编译的 `triton-coral` 工程主线修改步骤（6.4 直接复用主线验证官方 FP32 `01-vector-add.py` 的标量基线与 RVV `vfadd.vv` 版本）；第 2.6–5 章的正式后端裸机 ELF 统一运行在 Coral 单核 Verilator RTL（`coral-rvv-sim`），无需 Linux/QEMU 双套启动脚本（仅第 6 / 8 章独立 C 叶函数参考基准在宿主侧可选借用 `qemu-riscv32` 快速验数值）；`examples/ch04`（Python 受限 TTIR→C 原型）与 `examples/ch06–ch10`（独立 C/RVV/Zvt 与 DMA 原型）用于提前校验 ABI、指令、数值与 DMA 计划，正式门禁仍以主线 MLIR 流水线与设备适配器为准。

---

## 新手 5 分钟快速开始（先选你的目标路径）

| 你的目标 | 建议怎么做 | 第一步打开哪里 |
| --- | --- | --- |
| **只想先体验、5 分钟跑通宿主与参考验证**（零编译等待） | 直接运行下方 `verify_all_standalone.py --host-only`，验证全书 80 篇文档、44 项单测与 Roofline 剪枝 | 见下方 [一键全书参考实现验证](#全书目录导航) |
| **面向官方单核 CoralNPU 从零动手写完整后端**（最推荐） | 先按环境清单切到干净基线 `4f045a9d77` 建练习分支，顺序完成 **第 0 章 → 第 1–9 章** 即可 100% 闭环 | [环境搭建与验收清单](setup.md) → [0.1 节](tutorials/ch00-triton-ir/01-triton-ir-basics.md) |
| **顺便探索自定义魔改多核 / HBF 分层 DMA 实验** | 完成第 1–9 章官方单核后，再按需推进可选实验篇 **第 10–12 章** | [第 10 章导读](tutorials/ch10-single-core-memory/README.md) |

> **初学者常备工具箱**：[环境搭建与验收清单](setup.md) · [调试实战速查手册（MLIR/ELF/RTL Top-10 排障）](debugging.md) · [全书术语与缩写速查表](glossary.md) · [真实执行适配器协议 v2](adapter-protocol.md)


---

## 全书目录导航

全书清晰划分为**两大阶段**，优先 100% 吃透**官方开源单核 CoralNPU**，魔改多核与片外分层作为独立实验篇后置：
- **第一阶段（主线 · 第 1–9 章 · 官方单核 CoralNPU 完整编译器与工业级深度优化）**：始终面向官方单核 CoralNPU（core0 顺序执行多 program Grid，无需魔改硬件），覆盖骨架、标量、Block/Mask、JIT、TTS/Linalg 结构化编译、RVV 向量、Zvt 矩阵、单核语义全覆盖与 FlagGems/PyTorch 适配；在第 5–8 章落地 8 大单核 MLIR 优化 Pass，并在 **[第 9 章](tutorials/ch09-industrial-opt-patterns/README.md)**（全量无删减代码）引入 FlagTree/SpacemiT 与 Triton-Ascend 生产管线避坑、RVV 向量累加/LMUL、Zvt `mmt4d`、DTCM 压峰与静态 Roofline 代价模型，形成官方单核的完整生产级闭环。
- **第二阶段（可选实验篇 · 最后 3 章：第 10–12 章 · 魔改多核与片外分层存储扩展）**：面向自定义魔改硬件实验（HBF/3D DRAM/共享 SRAM 显式 DMA + PicoRV32 控制核 + 4 核集群）。第 10 章验证单核多级存储与显式 DMA（`coral_mem`），第 11 章扩展到共享 SRAM 物理多核调度（`coral_rt`），第 12 章合龙多核分层双缓冲与硬件剖析。如果只面向官方单核 CoralNPU，学完第 1–9 章即可收口！环境初始化见 [环境搭建与验收清单](setup.md)，首条命令见 [第一次运行](#第一次运行)，架构与方言选型见 [核心设计与分层理念](#核心设计与分层理念)。

> **一键全书参考实现验证（不改动你的 `triton-coral` 动手实践仓库）**：
> ```bash
> # 仅宿主自检（零外部工具链依赖，CI 同步执行）：
> python3 -B docs/codex/triton-coral/examples/verify_all_standalone.py --host-only
>
> # 完整自检（含锁定 LLVM 24 SDK、qemu-riscv32 实测 libcoral_math.a Softmax/GELU/LayerNorm/RoPE、
> # RVV 1.0 反汇编、Coral/CoralMem/CoralRT 三大方言、12 个 MLIR 优化 Pass + FileCheck、Ch09 RVV 归约与可选 --rtl-sim auto 真 RTL 烟雾测试）：
> python3 -B docs/codex/triton-coral/examples/verify_all_standalone.py
> ```

### [第 0 章：前置知识全景与学习路线](tutorials/ch00-triton-ir/README.md)（导读与基础）
- [0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](tutorials/ch00-triton-ir/01-triton-ir-basics.md)
- [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](tutorials/ch00-triton-ir/02-mlir-tablegen-and-passes.md)
- [0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)
- [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](tutorials/ch00-triton-ir/04-riscv-rv32-abi-elf.md)
- [0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](tutorials/ch00-triton-ir/05-rvv-zvt-and-numerics.md)
- [0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](tutorials/ch00-triton-ir/06-coral-memory-dma-multicore.md)
- [0.7 节：Triton 常用算子降级全景与 MLIR C++ Pass API 速查](tutorials/ch00-triton-ir/07-api-lowering-cheatsheet.md)
- [0.8 节：ABI、调用约定、栈帧与跨端参数帧基础概念](tutorials/ch00-triton-ir/08-abi-stack-frame-basics.md)

### 第 1–9 章的产物如何衔接

| 学完 | 手上应有的产物 | 下一章怎样使用 |
| --- | --- | --- |
| 1 | 能发现 `coral` 后端，能生成 TTIR，知道 RV32 参数帧的字段偏移。 | 第 2 章以 TTIR 作为标量 lowering 的输入。 |
| 2 | Coral 标量 LLVM IR、静态 RV32 ELF 和 2.6 的单核数值验证。 | 第 3 章复用标量运算和 guarded load/store。 |
| 3 | 一维 Block、掩码、隐藏 ABI 上下文，以及 core0 顺序执行的 Grid。 | 第 4 章把同一个 ELF 和 Grid 语义接到标准 Triton JIT。 |
| 4 | 同步 core0 launcher、参数编解码和带目标身份的 JIT 缓存。 | 第 5 章增加编译端的 IR 阶段，宿主调用仍使用已有 ABI。 |
| 5 | `structured` 保留 Linalg 运算，`bufferized` 带 MemRef 布局；标准下降流生成 RV32 对象。 | 第 6–7 章在运算展开前分别接向量与矩阵转换。 |
| 6 | 一维归约和扫描的 RVV 指令及跨 VLEN 的数值检查。 | 第 7 章复用已有向量基线，分别校验向量和矩阵状态。 |
| 7 | 单核 dot 的形状/类型契约、内部 MemRef 设备调用和 Zvt ELF。 | 第 8 章补足数学函数与 FP16 等工作负载，运行单核累计用例。 |
| 8 | 固定版本的单核用例清单、支持边界和 G9 验收结果。 | 第 9 章补齐工业级中端规整、RVV/Zvt 深度优化与静态 Roofline 调优，收口官方单核。 |
| 9 | 12 个 MLIR C++ Pass、RVV 归约汇编门禁与静态 Roofline 剪枝验证。 | 官方单核完整收官；第 10–12 章为可选的魔改分层与多核实验篇。 |
| 10 | core0 的串行 DMA 计划、Coral ELF、写回及失败恢复证据（实验篇）。 | 第 11 章才开始物理核分派。 |

示例的参考运行用于比较 IR、ABI、指令和数值。正式阶段通过条件以同一份主线编译产物的设备验证为准。

### [第 1 章：验证 Triton 后端发现与 C++ 插件骨架](tutorials/ch01-skeleton/README.md)（阶段 S0）
- [1.1 节：从零接入 Triton Coral 后端骨架](tutorials/ch01-skeleton/01-toolchain-discovery.md) `[已验证]`
- [1.2 节：Coral RV32 v2 参数帧与设备入口](tutorials/ch01-skeleton/02-abi-contract.md) `[已验证]`
- [1.3 节：让正式 Coral 前端生成整数加法 TTIR](tutorials/ch01-skeleton/03-frontend-options.md) `[本地已验证]`

### [第 2 章：完整标量语法降级与单核 ELF 执行闭环](tutorials/ch02-scalar-single-core/README.md)（阶段 S1）
- [2.1 节：空 Kernel 的 LLVM 降级 Pass 与流水线接入](tutorials/ch02-scalar-single-core/01-empty-kernel-pass.md) `[已验证]`
- [2.2 节：标量访存：无掩码 i32 load/store 转换](tutorials/ch02-scalar-single-core/02-scalar-load-store.md) `[已验证]`
- [2.3 节：标量算术：constexpr 常量与 i32 整数加法](tutorials/ch02-scalar-single-core/03-scalar-arithmetic.md) `[已验证]`
- [2.4 节：多类型标量访存、掩码与 SCF 控制流](tutorials/ch02-scalar-single-core/04-full-scalar-and-scf.md) `[已验证]`
- [2.5 节：裸机入口包装、ABI v2 绑定与静态 RV32 ELF](tutorials/ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) `[已验证]`
- [2.6 节：验收 2.5 的 ABI v2 ELF（Coral RTL 仿真）](tutorials/ch02-scalar-single-core/06-single-core-execution.md) `[已验证]`

### [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](tutorials/ch03-block-mask/README.md)（阶段 S2）
- [3.0 节：在 core0 接通运行时参数与逻辑坐标](tutorials/ch03-block-mask/00-abi-v2-program-context.md) `[已验证]`
- [3.1 节：将规则 block、算术与选择降低成有界循环](tutorials/ch03-block-mask/01-vector-add-loop.md) `[已验证]`
- [3.2 节：Mask 防越界、逻辑 Grid 边界与 Coral RTL 验收（G2 收口）](tutorials/ch03-block-mask/02-mask-grid-and-boundary.md) `[已验证]`

### [第 4 章：JIT 运行时与动态特化](tutorials/ch04-jit-runtime/README.md)（阶段 S3）
- [4.1 节：接通 Coral driver 与 launcher 的真实分派](tutorials/ch04-jit-runtime/01-driver-dispatch.md) `[已验证]`
- [4.2 节：实现 buffer 生命周期和 v3 六运行参数](tutorials/ch04-jit-runtime/02-buffer-lifecycle-v3-abi.md) `[已验证]`
- [4.3 节：实现可复现的 JIT 特化和缓存](tutorials/ch04-jit-runtime/03-jit-cache.md) `[已验证]`
- [4.4 节：用标准 JIT 验收单核基础能力](tutorials/ch04-jit-runtime/04-jit-acceptance.md) `[已验证]`

### [第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](tutorials/ch05-structured-tts/README.md)（阶段 S4）
- [5.1 节：实现完整 6-Op tts 结构化方言（对标 triton-shared）](tutorials/ch05-structured-tts/01-tts-subset.md) `[已验证]`
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](tutorials/ch05-structured-tts/02-stride-layout.md) `[待工程落地]`
- [5.3 节：让循环状态与运行时分支保持源语义](tutorials/ch05-structured-tts/03-loop-dynamic-branch.md) `[待工程落地]`
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](tutorials/ch05-structured-tts/04-linalg-tensor.md) `[待工程落地]`
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](tutorials/ch05-structured-tts/05-bufferization-llvm.md) `[已验证]`
- [5.6 节：接通结构化编译与 core0 验收](tutorials/ch05-structured-tts/06-converge-structured.md) `[已验证]`

### [第 6 章：向量归约、前缀扫描与 RVV 指令生成](tutorials/ch06-vector-rvv/README.md)（阶段 S5）
- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) `[待工程落地]`
- [6.2 节：实现 sum/max、并列 argmax 与整数扫描](tutorials/ch06-vector-rvv/02-reduce-scan.md) `[待工程落地]`
- [6.3 节：把设备指令证据与硬件支持矩阵纳入累计验收](tutorials/ch06-vector-rvv/03-rvv-instructions.md) `[待工程落地]`
- [6.4 节：用 RVV 跑通 Triton 官方 `01-vector-add.py`（端到端收官）](tutorials/ch06-vector-rvv/04-official-vector-add-rvv.md) `[已验证]`

### [第 7 章：单核矩阵语义与 Zvt](tutorials/ch07-matrix-zvt/README.md)（阶段 S8）
- [7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）](tutorials/ch07-matrix-zvt/00-zvt-basics.md) `[已验证]`
- [7.1 节：提供 Coral 真实 dot 形状和类型契约](tutorials/ch07-matrix-zvt/01-dot-contract.md) `[已验证]`
- [7.2 节：实现 `coral` 目标计算方言与可验证的 `coral.tile_mma`](tutorials/ch07-matrix-zvt/02-tile-representation.md) `[已验证]`
- [7.3 节：按固定 SDK 生成可执行的 Zvt 指令](tutorials/ch07-matrix-zvt/03-zvt-instruction-gen.md) `[已验证]`
- [7.4 节：验收 core0 矩阵、尾块与指令状态](tutorials/ch07-matrix-zvt/04-single-core-matrix.md) `[待工程落地]`

### [第 8 章：补齐单核语法与累计验收](tutorials/ch08-single-core-coverage/README.md)（阶段 S9）
- [8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子](tutorials/ch08-single-core-coverage/01-type-op-extension.md) `[已验证]`
- [8.2 节：单核累计验收与官方教程盘点](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md) `[待工程落地]`
  - [8.2a 节：ABI v4 变长参数表、FlagGems 适配与 ITCM 实测预算](tutorials/ch08-single-core-coverage/02a-abi-v4-and-flaggems.md) `[已验证]`
- [8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](tutorials/ch08-single-core-coverage/03-softmax-dropout-layernorm.md) `[已验证]`
- [8.4 节：补齐 FP16 点积与官方矩阵工作负载](tutorials/ch08-single-core-coverage/04-fp16-dot-and-attention.md) `[待工程落地]`
- [8.5 节：单核编译器进阶优化总览与实测门禁](tutorials/ch08-single-core-coverage/05-single-core-optimizations.md) `[已验证]`
  - [8.5a 节：融合 / Tiling / 内存复用（Pass 1–3）](tutorials/ch08-single-core-coverage/05a-opt-fusion-tiling-memory.md) · [8.5b 节：Layout / 流水 / 循环交换（Pass 4–6）](tutorials/ch08-single-core-coverage/05b-opt-layout-pipelining-interchange.md) · [8.5c 节：IR 入口内联 / QDQ（Pass 7–8）](tutorials/ch08-single-core-coverage/05c-opt-entry-and-qdq.md)

### [第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](tutorials/ch09-industrial-opt-patterns/README.md)（官方单核深度优化收官 · 对标 FlagTree & Triton-Ascend）
- [9.1 节：生产级 Triton→Linalg 中端避坑与规整 Pass](tutorials/ch09-industrial-opt-patterns/01-production-pipeline-and-loop-opt.md) `[本地已验证]`
- [9.2 节：RVV 向量与 Zvt 矩阵深度代码生成优化](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) `[本地已验证]`
- [9.3 节：片上 DTCM 压峰、`AutoBlockify` 持久化核与自动 Ping-Pong 双缓冲](tutorials/ch09-industrial-opt-patterns/03-npu-dtcm-blockify-multibuffer.md) `[本地已验证]`
- [9.4 节：静态 Roofline 代价模型、自动调优剪枝与手写微核逃生舱](tutorials/ch09-industrial-opt-patterns/04-roofline-costmodel-and-escape-hatch.md) `[本地已验证]`

---

> **第二阶段（可选实验篇 · 最后 3 章）：自定义魔改片外分层存储与物理多核扩展（若只面向官方单核 CoralNPU 开发，完成第 1–9 章即已完整闭环）**

### [第 10 章：单核多级存储与显式 DMA（coral_mem）](tutorials/ch10-single-core-memory/README.md)（实验 · 阶段 S7）
- [10.1 节：定义存储区域、权限、owner 及容量](tutorials/ch10-single-core-memory/01-region-resource-model.md) `[待工程落地]`
- [10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](tutorials/ch10-single-core-memory/02-tile-dma-range.md) `[待工程落地]`
- [10.3 节：把 copy、launch、wait 和回写串成有序计划](tutorials/ch10-single-core-memory/03-dma-ordering-visibility.md) `[待工程落地]`
- [10.4 节：先让一核完整搬入、计算并写回](tutorials/ch10-single-core-memory/04-single-core-tiered.md) `[待工程落地]`

### [第 11 章：共享 SRAM 上的多核调度（coral_rt）](tutorials/ch11-multicore-rt/README.md)（实验 · 阶段 S6）
- [11.1 节：参数化核数及有效核掩码](tutorials/ch11-multicore-rt/01-core-mask.md) `[待工程落地]`
- [11.2 节：定义可验证的 coral_rt 启动与依赖计划](tutorials/ch11-multicore-rt/02-coral-rt-dialect.md) `[待工程落地]`
- [11.3 节：接通有界队列、核内隔离及回收](tutorials/ch11-multicore-rt/03-bounded-queue-isolation.md) `[待工程落地]`
- [11.4 节：验证多核调度保持 Triton program 语义](tutorials/ch11-multicore-rt/04-multicore-semantics.md) `[待工程落地]`

### [第 12 章：多核分层与执行优化](tutorials/ch12-multicore-memory/README.md)（实验 · 阶段 S10）
- [12.1 节：验证多核分层执行与恢复](tutorials/ch12-multicore-memory/01-multicore-recovery.md) `[待工程落地]`
- [12.2 节：建立可解释的单缓冲性能基线](tutorials/ch12-multicore-memory/02-profiling-baseline.md) `[待工程落地]`
- [12.3 节：证明跨核搬运和计算有实际重叠](tutorials/ch12-multicore-memory/03-double-buffering-overlap.md) `[待工程落地]`

---

## 第一次运行

首次使用先按 [环境搭建与验收清单](setup.md) 准备 `$CORAL_WORKSPACE`（默认 `$HOME/work/coral`）下的三个仓库、LLVM 24 工具链与 Python venv。下面的命令假设环境已经就绪，在 Linux 上进入文档仓库顶层执行。

```bash
export CORAL_TUTORIAL="$PWD/docs/codex/triton-coral/examples"
export CORAL_WORKSPACE="${CORAL_WORKSPACE:-$HOME/work/coral}"
export CORAL_REPO="$CORAL_WORKSPACE/triton-coral"
export CORAL_PYTHON="$CORAL_REPO/.venv/bin/python"
export TRITON_BACKENDS_IN_TREE=1
export CORAL_LLVM_ROOT="${CORAL_LLVM_ROOT:-$CORAL_WORKSPACE/coralnpu-compiler/out/llvm-zvt/install}"
export CORAL_LLVM_BUILD="$CORAL_LLVM_ROOT"
export CORAL_TRITON_OPT="${CORAL_BUILD_DIR:-$CORAL_REPO/build/coral-llvm24}/bin/triton-opt"
export CORAL_FILECHECK="$CORAL_LLVM_BUILD/bin/FileCheck"
export CORAL_TEST_OUT="$(mktemp -d /tmp/coral-tutorial-XXXXXX)"

"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py -q
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S0 --case S0.frontend --output "$CORAL_TEST_OUT/s0"
cat "$CORAL_TEST_OUT/s0/S0.frontend.0.ttir"
```

前端应打印 `FRONTEND ONLY (coral): 1 TTIR specializations verified.`。打开 TTIR，确认入口是 `@scalar_copy`，函数体是加载、写回、返回。`frontend.json` 记录目标、选项来源和生成的文件。

| 看到什么 | 此时能确认什么 |
| --- | --- |
| 主机自检 `OK` | 独立参考、ABI 打包和证据校验器通过自检。 |
| `FRONTEND ONLY` | 从源程序生成并验证了 TTIR。默认使用教程选项。 |
| `PREPARED` | 已经写出 `request.json`，可以读参数或交给适配器。 |
| `PASS … [frontend]` 或 `[ir]` | 已验证适配器返回的指定编译检查点。 |
| `PASS … [aot]` 或 `[jit]` | 正例有真实 RTL/设备证据且结果正确。诊断用例的 PASS 表示预期错误被观察到。 |

---

## 第 1 到 10 章源码与运行入口

先打开对应小课查看要改的文件、插入点和注释，再用表中的命令验证这一步。第 1–2 章按正文修改自己的 `triton-coral` checkout。第 3–10 章的独立实验可从 `examples` 中运行，适合对照正式实现的 IR、指令和结果。它们各自保存产物，设备门禁仍按章节执行。

| 章 | 实现源码 | 最短入口和可以确认的结果 |
| --- | --- | --- |
| 1 | [后端发现与 C++ 插件](tutorials/ch01-skeleton/01-toolchain-discovery.md)、[ABI 结构](tutorials/ch01-skeleton/02-abi-contract.md)、[CoralOptions](tutorials/ch01-skeleton/03-frontend-options.md) | 1.1 检查加载与重建，1.3 从 Triton 生成 TTIR。 |
| 2 | [原生 pass](tutorials/ch02-scalar-single-core/01-empty-kernel-pass.md)、[标量访存与控制流](tutorials/ch02-scalar-single-core/04-full-scalar-and-scf.md)、[入口与 ELF](tutorials/ch02-scalar-single-core/05-runtime-wrapper-and-elf.md)、[仿真闭环](tutorials/ch02-scalar-single-core/06-single-core-execution.md) | 2.1–2.4 打通代表性标量用例的 LLVM IR，2.5 出静态 RV32 ELF，2.6 用 `coral-rtl-sim` 闭环验证。 |
| 3 | [ABI 坐标与 entry_codegen](tutorials/ch03-block-mask/00-abi-v2-program-context.md)、[完整 C++ BlockLowering](examples/ch03/BlockLowering.cpp)、[RTL 验收与边界](tutorials/ch03-block-mask/02-mask-grid-and-boundary.md) | 3.0–3.1 一次写完 C++ Pass 出裸机 ELF，3.2 复用 `rtl_transport.py` 在真实 Coral RTL 上验完 Mask、1D/3D Grid 与正负边界。 |
| 4 | [完整 JIT compiler/driver/ABI 源码](examples/ch04/driver.py)（另含 [compiler.py](examples/ch04/compiler.py)、[run.py](examples/ch04/run.py)） | [4.4](tutorials/ch04-jit-runtime/04-jit-acceptance.md#2-本节验收覆盖矩阵) 用标准 `kernel[grid]` 回读，验证 v3 和缓存。 |
| 5 | [真实 TTIR 的 stride 转换](examples/ch05/strided_lowering.py)、[C++ 构造器](examples/ch05/StructuredBuilders.cpp)、[标准 pass](examples/ch05/StandardPipeline.cpp)、[MemRef ABI wrapper](examples/ch05/strided_entry.c) | [5.6](tutorials/ch05-structured-tts/06-converge-structured.md#4-运行完整参考测试) 从 Triton 生成 IR，回读 RV32 二维输出。 |
| 6 | [RVV 归约和扫描 C 实现](examples/ch06/collectives.c)、[runner](examples/ch06/run.py) | [6.3](tutorials/ch06-vector-rvv/03-rvv-instructions.md#2-编译运行并检查指令) 核对两个 VLEN 与反汇编。 |
| 7 | [dot 契约](examples/ch07/dot_contract.py)、[coral 方言与 Lowering](examples/ch07/Coral.td)、[Zvt 微内核](examples/ch07/matmul.c)、[方言自检](examples/ch07/check_coral_dialect.py) | [7.2](tutorials/ch07-matrix-zvt/02-tile-representation.md) 编译校验 `coral.tile_mma`，[7.4](tutorials/ch07-matrix-zvt/04-single-core-matrix.md#3-运行参考代码与设备验收) 生成 Zvt ELF 并核对两组矩阵。 |
| 8 | [扩展算子 C 实现](examples/ch08/extended.c)、[runner](examples/ch08/run.py)、[G9 设备汇总](examples/run_stage.py) | [8.1](tutorials/ch08-single-core-coverage/01-type-op-extension.md#运行扩展算子的参考源码) RV32/QEMU 回读 19 项。8.2 用实际设备报告跟踪完整单核覆盖。 |
| 9 | [工业优化 Pass](examples/ch08/passes/CoralAscendOptPasses.cpp)、[RVV 归约基准](examples/ch09/rvv_vec_acc_bench.c)、[Roofline 模型](examples/ch08/coral_costmodel.py) | [9.2](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) 实测 RVV 动态指令 −80.8%；[9.4](tutorials/ch09-industrial-opt-patterns/04-roofline-costmodel-and-escape-hatch.md) 剪枝 10→2 组 Zvt 配置。 |
| 10 | [DMA 计划](examples/ch10/plan.py)、[Coral ELF 生成器](examples/ch10/images.py) | [10.4](tutorials/ch10-single-core-memory/04-single-core-tiered.md#2-生成计划与-coral-elf) 生成 Coral ELF 和 68 项串行计划。硬件 DMA 用 G7 验收（实验篇）。 |

---

## 第 6 到 10 章参考测试

从教程仓库根目录运行。示例用锁定的 LLVM 24 SDK 和 Triton venv。第 7 章要求芯片仓库中有 `f9ab975c`。第 6 章需要支持 RVV 1.0 的 QEMU，第 8 章可以用普通 `qemu-riscv32`。

```bash
cd "${CORAL_DOCS:-$PWD}"
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
py="$workspace/triton-coral/.venv/bin/python"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
examples="$PWD/docs/codex/triton-coral/examples"
out=$(mktemp -d /tmp/coral-chapters-XXXXXX)
qemu_rvv=qemu-riscv32
```

如果 WSL 当前使用 QEMU 6.2，可把已验证的 QEMU 7.2 静态版本放进临时目录，或直接把 `qemu_rvv` 指向已有的 RVV 1.0 可执行文件。 [已验证版本的发布页](https://github.com/multiarch/qemu-user-static/releases/tag/v7.2.0-1)

```bash
qemu_rvv="$out/qemu-riscv32-static"
curl -fL https://github.com/multiarch/qemu-user-static/releases/download/v7.2.0-1/qemu-riscv32-static \
  -o "$qemu_rvv"
chmod +x "$qemu_rvv"
```

```bash
"$py" -B "$examples/ch06/run.py" --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
"$py" -B "$examples/ch07/run.py" --sdk "$sdk" --coralnpu "$workspace/coralnpu" --out "$out"
"$py" -B "$examples/ch08/run.py" --sdk "$sdk" --out "$out"
"$py" -B "$examples/ch09/check_ch09_rvv.py" --sdk "$sdk"
"$py" -B "$examples/ch10/run.py" --sdk "$sdk" --out "$out"
```

| 章节 | 预期与证据 | 对应设备验收 |
| --- | --- | --- |
| ch06 | 22 项通过。同一份 RVV 参考 ELF 在两种 VLEN 的 QEMU 上执行，保存反汇编与 TTIR。 | G5 检查正式 lowering 和真机/RTL 指令轨迹。 |
| ch07 | 2 组矩阵通过宿主打包、尾块与数值核对。生成含实际 Zvt opcode 的 ELF，静态栈合计须小于等于 4096 B。 | G8 检查真实 Zvt 数值及同会话 RVV/Zvt/RVV 切换。 |
| ch08 | 19 项通过。QEMU 数值参考涵盖 FP32、索引、排序和新增形状、扫描、直方图、descriptor、CAS 及非法输入。 | G9 需要正式编译器、AOT/JIT 与全量覆盖表。 |
| ch09 | `check_ch09_rvv.py` + `coral_costmodel.py` + 4 个新增 MLIR C++ Pass（LLVM 24 `-Werror` 零警告）。 | 官方单核工业级 RVV/Zvt 优化与静态 Roofline 剪枝。 |
| ch10 | 用 68 项 core0 串行任务核对数值和故障恢复，并从 Triton 输入生成 `block-add.elf`。 | G7 验证单核物理 DMA、回写及故障恢复（实验篇）。 |

每个脚本打印临时产物目录和测试结论。`summary.json` 标记本次验证环境。生成 ELF 后可以核对目标指令；确认一个语法项可用，还要用同一份编译产物完成设备执行和独立数值对照。

检查官方教程兼容性时，先使用 [ch08 的逐文件覆盖表与测试](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md#5-用官方-pythontutorials-交叉检查)。它分别记录源码能否生成 TTIR、CPU 参考结果和正式 Coral 编译的缺口。

## 第 7 到 12 章的实现代码

后续章节各有可独立构建的子任务。先完成第 2 章的首个端到端，再将这些实现接进当前后端，不提前引入矩阵、DMA 或多核依赖。

| 章节 | 代码入口 | 独立验证 |
| --- | --- | --- |
| 7–8 | [点积转换、MemRef 调用与底层叶函数](tutorials/ch07-matrix-zvt/04-single-core-matrix.md) | 源码生成 TTIR，原生 C++ 编译检查，真实 RV32 ELF 链接，宿主数值参考 |
| 9 | [FlagTree/Ascend 工业优化与 RVV/Zvt 深度优化](tutorials/ch09-industrial-opt-patterns/README.md) | 4 个 MLIR C++ Pass（`-Werror`）、RV32V 汇编门禁与静态 Roofline 模型 |
| 11 | [控制方言与队列计划转换](tutorials/ch11-multicore-rt/02-coral-rt-dialect.md) | TableGen、C++ 对象与 IR verifier（实验篇） |
| 11–12 | [有界队列、双槽与控制固件](tutorials/ch12-multicore-memory/03-double-buffering-overlap.md) | 真实队列源文件的宿主测试，以及单槽/双槽 RV32 固件链接（实验篇） |

## 官方单核收官（第 9 章）与实验多核（第 10–12 章）交付边界

这条路线先完成官方单核全量语法与工业级 RVV/Zvt 深度优化（第 1–9 章），再将魔改单核多级存储与物理多核（第 10–12 章）作为独立实验篇按需推进。第 6–10 章的参考程序可以验证代表算子的 IR、指令、数值与 DMA 计划。

| 阶段 | 要做的事 | 验收 |
| --- | --- | --- |
| 第 8 章，G9 | 接通正式编译、ELF 装载、ABI、设备 buffer 和标准 JIT。在 core0 补齐固定版本的可移植类型、形状、访存、矩阵、原子与核内同步。 | 逐 API 对齐上游回归。标准 Triton 源码经过正式流水线执行，留下 IR、ELF、设备轨迹和读回证据。 |
| 第 9 章（官方单核收官） | 落齐工业 NPU 中端避坑 Pass、RVV 向量累加/LMUL、Zvt 4D `mmt4d`、DTCM 压峰与静态 Roofline 剪枝。 | 全部 12 个 C++ Pass 零警告编译、RV32V 动态指令 −80.8%、Roofline 10→2 剪枝通过。 |
| 第 10 章，G7（实验篇） | 在 core0 验证 HBF、3D DRAM 与 DTCM 之间的搬运。复用 G9 已验证的 kernel。 | 核对 DMA 生产者可见完成、数据版本、尾部、边界与失败恢复。 |
| 第 11–12 章，G6/G10（实验篇） | 将已验证的逻辑 Grid 和 kernel 扩展到物理多核，再做多核分层和重叠。 | 核对 1/2/4 核结果、隔离、跨核事件与恢复。若启用跨核原子或协作进展，分别验证对应的竞争和作用域。 |

应用框架接入与发布可在主线完成后展开。固定工具链和目标配置，分别验收安装、缓存、框架接口与性能基线。

## 核心设计与分层理念

### 1. 硬件目标与约束
Coral NPU 是一款面向边缘 AI 计算的高效能 RISC-V 协处理器：
- **核心架构**：RV32IMF_Zve32x，单核 Warp Size = 1（无 GPU 隐式 SIMT Warp 掩码）。
- **专用扩展**：Coral Zvt 矩阵乘加速部件（支持 16×16 等矩阵分块计算）。
- **分层内存**：
  - **ITCM（指令紧耦合内存）**：8 KiB（基址 `0x00000000`）。考虑取指预取边界，链接脚本通过 `FILL(0x13000000)` 与 `. = ALIGN(256);` 用小端 RV32 `nop`（指令编码 `0x00000013`，LLD/GNU ld 的 `FILL` 按大端字节序解释为 `0x13000000`）将 `.text` 对齐到 256 字节边界（若具体 RTL 要求末条指令后**强制保留** 256 字节安全垫，需先 `. += 256;` 再对齐）。
  - **DTCM（数据紧耦合内存）**：32 KiB（基址 `0x00010000`）。`0x00010000~0x000100FF` 为 256 字节参数预留区，`0x00010100` 起为数据区，顶部 `0x00018000` 为 16 字节对齐的栈顶。
  - **共享 SRAM / 3D DRAM / HBF**：更大容量的外部或片上存储，通过显式 DMA 搬运。

#### 同一套 RISC-V ISA 下，Coral 单核与通用 CPU 的差别

ISA 规定软件可见的指令语义。假设 CPU 与 Coral 支持完全相同的扩展及语义，包括比较时涉及的定制指令，并采用相容的初始状态、ABI 和访存映射，那么同一段 kernel 指令应得到同一结果。同样的 ISA 仍允许不同的执行宽度、流水线、带宽和能耗。同一 ELF 能否直接加载还取决于入口、链接布局、运行模式和启动约定。 [RISC-V ISA 与执行环境](https://docs.riscv.org/reference/isa/v20250508/unpriv/intro.html)

| 看哪一层 | 通用 RISC-V CPU 的常见做法 | 此教程的 Coral 单核 |
| --- | --- | --- |
| 计算 | 资源为通用指令流和多种任务平衡，可实现相同标量、向量或定制指令。 | 标量执行地址、控制和小运算，RVV 执行向量计算，Zvt 执行所选配置支持的矩阵指令。 |
| 存储 | 应用常经地址转换和缓存访问内存，也可使用片上暂存和 DMA。 | kernel 链接到 ITCM/DTCM；本项目的运行时显式管理工作区、共享内存和分层 DMA。 |
| 启动 | 常由进程/线程及 OS ABI 运行。 | [2.5](tutorials/ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 用裸机入口和版本化参数帧。Triton kernel 的标量算术、访存和分支都在 Coral 计算核执行。 |

Google 公开的 Coral 架构包含标量、向量和矩阵组件。多核控制及分层存储按本项目的模型和分支配置验证。 [Coral NPU 数据手册](https://developers.google.com/coral/guides/hardware/datasheet)

编译器第一个目标是同一计算核上的正确性。`fadd.s` 可以在两种兼容实现上给出相同结果，指令测试只能证明标量 FP32 这条路径。Triton 的逻辑 `BLOCK` 由 kernel 定义，RVV 实际每轮 `vl` 由目标硬件和长度决定，Zvt tile 还要单独核对 dtype、布局和状态。QEMU 验证标准 RV32 指令及实验 ABI；真实 Coral 用例核对 ITCM 装载、状态、向量/矩阵指令执行和搬运完成。

### 2. TTS 的归属与 Coral 方言的使用位置

`tts` 是 **Triton Ascend** 在 Triton 转换侧定义的 `TritonStructured`。ch05 用它说明结构化指针状态怎样交给 SCF，计算仍用 Linalg/Tensor 表达。AscendNPU-IR 的架构文档将 HFusion、HIVM、HACC、Annotation 和 Scope 列为自研方言。 [TTS 源码定义](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/include/Dialect/TritonStructured/IR/TritonStructuredDialect.td) · [AscendNPU-IR 架构](https://github.com/Ascend/AscendNPU-IR/blob/master/docs/source/zh_cn/introduction/architecture.md)

| 方言 | 首次出现 | IR 表达的内容 |
| --- | --- | --- |
| `tts`（移植） | [5.1 结构化指针状态](tutorials/ch05-structured-tts/01-tts-subset.md) | 在 Triton 转换中暂存跨迭代的指针状态，以 `tts` 独立注册。 |
| `coral` | [7.2 单核矩阵 tile](tutorials/ch07-matrix-zvt/02-tile-representation.md) | 核内 `tile_mma` 的形状、类型、累加与 Zvt lowering 所需状态。 |
| `coral_mem` | [10.3 单核分层搬运](tutorials/ch10-single-core-memory/03-dma-ordering-visibility.md) | HBF/3D DRAM/DTCM 区域、buffer 归属与 `coral_mem.copy`。 |
| `coral_rt` | [11.2 控制核启动计划](tutorials/ch11-multicore-rt/02-coral-rt-dialect.md) | `launch`、Grid、物理核掩码、依赖事件与完成状态。 |

ch07 的 IR 随设备 kernel 降为 LLVM。第 10 章先用单核控制器串行执行搬入、core0 计算和回写。第 11 章加入固件任务队列，搬运和启动共用同一种事件，沿「搬入可见 → kernel 执行完成 → 回写可见」安排依赖。当前示例按三个 Coral 自研方言讲清接口，`tts` 单列为移植方言。若采用两个方言的实现，可把搬运操作并入 `coral_rt`，存储区域用属性表达。 [现有队列接口](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queue.h)

### 方言选型与学习路线

先完成 ch01–ch04 的标量 AOT、Block/Mask 和 JIT。之后跟着具体的语义缺口引入 IR。`tt` 是 Triton 前端方言，`tts` 来自 Triton Ascend，`linalg`、`tensor`、`scf`、`bufferization`、`memref`、`vector`、`math` 和 `tosa` 都可在上游 MLIR 方言索引查到。Coral 的三个自定义方言（均已在 `examples/` 中提供可编译的 TableGen 与 C++ 实现）在上表单列。 [上游 MLIR 方言索引](https://mlir.llvm.org/docs/Dialects/)

| 在哪一课读 | 重点资料 | 读完能在 Coral 做什么 |
| --- | --- | --- |
| [ch05 二维计算与循环](tutorials/ch05-structured-tts/01-tts-subset.md) | TTS 指针状态、SCF `iter_args`、Linalg `indexing_maps`、One-Shot Bufferize | 跟踪行 stride、列广播和循环 offset，检查 tensor 降到 memref 后出现的分配、拷贝与别名。 |
| [ch06 Vector 到 RVV](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) | `vector.create_mask`、掩码访存和 LLVM RISC-V lowering | 区分 Triton `BLOCK`、目标 `VLEN`、本轮 `vl` 和逐 lane mask。验证尾部和非连续 mask。 |
| [ch07 Zvt lowering](tutorials/ch07-matrix-zvt/02-tile-representation.md) | 选读 HIVMAVE 的掩码访存及其降到 `hivm_regbaseintrins` 的回归 | 学习在目标专用 IR 中保留布局、效果和类型约束，再用 verifier 与指令证据分别验证。 |
| [ch08 单核数值扩展](tutorials/ch08-single-core-coverage/01-type-op-extension.md#手写-rvv-数学函数) | MLIR `math`、RISC-V ABI、可选设备数学例程 | 保留 `math.exp` 等数学语义，选择合法设备实现，单独检查误差、特殊值和最终链接。 |
| [可选：量化扩展](tutorials/ch08-single-core-coverage/01-type-op-extension.md#可选阅读-tosa-量化重缩放) | TOSA `rescale` 及 `tosa-to-linalg` | 写清 INT32 累加结果到 INT8 的量化契约。将来接收 TOSA 模型 IR 时，可从模型侧共用 Linalg。 |

查看 AscendNPU-IR 时，按要实现的语义挑资料。下表是 Coral 可以采用的表达方式。 [AscendNPU-IR 架构](https://github.com/Ascend/AscendNPU-IR/blob/master/docs/source/zh_cn/introduction/architecture.md)

| Ascend 设计 | Coral 先采用的表达 |
| --- | --- |
| HFusion 保留算子级语义 | 用 Linalg 的索引映射、归约维和计算 Region 支持 tile、融合与优化。 |
| HIVM 表达目标计算、搬运与同步 | 通用向量计算用 Vector，Zvt 约束由 `coral` 表达，跨存储搬运和控制侧依赖在 ch10/ch11 接入。 |
| HACC 区分异构入口与参数约定 | 先用入口属性和版本化 ABI/镜像清单，ch11 再为物理启动引入 `coral_rt`。 |
| Annotation 传递附加信息 | 用属性保存静态布局或目标能力，用 SSA 值传递运行时长度、偏移和事件。 |
| Scope 组织局部执行上下文 | 用现有 Region 和 SSA 表达局部范围。若后续需要验证 Zvt 状态或本地资源归属，再评估专门的 Region op。 |

当前编译主线保留两条降级路径。设备计算经标准 MLIR 和需要的 `coral` 操作降到 LLVM/RV32 ELF，控制侧将搬运和启动计划降到统一任务队列。TOSA 和 HIVMAVE 是学习参考，ch01–ch08 的既定验收照常推进。

### 3. 双层测试体系：开发内循环与阶段验收
- **第一层（日常开发内循环 Inner Loop）**：使用简明 Python `assert` 测试 options/pipeline，使用 `llvm-lit` + `FileCheck` 验证 MLIR pass 的 IR 降级与未合法化负例报错。
- **第二层（阶段端到端验收 Outer Loop）**：整个大课打通后，使用 `run_stage.py` + 适配器验证控制 CPU 装载、core0 启动、内存一致性屏障与硬件写回结果。


#### 真实执行适配器协议（版本2）

阶段门禁（G2–G10）通过协议 2 请求/响应 JSON 与设备适配器解耦（含 `nonce`、SHA256 产物身份、`trace`、反汇编 opcode 校验与 IEEE 位级比对）。无硬件时可用 [adapter_stub.py](examples/adapter_stub.py) 验证调用链；完整字段与校验规则见独立文档 **[真实执行适配器协议（版本 2）](adapter-protocol.md)**。

### 4. 常见问题与环境避坑指南
1. **Python 导入报 `NameError: name 'true' is not defined`**：在 `CoralOptions` 中必须写 `sanitize_overflow: bool = False`（首字母大写）。
2. **Triton 误回退到 NVIDIA 后端并寻找 `cuda.h`**：设置环境变量 `TRITON_BACKENDS_IN_TREE=1` 和 `TRITON_DEFAULT_BACKEND=coral`，确保符号链接存在。
3. **C++ Pass 头文件与源文件目录规范**：统一使用模块化子目录 `include/TritonCoralToLLVM/` 与 `lib/TritonCoralToLLVM/`。
