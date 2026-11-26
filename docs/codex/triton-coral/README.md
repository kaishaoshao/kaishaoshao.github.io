# 《Triton Coral 后端开发实战：从编译器骨架到硬件执行》全书目录

更新日期：2026-11-26（Asia/Shanghai）。

这是一套面向边缘 NPU / AI 芯片编译器开发者的实战教程，系统记录并演示如何在 OpenAI Triton 编译器体系下，从零实现开源 RISC-V **Google Coral NPU（RV32IMF_Zve32x + Zvt 矩阵加速扩展）** 的专用计算后端与执行运行时。

全书采用**“大课（章节）包含小课（小节）”**的书籍化结构，包含 **第 0 章前置知识（6 节）** 与 **11 章、49 节实施课**（其中 `plan.json` / `tasks.xlsx` 跟踪 44 个核心任务与 46 个检查点，第 8 章另含 8.3–8.5 三节官方工作负载扩展）。每节聚焦一个可验证的增量目标，包含目标与约束、核心代码实现、原理说明及验证步骤。

> **关于阶段代号与状态标签**：
> - **状态标签含义**：目录中的 `[已验证]`、`[本地已验证]`、`[当前实施]`、`[待工程落地]` 反映的是 `triton-coral` 后端工程主线的落地进度，而非教程是否已撰写。
> - **阶段号对照**：为优先在单核上收口全部 Triton 可移植语义，第 7–10 章调整了学习与实施顺序，但沿用 `plan.json`、`tasks.xlsx` 和 `run_stage.py --stage` 中已固定的阶段编号：`第 7 章 = S8`、`第 8 章 = S9`、`第 9 章 = S7`、`第 10 章 = S6`、`第 11 章 = S10`（含历史任务号 `S7-05`、`S9-01`、`S9-02`）。
> - **主线实现与参考原型**：第 1–2 章及 8.3 直接给出 `triton-coral` 工程主线修改步骤；第 3–5 章给出正式主线设计并辅以独立参考实验；`examples/ch04`（Python 受限 TTIR→C 原型）与 `examples/ch06–ch09`（独立 C/RVV/Zvt/PicoRV32 原型）用于提前校验 ABI、指令、数值与 DMA 计划，正式门禁仍以主线 MLIR 流水线与设备适配器为准。

---

## 全书目录导航

先从 core0 的 AOT、标准 JIT 和逻辑 Grid 做起。第 7 章完成单核矩阵，第 8 章通过 G9 验收固定 Triton 版本的全部可移植单核语义。第 9 章验证 core0 的多级存储与 DMA，第 10–11 章再进入物理多核。配套设计说明见 [tutorial.md](tutorial.md)，开发入口与脚本索引见 [tutorials/README.md](tutorials/README.md)，完整契约与验收计划见 [plan.md](plan.md)。

### [第 0 章：前置知识全景与学习路线](tutorials/ch00-triton-ir/README.md)（导读与基础）
- [0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](tutorials/ch00-triton-ir/01-triton-ir-basics.md)
- [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](tutorials/ch00-triton-ir/02-mlir-tablegen-and-passes.md)
- [0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)
- [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](tutorials/ch00-triton-ir/04-riscv-rv32-abi-elf.md)
- [0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](tutorials/ch00-triton-ir/05-rvv-zvt-and-numerics.md)
- [0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](tutorials/ch00-triton-ir/06-coral-memory-dma-multicore.md)

### [第 1 章：验证 Triton 后端发现与 C++ 插件骨架](tutorials/ch01-skeleton/README.md)（阶段 S0）
- [1.1 节：确认工具链、后端发现与 C++ 扩展](tutorials/ch01-skeleton/01-toolchain-discovery.md) `[已验证]`
- [1.2 节：约定 RV32 v2 参数与地址约定](tutorials/ch01-skeleton/02-abi-contract.md) `[已验证]`
- [1.3 节：补齐 CoralOptions 正式选项与 TTIR 生成](tutorials/ch01-skeleton/03-frontend-options.md) `[本地已验证]`

### [第 2 章：标量语法降级与单核 AOT 执行闭环](tutorials/ch02-scalar-single-core/README.md)（阶段 S1）
- [2.1 节：空 Kernel LLVM 降级 Pass 与流水线接入](tutorials/ch02-scalar-single-core/01-empty-kernel-pass.md) `[当前实施]`
- [2.2 节：标量访存：无掩码 i32 load/store 转换](tutorials/ch02-scalar-single-core/02-scalar-load-store.md) `[待工程落地]`
- [2.3 节：标量算术：constexpr 常量与整数加法](tutorials/ch02-scalar-single-core/03-scalar-arithmetic.md) `[待工程落地]`
- [2.4 节：运行时入口包装与 ABI v2 绑定](tutorials/ch02-scalar-single-core/04-runtime-wrapper.md) `[待工程落地]`
- [2.5 节：生成可检查的静态 RV32 ELF](tutorials/ch02-scalar-single-core/05-static-elf.md) `[待工程落地]`
- [2.6 节：从加载段打包 AOT 镜像与装载清单](tutorials/ch02-scalar-single-core/06-aot-packager.md) `[待工程落地]`
- [2.7 节：启动 core0 并关联每次加载与完成](tutorials/ch02-scalar-single-core/07-core0-execution.md) `[待工程落地]`
- [2.8 节：完成第一份真实单核闭环报告](tutorials/ch02-scalar-single-core/08-scalar-report.md) `[待工程落地]`

### [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](tutorials/ch03-block-mask/README.md)（阶段 S2）
- [3.0 节：在 core0 接通运行时参数与逻辑坐标](tutorials/ch03-block-mask/00-abi-v2-program-context.md) `[待工程落地]`
- [3.1 节：将规则 block、算术与选择降低成有界循环](tutorials/ch03-block-mask/01-vector-add-loop.md) `[待工程落地]`
- [3.2 节：只访问有效 lane，并正确实现显式 other](tutorials/ch03-block-mask/02-mask-guard.md) `[待工程落地]`
- [3.3 节：让 core0 顺序执行一至三维逻辑 Grid](tutorials/ch03-block-mask/03-sequential-multi-program.md) `[待工程落地]`
- [3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界](tutorials/ch03-block-mask/04-block-boundary.md) `[待工程落地]`

### [第 4 章：JIT 运行时与动态特化](tutorials/ch04-jit-runtime/README.md)（阶段 S3）
- [4.1 节：接通 Coral driver 与 launcher 的真实分派](tutorials/ch04-jit-runtime/01-driver-dispatch.md) `[待工程落地]`
- [4.2 节：实现 buffer 生命周期和 v3 六运行参数](tutorials/ch04-jit-runtime/02-buffer-lifecycle-v3-abi.md) `[待工程落地]`
- [4.3 节：实现可复现的 JIT 特化和缓存](tutorials/ch04-jit-runtime/03-jit-cache.md) `[待工程落地]`
- [4.4 节：用标准 JIT 验收单核基础能力](tutorials/ch04-jit-runtime/04-jit-acceptance.md) `[待工程落地]`

### [第 5 章：二维结构化访存与循环（TTS / Linalg）](tutorials/ch05-structured-tts/README.md)（阶段 S4）
- [5.1 节：移植 Triton Ascend 的最小 tts 子集](tutorials/ch05-structured-tts/01-tts-subset.md) `[待工程落地]`
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](tutorials/ch05-structured-tts/02-stride-layout.md) `[待工程落地]`
- [5.3 节：让循环状态与运行时分支保持源语义](tutorials/ch05-structured-tts/03-loop-dynamic-branch.md) `[待工程落地]`
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](tutorials/ch05-structured-tts/04-linalg-tensor.md) `[待工程落地]`
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](tutorials/ch05-structured-tts/05-bufferization-llvm.md) `[待工程落地]`
- [5.6 节：把早期 kernel 收敛到结构化主线](tutorials/ch05-structured-tts/06-converge-structured.md) `[待工程落地]`

### [第 6 章：向量归约、前缀扫描与 RVV 指令生成](tutorials/ch06-vector-rvv/README.md)（阶段 S5）
- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) `[待工程落地]`
- [6.2 节：实现 sum/max、并列 argmax 与整数扫描](tutorials/ch06-vector-rvv/02-reduce-scan.md) `[待工程落地]`
- [6.3 节：把设备指令证据纳入向量阶段的累计验收](tutorials/ch06-vector-rvv/03-rvv-instructions.md) `[待工程落地]`

### [第 7 章：单核矩阵语义与 Zvt](tutorials/ch07-matrix-zvt/README.md)（阶段 S8）
- [7.1 节：提供 Coral 真实 dot 形状和类型契约](tutorials/ch07-matrix-zvt/01-dot-contract.md) `[待工程落地]`
- [7.2 节：为合法矩阵建立可验证的 tile 表示](tutorials/ch07-matrix-zvt/02-tile-representation.md) `[待工程落地]`
- [7.3 节：按固定 SDK 生成可执行的 Zvt 指令](tutorials/ch07-matrix-zvt/03-zvt-instruction-gen.md) `[待工程落地]`
- [7.4 节：验收 core0 矩阵、尾块与指令状态](tutorials/ch07-matrix-zvt/04-single-core-matrix.md) `[待工程落地]`

### [第 8 章：补齐单核语法与累计验收](tutorials/ch08-single-core-coverage/README.md)（阶段 S9）
- [8.1 节：逐项补齐单核类型和算子](tutorials/ch08-single-core-coverage/01-type-op-extension.md) `[待工程落地]`
- [8.2 节：完成单核语法与指令的累计验收](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md) `[待工程落地]`
- [8.3 节：在 Coral 计算核运行官方 FP32 Vector Add](tutorials/ch08-single-core-coverage/03-official-fp32-vector-add.md) `[待工程落地]`
- [8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](tutorials/ch08-single-core-coverage/04-softmax-dropout-layernorm.md) `[待工程落地]`
- [8.5 节：补齐 FP16 点积与官方矩阵工作负载](tutorials/ch08-single-core-coverage/05-fp16-dot-and-attention.md) `[待工程落地]`

### [第 9 章：单核多级存储与显式 DMA（coral_mem）](tutorials/ch09-single-core-memory/README.md)（阶段 S7）
- [9.1 节：定义存储区域、权限、owner 及容量](tutorials/ch09-single-core-memory/01-region-resource-model.md) `[待工程落地]`
- [9.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](tutorials/ch09-single-core-memory/02-tile-dma-range.md) `[待工程落地]`
- [9.3 节：把 copy、launch、wait 和回写串成有序计划](tutorials/ch09-single-core-memory/03-dma-ordering-visibility.md) `[待工程落地]`
- [9.4 节：先让一核完整搬入、计算并写回](tutorials/ch09-single-core-memory/04-single-core-tiered.md) `[待工程落地]`

### [第 10 章：共享 SRAM 上的多核调度（coral_rt）](tutorials/ch10-multicore-rt/README.md)（阶段 S6）
- [10.1 节：参数化核数及有效核掩码](tutorials/ch10-multicore-rt/01-core-mask.md) `[待工程落地]`
- [10.2 节：定义可验证的 coral_rt 启动与依赖计划](tutorials/ch10-multicore-rt/02-coral-rt-dialect.md) `[待工程落地]`
- [10.3 节：接通有界队列、核内隔离及回收](tutorials/ch10-multicore-rt/03-bounded-queue-isolation.md) `[待工程落地]`
- [10.4 节：验证多核调度保持 Triton program 语义](tutorials/ch10-multicore-rt/04-multicore-semantics.md) `[待工程落地]`

### [第 11 章：多核分层与执行优化](tutorials/ch11-multicore-memory/README.md)（阶段 S10）
- [11.1 节：验证多核分层执行与恢复](tutorials/ch11-multicore-memory/01-multicore-recovery.md) `[待工程落地]`
- [11.2 节：建立可解释的单缓冲性能基线](tutorials/ch11-multicore-memory/02-profiling-baseline.md) `[待工程落地]`
- [11.3 节：证明跨核搬运和计算有实际重叠](tutorials/ch11-multicore-memory/03-double-buffering-overlap.md) `[待工程落地]`
