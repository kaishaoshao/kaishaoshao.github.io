# Triton Coral 实战教程分节索引

更新日期：2026-11-26（Asia/Shanghai）。

本目录包含 Triton Coral 后端自研全流程教程的各章节小课。全书由第 0 章前置知识（6 节）和 11 章、49 节实施课组成，每门大课细分为多个独立小节，按功能逐步递进推进。

---

## 本轮开发入口

先按下面的第 1、2 章做出 Triton 单核 AOT。已有后端骨架可以从 [1.3 正式选项](ch01-skeleton/03-frontend-options.md) 检查当前 checkout，然后进入 [2.1 空 kernel 转换](ch02-scalar-single-core/01-empty-kernel-pass.md)。[1.2 的 v2 参数布局](ch01-skeleton/02-abi-contract.md) 在编写 [2.4 运行入口](ch02-scalar-single-core/04-runtime-wrapper.md) 时查阅。

本轮出口是 [2.8](ch02-scalar-single-core/08-scalar-report.md) 的单核报告。至少要能追溯 `scalar_copy` 源码、RV32 LLVM IR、静态 ELF、装载到 core0 的镜像和读回的 `-37`。拷贝端到端通过后，用同一条路径检查加法、回绕和换镜像。

可以先读[方言使用位置](../tutorial.md#2-tts-的归属与-coral-方言的使用位置)，再在 5.1、7.2、9.3、10.2 查看各自的输入和 IR 示例。

## 小课的测试写法

以后各节的动手测试沿用 [2.1 空 kernel](ch02-scalar-single-core/01-empty-kernel-pass.md#4-测试与验证代码) 的顺序。

1. 给一个最小输入，或标明只需改上一节哪一处。
2. 给出可复制的编译或运行命令，写清在哪个目录执行。
3. 列出要看的几行 IR、汇编、ELF 信息或设备读回，并说明各自证明了什么。
4. 写清通过条件和本次验证环境。整章回归放在小课之后。

## 第 1 到 9 章源码与运行入口

先打开对应小课查看要改的文件、插入点和注释，再用表中的命令验证这一步。第 1–2 章按正文修改自己的 `triton-coral` checkout。第 3–9 章的独立实验可从 `examples` 中运行，适合对照正式实现的 IR、指令和结果。它们各自保存产物，设备门禁仍按章节执行。

| 章 | 实现源码 | 最短入口和可以确认的结果 |
| --- | --- | --- |
| 1 | [后端发现与 C++ 插件](ch01-skeleton/01-toolchain-discovery.md)、[ABI 结构](ch01-skeleton/02-abi-contract.md)、[CoralOptions](ch01-skeleton/03-frontend-options.md) | 1.1 检查加载与重建，1.3 从 Triton 生成 TTIR。 |
| 2 | [原生 pass](ch02-scalar-single-core/01-empty-kernel-pass.md)、[包装与 ELF](ch02-scalar-single-core/04-runtime-wrapper.md)、[装载和回读](ch02-scalar-single-core/07-core0-execution.md) | 2.1 先跑空 kernel 的 LLVM IR 与 RV32 反汇编，2.7 用 `scalar_copy` 的真实 ELF 验收。 |
| 3 | [ABI 坐标 pattern](ch03-block-mask/00-abi-v2-program-context.md)、[block 循环](ch03-block-mask/01-vector-add-loop.md)、[mask 构造器](ch03-block-mask/02-mask-guard.md)、[标准 Triton kernels](../examples/kernels/s2_block.py) | [3.4 的 AOT runner](ch03-block-mask/04-block-boundary.md#4-分层跑完-g2) 复用参考 compiler，回读尾块、other 和精确原地。正式 Grid 和物理访存证据由 G2 核对。 |
| 4 | [完整 JIT compiler/driver/ABI 源码](../examples/ch04/driver.py)（另含 [compiler.py](../examples/ch04/compiler.py)、[run.py](../examples/ch04/run.py)） | [4.4](ch04-jit-runtime/04-jit-acceptance.md#2-先跑可执行的参考测试) 用标准 `kernel[grid]` 回读，验证 v3 和缓存。 |
| 5 | [真实 TTIR 的 stride 转换](../examples/ch05/strided_lowering.py)、[C++ 构造器](../examples/ch05/StructuredBuilders.cpp)、[标准 pass](../examples/ch05/StandardPipeline.cpp)、[MemRef ABI wrapper](../examples/ch05/strided_entry.c) | [5.6](ch05-structured-tts/06-converge-structured.md#4-运行完整参考测试) 从 Triton 生成 IR，回读 RV32 二维输出。 |
| 6 | [RVV 归约和扫描 C 实现](../examples/ch06/collectives.c)、[runner](../examples/ch06/run.py) | [6.3](ch06-vector-rvv/03-rvv-instructions.md#2-编译运行并检查指令) 核对两个 VLEN 与反汇编。 |
| 7 | [dot 契约](../examples/ch07/dot_contract.py)、[Zvt 打包、调用与写回](../examples/ch07/matmul.c)、[runner](../examples/ch07/run.py) | [7.4](ch07-matrix-zvt/04-single-core-matrix.md#3-运行参考代码与设备验收) 生成 Zvt ELF，按宿主参考核对两组矩阵。 |
| 8 | [扩展算子 C 实现](../examples/ch08/extended.c)、[runner](../examples/ch08/run.py)、[G9 设备汇总](../examples/run_stage.py) | [8.1](ch08-single-core-coverage/01-type-op-extension.md#运行扩展算子的参考源码) RV32/QEMU 回读 19 项。8.2 用实际设备报告跟踪完整单核覆盖。 |
| 9 | [DMA 计划](../examples/ch09/plan.py)、[PicoRV32 控制器](../examples/ch09/controller.c)、[镜像生成器](../examples/ch09/images.py) | [9.4](ch09-single-core-memory/04-single-core-tiered.md#2-生成计划与设备镜像) 出 Triton ELF、启动镜像和 68 项串行计划。硬件 DMA 用 G7 验收。 |

## 章节目录

先从 core0 的 AOT、标准 JIT 和逻辑 Grid 做起。第 7 章完成单核矩阵，第 8 章通过 G9 验收固定 Triton 版本的全部可移植单核语义。第 9 章验证 core0 的多级存储与 DMA，第 10–11 章再进入物理多核。

### [第 0 章：前置知识全景与学习路线](ch00-triton-ir/README.md)（导读与基础）
- [0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](ch00-triton-ir/01-triton-ir-basics.md)
- [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](ch00-triton-ir/02-mlir-tablegen-and-passes.md)
- [0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](ch00-triton-ir/03-structured-ir-linalg-bufferization.md)
- [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](ch00-triton-ir/04-riscv-rv32-abi-elf.md)
- [0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](ch00-triton-ir/05-rvv-zvt-and-numerics.md)
- [0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](ch00-triton-ir/06-coral-memory-dma-multicore.md)

### [第 1 章：验证 Triton 后端发现与 C++ 插件骨架](ch01-skeleton/README.md)
- [1.1 节：确认工具链、后端发现与 C++ 扩展](ch01-skeleton/01-toolchain-discovery.md)
- [1.2 节：约定 RV32 v2 参数与地址约定](ch01-skeleton/02-abi-contract.md)
- [1.3 节：补齐 CoralOptions 正式选项与 TTIR 生成](ch01-skeleton/03-frontend-options.md)

### [第 2 章：标量语法降级与单核 AOT 执行闭环](ch02-scalar-single-core/README.md)
- [2.1 节：空 Kernel LLVM 降级 Pass 与流水线接入](ch02-scalar-single-core/01-empty-kernel-pass.md)
- [2.2 节：标量访存：无掩码 i32 load/store 转换](ch02-scalar-single-core/02-scalar-load-store.md)
- [2.3 节：标量算术：constexpr 常量与整数加法](ch02-scalar-single-core/03-scalar-arithmetic.md)
- [2.4 节：运行时入口包装与 ABI v2 绑定](ch02-scalar-single-core/04-runtime-wrapper.md)
- [2.5 节：生成可检查的静态 RV32 ELF](ch02-scalar-single-core/05-static-elf.md)
- [2.6 节：从加载段打包 AOT 镜像与装载清单](ch02-scalar-single-core/06-aot-packager.md)
- [2.7 节：启动 core0 并关联每次加载与完成](ch02-scalar-single-core/07-core0-execution.md)
- [2.8 节：完成第一份真实单核闭环报告](ch02-scalar-single-core/08-scalar-report.md)

### [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](ch03-block-mask/README.md)
- [3.0 节：在 core0 接通运行时参数与逻辑坐标](ch03-block-mask/00-abi-v2-program-context.md)
- [3.1 节：将规则 block、算术与选择降低成有界循环](ch03-block-mask/01-vector-add-loop.md)
- [3.2 节：只访问有效 lane，并正确实现显式 other](ch03-block-mask/02-mask-guard.md)
- [3.3 节：让 core0 顺序执行一至三维逻辑 Grid](ch03-block-mask/03-sequential-multi-program.md)
- [3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界](ch03-block-mask/04-block-boundary.md)

### [第 4 章：JIT 运行时与动态特化](ch04-jit-runtime/README.md)
- [4.1 节：接通 Coral driver 与 launcher 的真实分派](ch04-jit-runtime/01-driver-dispatch.md)
- [4.2 节：实现 buffer 生命周期和 v3 六运行参数](ch04-jit-runtime/02-buffer-lifecycle-v3-abi.md)
- [4.3 节：实现可复现的 JIT 特化和缓存](ch04-jit-runtime/03-jit-cache.md)
- [4.4 节：用标准 JIT 验收单核基础能力](ch04-jit-runtime/04-jit-acceptance.md)

### [第 5 章：二维结构化访存与循环（TTS / Linalg）](ch05-structured-tts/README.md)
- [5.1 节：移植 Triton Ascend 的最小 tts 子集](ch05-structured-tts/01-tts-subset.md)
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](ch05-structured-tts/02-stride-layout.md)
- [5.3 节：让循环状态与运行时分支保持源语义](ch05-structured-tts/03-loop-dynamic-branch.md)
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](ch05-structured-tts/04-linalg-tensor.md)
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](ch05-structured-tts/05-bufferization-llvm.md)
- [5.6 节：把早期 kernel 收敛到结构化主线](ch05-structured-tts/06-converge-structured.md)

### [第 6 章：向量归约、前缀扫描与 RVV 指令生成](ch06-vector-rvv/README.md)
- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](ch06-vector-rvv/01-vlen-vectorization.md)
- [6.2 节：实现 sum/max、并列 argmax 与整数扫描](ch06-vector-rvv/02-reduce-scan.md)
- [6.3 节：把设备指令证据纳入向量阶段的累计验收](ch06-vector-rvv/03-rvv-instructions.md)

### [第 7 章：单核矩阵语义与 Zvt](ch07-matrix-zvt/README.md)
- [7.1 节：提供 Coral 真实 dot 形状和类型契约](ch07-matrix-zvt/01-dot-contract.md)
- [7.2 节：为合法矩阵建立可验证的 tile 表示](ch07-matrix-zvt/02-tile-representation.md)
- [7.3 节：按固定 SDK 生成可执行的 Zvt 指令](ch07-matrix-zvt/03-zvt-instruction-gen.md)
- [7.4 节：验收 core0 矩阵、尾块与指令状态](ch07-matrix-zvt/04-single-core-matrix.md)

### [第 8 章：补齐单核语法与累计验收](ch08-single-core-coverage/README.md)
- [8.1 节：逐项补齐单核类型和算子](ch08-single-core-coverage/01-type-op-extension.md)
- [8.2 节：完成单核语法与指令的累计验收](ch08-single-core-coverage/02-single-core-acceptance.md)
- [8.3 节：在 Coral 计算核运行官方 FP32 Vector Add](ch08-single-core-coverage/03-official-fp32-vector-add.md)
- [8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](ch08-single-core-coverage/04-softmax-dropout-layernorm.md)
- [8.5 节：补齐 FP16 点积与官方矩阵工作负载](ch08-single-core-coverage/05-fp16-dot-and-attention.md)

### [第 9 章：单核多级存储与显式 DMA（coral_mem）](ch09-single-core-memory/README.md)
- [9.1 节：定义存储区域、权限、owner 及容量](ch09-single-core-memory/01-region-resource-model.md)
- [9.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](ch09-single-core-memory/02-tile-dma-range.md)
- [9.3 节：把 copy、launch、wait 和回写串成有序计划](ch09-single-core-memory/03-dma-ordering-visibility.md)
- [9.4 节：先让一核完整搬入、计算并写回](ch09-single-core-memory/04-single-core-tiered.md)

### [第 10 章：共享 SRAM 上的多核调度（coral_rt）](ch10-multicore-rt/README.md)
- [10.1 节：参数化核数及有效核掩码](ch10-multicore-rt/01-core-mask.md)
- [10.2 节：定义可验证的 coral_rt 启动与依赖计划](ch10-multicore-rt/02-coral-rt-dialect.md)
- [10.3 节：接通有界队列、核内隔离及回收](ch10-multicore-rt/03-bounded-queue-isolation.md)
- [10.4 节：验证多核调度保持 Triton program 语义](ch10-multicore-rt/04-multicore-semantics.md)

### [第 11 章：多核分层与执行优化](ch11-multicore-memory/README.md)
- [11.1 节：验证多核分层执行与恢复](ch11-multicore-memory/01-multicore-recovery.md)
- [11.2 节：建立可解释的单缓冲性能基线](ch11-multicore-memory/02-profiling-baseline.md)
- [11.3 节：证明跨核搬运和计算有实际重叠](ch11-multicore-memory/03-double-buffering-overlap.md)
