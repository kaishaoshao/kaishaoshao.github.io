# 全书术语与缩写速查表（Glossary）

初学者在阅读编译器源码和本教程时，经常会同时遇到 Triton、MLIR、RISC-V 与 NPU 四个领域的专业缩写。本页按技术层次分类整理，每项均附对应实战小节链接。

---

## 一、Triton 前端与语义层

| 术语 / 缩写 | 全称与通俗含义 | 对应章节 |
| --- | --- | --- |
| **TTIR** | Triton Tensor IR。`@triton.jit` 经前端 AST 解析与 `tl.constexpr` 特化后生成的第一个 MLIR 中间表示，包含 `tt.func`、`tt.addptr`、`tt.load`、`tt.dot` 等。 | [0.1 节](tutorials/ch00-triton-ir/01-triton-ir-basics.md)、[1.3 节](tutorials/ch01-skeleton/03-frontend-options.md) |
| **Program / Logic Grid** | Triton 的逻辑并行执行单元与三维网格 `(gx, gy, gz)`。注意逻辑 `program_id` **不等于** 物理核号 `core_id`：在官方单核 CoralNPU 上，所有逻辑 program 在 core0 上顺序循环执行。 | [0.1 节](tutorials/ch00-triton-ir/01-triton-ir-basics.md)、[3.0 节](tutorials/ch03-block-mask/00-abi-v2-program-context.md) |
| **Mask & Other** | `tl.load(ptr, mask=m, other=0)` 中的边界谓词与填充默认值；当 `mask` 为假时，硬件绝不能发生真实内存读取（防越界），并将对应 lane 填为 `other`。 | [2.4 节](tutorials/ch02-scalar-single-core/04-full-scalar-and-scf.md)、[3.2 节](tutorials/ch03-block-mask/02-mask-grid-and-boundary.md) |
| **FlagGems** | 开源 Triton 通用大模型算子库（覆盖 Softmax、LayerNorm、RMSNorm、RoPE、GELU、Matmul 等），本教程第 8 章提供 CoralNPU 适配层。 | [8.2 节](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md) |

## 二、MLIR 与中端编译层

| 术语 / 缩写 | 全称与通俗含义 | 对应章节 |
| --- | --- | --- |
| **Dialect / Op / Pass** | MLIR 三要素：Dialect（方言，一组相关操作的命名空间，如 `tt`、`tts`、`linalg`、`scf`）、Op（具体指令节点）、Pass（对 IR 做分析或改写的流水线模块）。 | [0.2 节](tutorials/ch00-triton-ir/02-mlir-tablegen-and-passes.md) |
| **TableGen (`.td`)** | LLVM/MLIR 的声明式描述语言，用 `.td` 文件自动生成方言、Op 类与 Pass 注册的 C++ 样板代码（`.h.inc` / `.cpp.inc`）。 | [0.2 节](tutorials/ch00-triton-ir/02-mlir-tablegen-and-passes.md)、[5.1 节](tutorials/ch05-structured-tts/01-tts-subset.md) |
| **`tts`（Triton Structured）** | 借鉴微软 `triton-shared` 的结构化指针方言（本教程第 5 章实现完整 6-Op：`make_tptr`/`load`/`store`/`get_structured_state`/`gather`/`scatter`），把扁平指针算术还原成带基址、偏移、尺寸和步长的结构化块视图。 | [0.3 节](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)、[5.1 节](tutorials/ch05-structured-tts/01-tts-subset.md) |
| **SCF** | Structured Control Flow 方言（`scf.for`、`scf.if`、`scf.while`），比底层跳转 `cf.br` 更利于循环分块、软件流水与向量化。 | [0.3 节](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)、[2.4 节](tutorials/ch02-scalar-single-core/04-full-scalar-and-scf.md) |
| **DPS** | Destination-Passing Style（目标传递风格）。`linalg.generic` / `linalg.matmul` 等操作把输出缓冲作为 `outs(...)` 显式传入，方便后续就地复用内存（零额外拷贝）。 | [5.4 节](tutorials/ch05-structured-tts/04-linalg-tensor.md)、[9.1 节](tutorials/ch09-industrial-opt-patterns/01-production-pipeline-and-loop-opt.md) |
| **One-Shot Bufferization** | MLIR 标准缓冲化 Pass，把不可变的值语义 `tensor<...>` 一次性转换为可读写内存语义 `memref<...>`，同时最小化中间拷贝。 | [0.3 节](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)、[5.5 节](tutorials/ch05-structured-tts/05-bufferization-llvm.md) |
| **LICM** | Loop-Invariant Code Motion（循环不变量外提），把循环中每轮值都不变的计算（如常量 `linalg.pack` 或固定 `vsetvli`）提到循环体外只执行 1 次。 | [8.6 节](tutorials/ch08-single-core-coverage/06-single-core-optimizations.md)、[9.2 节](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) |
| **AutoBlockify** | 借鉴 `triton-ascend` 的持久化核（Persistent Kernel）变换：用外层步进循环 `scf.for %pid = %core_id to %total step %num_cores` 包裹核体，大幅减少大 Grid 的任务启动次数。 | [9.3 节](tutorials/ch09-industrial-opt-patterns/03-npu-dtcm-blockify-multibuffer.md) |

## 三、RV32 裸机 ABI、链接与 ELF

| 术语 / 缩写 | 全称与通俗含义 | 对应章节 |
| --- | --- | --- |
| **ITCM / DTCM** | Instruction / Data Tightly Coupled Memory（指令/数据紧耦合内存）。官方 CoralNPU 片上仅有 **8 KiB ITCM**（`0x00000000`）与 **32 KiB DTCM**（`0x00010000`，可用工作集约 24 KiB），无硬件透明 Cache。 | [0.4 节](tutorials/ch00-triton-ir/04-riscv-rv32-abi-elf.md)、[README](README.md#1-硬件目标与约束) |
| **ABI v2 / v3 / v4** | 宿主与 CoralNPU 裸机核之间约定的 DTCM 参数帧格式：v2 为固定 68 B（最多 4 个 32-bit 参数）、v3 为 128 B（最多 6 个参数 + 会话元数据）、v4 为变长指针表（支持 LayerNorm 9+ 指针）。 | [1.2 节](tutorials/ch01-skeleton/02-abi-contract.md)、[4.2 节](tutorials/ch04-jit-runtime/02-buffer-lifecycle-v3-abi.md)、[8.2 节](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md) |
| **`PT_LOAD`** | ELF 程序头中标记“需要装载到物理内存”的段；CoralNPU 裸机 ELF 通常只有 ITCM 代码段与 DTCM 数据段两个 `PT_LOAD` 段。 | [0.4 节](tutorials/ch00-triton-ir/04-riscv-rv32-abi-elf.md)、[4.1 节](tutorials/ch04-jit-runtime/01-driver-dispatch.md) |
| **`mstatus.FS` / `.VS`** | RISC-V 机器态控制寄存器 `mstatus` 中的浮点（`0x6000`）与向量（`0x0600`）状态位；裸机启动代码 `start.S` 必须先置位，否则执行浮点或 RVV 指令会直接报非法指令异常。 | [2.5 节](tutorials/ch02-scalar-single-core/05-runtime-wrapper-and-elf.md)、[6.1 节](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) |
| **`mpause`** | CoralNPU 专用停机指令（机器码 `0x08000073`），置于 `start.S` 末尾通知 Verilator RTL 仿真器（`coral-rvv-sim`）核函数已正常退出。 | [2.5 节](tutorials/ch02-scalar-single-core/05-runtime-wrapper-and-elf.md)、[2.6 节](tutorials/ch02-scalar-single-core/06-single-core-execution.md) |

## 四、RVV 1.0 向量与 Zvt 矩阵扩展

| 术语 / 缩写 | 全称与通俗含义 | 对应章节 |
| --- | --- | --- |
| **`Zve32x` / `Zve32f`** | RISC-V 嵌入式 32 位向量扩展子集；`Zve32x` 含整数向量，`Zve32f` 追加单精度 FP32 向量。CoralNPU 配置 `VLEN=128`（32 个 128-bit 向量寄存器 `v0`–`v31`）。 | [0.5 节](tutorials/ch00-triton-ir/05-rvv-zvt-and-numerics.md)、[6.1 节](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) |
| **VLEN / SEW / LMUL / VLMAX** | RVV 四大核心参数：`VLEN` 单个向量寄存器位宽（128 bit）；`SEW` 单元素位宽（8/16/32 bit）；`LMUL` 寄存器分组倍数（1/2/4/8）；`VLMAX = (VLEN / SEW) × LMUL` 即每轮最多处理的并发元素数。 | [6.1 节](tutorials/ch06-vector-rvv/01-vlen-vectorization.md)、[9.2 节](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) |
| **`ta` / `tu` / `ma`** | RVV 尾/掩码策略：`ta`（tail agnostic，允许硬件覆盖尾元素）、`tu`（tail undisturbed，严格保留尾元素旧值——向量累加器必开！）、`ma`（mask agnostic）。 | [9.2 节](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) |
| **Zvt / `coral.tile_mma`** | CoralNPU 专用矩阵乘扩展（INT8 `16×16×32`、FP16 `16×16×16`），在 MLIR 中以自定义 `coral.tile_mma` Op 表达，经锁定 LLVM 24 补丁降级到 `vtmms.tvv` 等机器码。 | [7.2 节](tutorials/ch07-matrix-zvt/02-tile-representation.md)、[7.3 节](tutorials/ch07-matrix-zvt/03-zvt-instruction-gen.md) |
| **`linalg.mmt4d`** | 4 维预打包矩阵乘（外层 tile 索引 + 内层连续微块 `[M_tile, K_tile]`），可将权重重排移到离线完成，消除设备端在线重排开销。 | [8.6 节](tutorials/ch08-single-core-coverage/06-single-core-optimizations.md)、[9.2 节](tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) |
| **Roofline / 屋脊点** | 用算术强度（Ops/Byte）判断算子受限于内存带宽（`memory-bound`）还是算力（`compute-bound`）的性能模型；CoralNPU 4 核 INT8 屋脊点为 128 Ops/Byte。 | [9.4 节](tutorials/ch09-industrial-opt-patterns/04-roofline-costmodel-and-escape-hatch.md) |

## 五、实验篇：魔改分层存储与多核（第 10–12 章）

| 术语 / 缩写 | 全称与通俗含义 | 对应章节 |
| --- | --- | --- |
| **`coral_mem` / 显式 DMA** | 面向魔改 HBF / 3D DRAM / 共享 SRAM / DTCM 四级存储的自定义方言，显式声明数据搬运区间、权限（HBF 只读）与完成事件依赖。 | [10.1 节](tutorials/ch10-single-core-memory/01-region-resource-model.md)、[10.3 节](tutorials/ch10-single-core-memory/03-dma-ordering-visibility.md) |
| **`coral_rt` / `core_mask`** | 面向 PicoRV32 控制核 + 1/2/4 物理 Coral 核集群的控制面方言与可用核位图（`1`=单核、`3`=双核、`15`=四核）。 | [11.1 节](tutorials/ch11-multicore-rt/01-core-mask.md)、[11.2 节](tutorials/ch11-multicore-rt/02-coral-rt-dialect.md) |
| **Ping-Pong 双缓冲** | 在 DTCM 中分配 2 个槽位（`[2×...]`），偶数轮与奇数轮交替使用，从而让下一轮 DMA 搬入与当前轮计算硬件重叠。 | [9.3 节](tutorials/ch09-industrial-opt-patterns/03-npu-dtcm-blockify-multibuffer.md)、[12.3 节](tutorials/ch12-multicore-memory/03-double-buffering-overlap.md) |

---

- 配套查阅：[调试实战速查手册](debugging.md) · [环境搭建与验收清单](setup.md) · [全书总目录](README.md)
