# 第 12 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化（进阶拓展篇）

前 11 章已经从零搭建出一条完整的 Triton → CoralNPU（RV32IMF_Zve32x + Zvt + 多核分层 DMA）主线编译器与运行时。但在真实芯片量产与大模型算子（FlagGems / FlashAttention / 量化 LLM）落地过程中，仅仅“能跑通”远远不够：中端 IR 会撞上 LLVM 22–24 规整 Pass 的隐蔽 bug，RVV 向量归约写不好会导致 5 倍指令膨胀，32 KiB DTCM 很容易因 `i1` 掩码生存期过长而爆栈，而 Verilator RTL 仿真下穷举 `@triton.autotune` 一轮甚至要跑数小时。

本章**独立成章**，深度剖析两大真实开源工业后端——**FlagTree（SpacemiT 进迭时空 RISC-V AI 后端 + TLE）**与 **Triton-Ascend（华为昇腾 NPU 后端）**——将它们在生产环境踩坑总结出的核心架构模式与底层优化，拆解为 4 节带有**完整无删减 C++/C/Python 源码**、**优化前后 MLIR IR / 真实 RV32V 汇编对照**与**锁定 LLVM 24 实测门禁**的深度工程指南。

> **可运行性与阅读时机**：
> - **阅读时机灵活**：本章既可以在学完 [8.6 节](../ch08-single-core-coverage/06-single-core-optimizations.md) 后**立即跳读**（在进入第 9–11 章物理多核之前，先把单核中端规整、RVV/Zvt 代码生成与静态 Roofline 模型一次打透），也可以在完成第 11 章全书主线后作为生产级进阶强化。
> - **全部代码可编译可验证**：本章展示的 4 个新增 MLIR C++ Pass（`CoralLoopPtrCarryPass`、`CoralSinkI1ProducersPass`、`CoralAutoBlockifyPass`、`CoralAllocMultiCachePass`）、RVV 归约代码生成基准（`rvv_vec_acc_bench.c` + `check_ch12_rvv.py`）以及静态 Roofline 代价模型（`coral_costmodel.py`）均已通过锁定 LLVM 24 `-std=c++20 -Wall -Wextra -Werror` 与自动化脚本实测。

## 三大 NPU / RISC-V 架构横向对标

| 架构维度 | FlagTree（SpacemiT） | Triton-Ascend（华为昇腾） | CoralNPU（本教程目标） | 本章对应落地小节 |
| --- | --- | --- | --- | --- |
| 片上高速存储 | TCM（静态管理，显式 `smt.alloc`） | Unified Buffer（UB，256 KB）+ L1/L0 | **DTCM（32 KiB，可用 24 KiB）+ ITCM（8 KiB）** | [12.3 节](03-npu-dtcm-blockify-multibuffer.md) |
| 向量执行单元 | RVV 1.0（VLEN=256 / 512） | Vector Core（256B 向量槽位） | **RVV 1.0 `Zve32f`（VLEN=128，32×vreg）** | [12.2 节](02-rvv-and-zvt-deep-opt.md) |
| 矩阵加速单元 | IME 矩阵扩展（`linalg.mmt4d`） | Cube Core（Fractal NZ 16×16 块） | **Zvt 矩阵扩展（16×16×32 INT8 / 16×16×16 FP16）** | [12.2 节](02-rvv-and-zvt-deep-opt.md) |
| 中端降级路线 | `triton-shared` 增强版（双轨 + `smt`） | `Triton → Linalg → HIVM` | `TTIR → tts → Linalg → Coral/MemRef → LLVM` | [12.1 节](01-production-pipeline-and-loop-opt.md) |
| 调度与双缓冲 | `TLE` 显式分层 + 软件流水 | `AutoBlockify` + `DynamicCVPipeline` | `CoralAutoBlockify` + `CoralAllocMultiCache` | [12.3 节](03-npu-dtcm-blockify-multibuffer.md) |
| 调优与手写微核 | `smt_rvisa` 原生微核逃生舱 | `AscendModel` 静态 Roofline + `Annotation` | `coral_costmodel.py` + `coral.tile_mma` 逃生舱 | [12.4 节](04-roofline-costmodel-and-escape-hatch.md) |

## 本章小节目录

- [12.1 节：生产级 Triton→Linalg 中端避坑与规整 Pass](01-production-pipeline-and-loop-opt.md) `[本地已验证]`：系统梳理 8 大生产级中端工程模式（`ConvertScanOp` 顺序、`i1→i8` 防位打包陷阱、LLVM 22–24 `remove-dead-values` K 循环 bug、结构化/非结构化双轨、`DiscreteMaskAccess` 等），并给出完整的 [CoralLoopPtrCarryPass.cpp](../../examples/ch08/passes/CoralLoopPtrCarryPass.cpp) 源码与挂接步骤。
- [12.2 节：RVV 向量与 Zvt 矩阵深度代码生成优化](02-rvv-and-zvt-deep-opt.md) `[本地已验证]`：逐项解剖 5 大 RVV 向量优化（动态 LMUL、向量寄存器累加器 + 尾块 `tu`、`vsetvli` 尾预测省 ITCM、`vwmul`/`vnclip` 扩窄指令）与 5 大 Zvt 矩阵优化（离线 4D Pre-pack + `linalg.mmt4d`、`2×2` 多 tile 累加器复用、Epilogue 融合），附完整 [rvv_vec_acc_bench.c](../../examples/ch12/rvv_vec_acc_bench.c)、[check_ch12_rvv.py](../../examples/ch12/check_ch12_rvv.py) 与真实 LLVM 24 汇编实测（动态指令数 **−80.8%**）。
- [12.3 节：片上 DTCM 压峰、`AutoBlockify` 持久化核与自动 Ping-Pong 双缓冲](03-npu-dtcm-blockify-multibuffer.md) `[本地已验证]`：移植 `triton-ascend` 三大核心片上优化思想——`CoralSinkI1ProducersPass`（缩短 `i1` 生存期压低 DTCM 峰值）、`CoralAutoBlockifyPass`（固定物理核数持久化核消除小 Grid 启动开销）、`CoralAllocMultiCachePass`（自动 `[2×...]` Ping-Pong 双缓冲），并拆解 `DynamicCVPipeline` 同步墙与死锁检测机制，附完整 [CoralAscendOptPasses.cpp](../../examples/ch08/passes/CoralAscendOptPasses.cpp) 与 12-Pass 注册头文件 [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h)。
- [12.4 节：静态 Roofline 代价模型、自动调优剪枝与手写微核逃生舱](04-roofline-costmodel-and-escape-hatch.md) `[本地已验证]`：完整实现面向 CoralNPU 硬件参数的静态 Roofline 模型 [coral_costmodel.py](../../examples/ch08/coral_costmodel.py)（将 10 组 Zvt INT8 候选自动剪枝为 Top-2，提前拦下 OOM 配置），并详解 `BufferizableOpInterface`、`TritonToAnnotation`、手写微核逃生舱及 P0/P1/P2 工程落地路线图。

## 一键运行本章全部验证

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"

# 1. 编译校验全部 10 个 C++ Pass 文件（含本章 4 个新增 Pass，-std=c++20 -Wall -Wextra -Werror）
python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py --sdk "$sdk"

# 2. 运行 RVV 向量累加 + LMUL 真实 LLVM 24 汇编对比与指令计数门禁
python3 -B docs/codex/triton-coral/examples/ch12/check_ch12_rvv.py --sdk "$sdk"

# 3. 运行静态 Roofline 代价模型与 10->2 自动调优剪枝自检
python3 -B docs/codex/triton-coral/examples/ch08/coral_costmodel.py
```

## 导航

- 单核优化衔接：[8.6 节：单核编译器进阶优化总览与 IR 级入口内联](../ch08-single-core-coverage/06-single-core-optimizations.md)
- 上一章：[第 11 章：多核分层与执行优化](../ch11-multicore-memory/README.md)
- 开始本章：[12.1 节：生产级 Triton→Linalg 中端避坑与规整 Pass](01-production-pipeline-and-loop-opt.md)
- 返回：[全书总目录](../../README.md)
