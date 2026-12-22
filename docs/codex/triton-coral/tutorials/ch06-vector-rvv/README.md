# 第 6 章：向量归约、前缀扫描与 RVV 指令生成（阶段 S5）

围绕目标物理 VLEN 与动态 VL 建立向量化语义，实现 `sum`/`min`/`max`/`umin`/`umax`/`and`/`or`/`xor`、FP32 有序归约、向量化并列 `argmax`/`argmin` 与整数前缀扫描，并将真实设备 RVV 指令证据与 CoralNPU 硬件支持矩阵纳入验收。

> **可运行性**：`examples/ch06/check_rvv_codegen.py` 可直接在锁定 LLVM 24 SDK 下验证 **18 条真实 RVV 1.0（`Zve32f`）指令**、`collectives.o + entry.o` 无冲突静态链接、两份 C++ MLIR Pass（`-std=c++20 -Wall -Wextra -Werror`）以及统一 32-bit `index` 的 MLIR → RV32V 降级；若安装支持 RVV 1.0 的 QEMU 7.2+，还可运行 `examples/ch06/run.py`（`-DCORAL_STANDALONE_FIXTURE`）完成 `VLEN=128/256` 共 22 项检查。
>
> **真实 RTL ISA 说明**：虽然 `coralnpu` 仓库顶层 README 仍写着旧的 `Zve32x`，但核对 `hdl/chisel/src/coralnpu/flags.bzl` 后确认 `rvv_core_mini_axi_sim`（`coral-rvv-sim`）实际以 **`-DVLEN_128 -DZVE32F_ON --enableRvv=True --enableFloat=True --enableZfbfmin=True --enableVectorBf16=True`** 构建（支持单精度向量浮点，宽化浮点 `vfw*` 仍在译码期 trap）。完整支持/非法清单见 [6.3 节指令映射表](03-rvv-instructions.md#coralnpu-真实支持-vs-非法-rvv-指令映射总表)。
>
> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`start.S`（开启 `mstatus.VS`，`0x6600`）、`compiler.py`（追加 `_zve32f_zvl128b`）、`RVVVectorizePipeline.cpp`、`CoralReduceToRvvPass.cpp` 与无 `kernel_entry` 冲突的 `collectives.c`（见 6.1–6.2）；
> - **仅供对照/独立验证的 `examples/ch06/`**：`collectives.c`（纯叶函数库，传 `-DCORAL_STANDALONE_FIXTURE` 时才启用独立测试 `kernel_entry`）与 `check_rvv_codegen.py`（18 指令编码 + C++ 编译 + 链接自检）。

## 本章小节目录

- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](01-vlen-vectorization.md) `[待工程落地]`：区分逻辑 `BLOCK`、物理 `VLEN`、`vl` 与逐 lane 掩码，修复 LLVM 24 统一 32-bit `index` 的 `CoralRV32VectorToLLVMPass`。
- [6.2 节：实现归约、向量化并列 argmax/argmin 与整数扫描](02-reduce-scan.md) `[待工程落地]`：提供可安全静态链接的 `collectives.c` 设备叶函数库（`vmseq.vx + vfirst.m`、整数全集 + `zve32f` 浮点归约）与修正版 `CoralReduceToRvvPass.cpp`。
- [6.3 节：把设备指令证据与硬件支持矩阵纳入累计验收](03-rvv-instructions.md) `[待工程落地]`：补齐 CoralNPU 真实支持 vs 非法 RVV 指令映射总表，验证 18 条 RVV 指令、无冲突链接与 G5 指令轨迹门禁。
- [6.4 节：用 RVV 跑通 Triton 官方 `01-vector-add.py`（端到端收官）](04-official-vector-add-rvv.md) `[待工程落地]`：提供独立脚本 `examples/ch06/official_vector_add_rvv.py`，在 `coral-rvv-sim` 上对照标量 RV32F（`fadd.s`）与 RVV 1.0（`vfadd.vv`）完成官方源码闭环。
- [6.5 节：自动向量化完全指南（三条路径、目录分层与 `vfmacc.vf` 实战）](05-auto-vectorization-guide.md) `[本地已验证]`：对比 `BlockRvvLowering` / `RVVVectorizePipeline` / LLVM `LoopVectorize` 三条路径，给出 7 个官方算子反汇编画像、`03-matmul` `vfmacc.vf`（**1.71×**）实战与 `third_party/coral/lib/` 推荐分层。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
