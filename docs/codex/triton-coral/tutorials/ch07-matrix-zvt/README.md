# 第 7 章：单核矩阵语义与 Zvt（阶段 S8）

定义 Coral INT8 `tl.dot` 形状与类型契约，设计 `coral.tile_mma` 表示，对接固定 SDK 的 Zvt 指令生成并在 core0 验收矩阵与状态切换。

> **可运行性**：`examples/ch07/` 的方言编译检查可直接运行；G8 的正式验收需要锁定 SDK、`coralnpu` 与真实 Zvt 设备/RTL。
>
> **本章定位**：阶段号说明：原计划先多核后矩阵，调整顺序优先收口单核后保留了 `S8` 任务编号。`examples/ch07/` 提供基于固定 Zvt 叶微内核的 C 参考包装与反汇编验证。
>
> **实测补充（`compiler-1` + `coral-rvv-sim` RTL）**：在不改动 Zvt 硬件的前提下，通过 `Block2DDotLowering.cpp` 软件 2D 回退 + `CORAL_AOT_OPT=z -fno-unroll-loops` 已成功跑通**官方 `03-matrix-multiplication.py`（`16×16×16`）**（`done=1, max_err=0.00e+00, .text=5888 B <= 8 KiB ITCM, .bss=9096 B, 标量基线 `cycles=114051, insns=72366`；切为显式 RVV `vfmacc.vf` 外积累加后降至 **`cycles=66522, insns=48193`（1.71×，`.text` 仍为 `5888 B`）**）。并在 `driver.py` 加入了 ELF `.bss` 结尾动态防撞保护（避免 `0x12000` 覆盖 `.bss`）。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`CoralOptions` 的 dot 契约检查、`Coral` 方言（`coral.tile_mma`）与 Zvt Lowering（见 7.1–7.3）；
> - **仅供对照/独立验证的 `examples/ch07/`**：`check_coral_dialect.py`（TableGen + C++ 编译校验）与 `matmul.c`/`run.py`（Zvt ELF 反汇编对照）。

## 本章小节目录

- [7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）](00-zvt-basics.md) `[已验证]`：标量/RVV/Zvt 对比、6 个必懂名词、2×2 K-major 手算、DTCM 预算、逐行解析真实 `coral_zvt.S` 机器码与 6 大新手 FAQ。
- [7.1 节：提供 Coral 真实 dot 形状和类型契约](01-dot-contract.md) `[已验证]`：接入 `coral_min_dot_size`、`CoralOptions` 字段与 tile verifier，约束 INT8 矩阵下界。
- [7.2 节：实现 `coral` 目标计算方言与可验证的 `coral.tile_mma`](02-tile-representation.md) `[已验证]`：落地可编译的 `coral` 方言、Verifier 与两阶段 Lowering（已在 `compiler-1` `libtriton.so` 实测 `coral.tile_mma -> call @coral_zvt_accumulate_i8`）。
- [7.3 节：按固定 SDK 生成可执行的 Zvt 指令](03-zvt-instruction-gen.md) `[已验证]`：已通过 [coral_zvt.S](../../examples/ch07/coral_zvt.S) + [coral_zvt_host.c](../../examples/ch07/coral_zvt_host.c) + [test_zvt_codegen_e2e.py](../../examples/ch07/test_zvt_codegen_e2e.py) 在锁定 `llvm-zvt` 上编出真实 `10,600 B` RV32+Zvt ELF 并验证全部 10 条 Zvt/RVV 操作码。
- [7.4 节：验收 core0 矩阵、尾块与指令状态](04-single-core-matrix.md) `[待工程落地]`：注：官方 `coralnpu` 内置 Zvt RTL（`VME_CORE_MINI_AXI_VOPTS` `-DZVT_ON`），但默认 `coral-rvv-sim`（`build.py:142`）未开 `-DZVT_ON`，单核 RTL 上 `03-matmul` 通过 RVV `vfmacc.vf` 回退实测（`57,462` cycles）；完整 Zvt 在线 RTL 验收需支持 Zvt 解码的模拟器/硬件。

## 导航

- 上一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md)
