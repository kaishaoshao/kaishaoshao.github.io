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

## 本章 Zvt 指令生成原理总览（必读）

> **核心问题**：LLVM 24 的通用循环向量化器**不会**把普通三重循环自动变成 `vtmms.tvv` / `vtfmm.tvv` 矩阵指令。Triton-Coral 是如何从高层 `tl.dot` / `linalg.matmul` 一步步落到真实 Zvt 机器码的？

### 1. 端到端下降与串联链路（`CORAL_ENABLE_ZVT=1`，`a340cda660`）

```mermaid
flowchart TD
    A["linalg.matmul (bufferized, 16x32xi8 x 32x16xi8 -> 16x16xi32)"] --> B["LinalgToCoralTilePass (形状/布局/无别名校验)"]
    B --> C["coral.tile_mma (高层矩阵计算方言)"]
    C --> D["CoralTileToDeviceCallPass"]
    D --> E["func.call @coral_zvt_accumulate_i8"]
    E --> F["coral_zvt_host.c (行主序 -> K-major 打包)"]
    F --> G["coral_zvt.S (真实 Zvt 微内核汇编)"]
    G --> H["clang -march=rv32imf_..._zvtbase_..._zvti8i32mm_zvtf32f32mm + ld.lld"]
    H --> I["RV32+Zvt ELF (msetmtype / msettn / vtzero / vtmms.tvv / vtmv.v.t / vtdiscard)"]
```

### 2. 四条核心原理

1. **为什么需要专门的 `coral.tile_mma` 方言？**
   - 矩阵乘累加（`16×32×16` `i8->i32` 或 `16×16×16` `f16->f32`）有严格的**硬件 tile 契约**和**累加器无别名约束**（允许 `A == B` 自乘，但严格禁止输出 `C` 与 `A`/`B` 共享底层缓冲）；
   - `LinalgToCoralTilePass` 先穿透 `subview`/`cast`/`reshape` 做根缓冲别名分析，验证合法后才把 `linalg.matmul` 提升为单一语义原语 `coral.tile_mma`，避免后续优化 Pass 把矩阵结构打散成标量循环。
2. **为什么采用“MLIR 降级 → C 打包 + 汇编微内核”两阶段方案？**
   - 上游 `coralnpu` 官方 `zvt.c` 对指令序列和状态寄存器有极严格的硬件时序要求：必须连续配置 `msetmtype`（`16417, 18` 或 `16419, 256`）→ `msettn zero, t1`，**中间不能插入 `vsetvli`**，且需要 K-major 打包后的 `A`/`B` 供 `vtmms.tvv` / `vtfmm.tvv` 沿 `K` 维度步进；
   - 因此 `CoralTileToDeviceCallPass` 先将 `coral.tile_mma` 降为明确的外部调用 `@coral_zvt_accumulate_i8`，再由 `coral_zvt_host.c` 负责 K-major 重排、`coral_zvt.S` 精确输出官方对齐的 Zvt 指令序列（未来若要跳过 C 包装，只需替换这一条 `OpRewritePattern`）。
3. **真实 Zvt 汇编微内核的 6 步指令状态机（`coral_zvt.S`）**：
   1. `msetmtype t0, t1` + `msettn zero, t1`：配置矩阵 tile 形状与元素位宽（INT8→INT32 或 FP32）；
   2. `vtzero mt0`：清零硬件 tile 累加寄存器 `mt0`；
   3. `vle8.v` / `vle32.v`：从 DTCM 把 K-major 打包后的 `A`、`B` 子块载入向量寄存器 `v8`/`v16`；
   4. `vtmms.tvv mt0, v8, v16`（INT8）或 `vtfmm.tvv mt0, v8, v16`（FP32）：执行硬件矩阵外积累加；
   5. `vtmv.v.t v4, t2` + `vse32.v`（行步长 `+64 B`，LMUL=4 占 `v4–v7`）：把 `mt0` 按行搬回向量寄存器并写回 DTCM；
   6. `vtdiscard`：显式释放/丢弃 tile 状态，确保与后续 RVV/标量指令状态干净隔离。
4. **如何做到默认不破坏 `coral-rvv-sim` 回归？**
   - `CORAL_ENABLE_ZVT` 默认为 `0`（走 `Block2DDotLowering.cpp` 的 **RVV `vfmacc.vf` 回退路径**，在单核 `coral-rvv-sim` 上实测 `03-matmul` `16×16×16` **`57,462` cycles / `max_err=0.00e+00`**）；
   - 显式设 **`CORAL_ENABLE_ZVT=1`** 时，`compiler.py` 才切换 `-march=..._zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm`、在 `make_llir()` 串入 `LinalgToCoralTile → CoralTileToDeviceCall`，并在 `make_elf()` 自动编译链接 `coral_zvt.S` + `coral_zvt_host.c`（`L07/test_zvt_codegen_e2e.py` **5/5 PASS**）。

### 3. 三层现状对照（严格区分“已自动”与“仍待补”）

| 层次 | 当前状态 | 说明 |
| :--- | :--- | :--- |
| **Pass 串联（`linalg.matmul` → `coral.tile_mma` → `call`）** | `[已验证]` | `CORAL_ENABLE_ZVT=1` 已串入 `triton_coral.cc` 与 `compiler.py` |
| **真实 Zvt ELF 机器码与指令编码校验** | `[已验证]` | `coral_zvt.S` + `llvm-zvt` 产出 `10,600 B` ELF，全部 10 条 Zvt/RVV 操作码与官方 `zvt.c` 对齐 |
| **裸指针 ABI 桥接与在线 Zvt RTL 执行** | **待收尾（P2）** | `addCoralStandardLLVM` 尚未开 `useBarePtrCallConv = true`；在线 RTL 仿真需带 `--vme`/`-DZVT_ON` 的 `smoke_die_vme`（默认 `coral-rvv-sim` 不解码 Zvt） |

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
