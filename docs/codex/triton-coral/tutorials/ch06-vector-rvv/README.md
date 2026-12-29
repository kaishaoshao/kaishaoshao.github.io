# 第 6 章：Triton 向量化与标准 RVV 1.0 三路线指令生成（阶段 S5）

> **本章目标**：彻底解决“只靠通用 LLVM 自动向量化发不出完整 RVV 1.0 指令、也跑不满 `VLEN=128` 算力”的问题。本章已按 **三路线混合架构（Route A / B / C）** 在 `compiler-1` 重新构建并完成 Live RTL 门禁实测（`5/5 PASS`，0 非法 `vfw*`，0 `e64`），且 **全部 C++ Pass、`collectives.c` 与端到端 RTL 门禁脚本已完整内嵌至 6.1–6.3 节**，可直接照着复现编译。

---

## 一、先回答核心问题：现在效果如何？能不能支持「大部分」RVV 生成？

**实测结论：对于 CoralNPU 实际启用的 `RV32IMF_Zve32f`（`VLEN=128`）算子主干，已经可以覆盖约 70%–80% 的常用指令族；距离“几乎全部 `Zve32f` 自动生成”还差 3 类清晰可补齐的缺口，以及 1 条硬件红线。**

### 1. CoralNPU `Zve32f` 指令族覆盖盘点

| 指令族 | 代表指令 | 当前覆盖情况 | 走哪条路线 / 缺口说明 |
| :--- | :--- | :---: | :--- |
| **配置** | `vsetvli`、`vsetivli` | **已自动生成** | Route A（`vsetvli`/`vsetivli`）、Route B（动态 `vsetvli`） |
| **连续访存** | `vle32.v`、`vse32.v`、`vse16.v` | **已自动生成** | Route A/B 已 Live RTL 通过 |
| **基础浮点 / 整型算术** | `vfadd/vfsub/vfmul/vfdiv/vfmacc/vfmax/vfmin`、`vadd/vsub/vmul/vand/vor/vxor/vsll/vsrl/vsra/vmax/vmin`（含 `.vx`/`.vf`/`.vi`） | **已自动生成** | Route A 经 LLVM 自动选指令（`vec_add` 实测 `199c`） |
| **归约（fp32 / i32）** | `vfredosum.vs`、`vfredusum.vs`、`vfredmax.vs`、`vfredmin.vs`、`vredsum.vs`、`vredmax.vs`、`vredmin.vs` | **已自动生成** | Route A（1D/2D、`LMUL=1/2/4`、`numAcc=1/2`）+ Route C 兜底 |
| **位/无符号归约（u32）** | `vredmaxu.vs`、`vredminu.vs`、`vredand.vs`、`vredor.vs`、`vredxor.vs` | **仅叶子库** | Route C `collectives.c` 已验证编码，尚未接通 Triton 主线自动降级 |
| **扫描 / 查找 / 掩码选择 / 窄化** | `vslideup.vi`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx` | **MLIR 级已自动生成** | Route B `CoralRvvIntrinsicsPass` 已 Live RTL 通过（`530c`）；**缺口**：`BlockLowering` 尚未自动重定向 `tl.cumsum`/`tl.argmax` 调用 |
| **排列 / 压缩 / 索引生成** | `vrgather.vv`、`vcompress.vm`、`vslidedown.vx`、`viota.m`、`vid.v` | **待扩展（易补）** | `vslidedown.vx` 已在 `collectives.c`；其余可直接扩进 Route B |
| **整型扩宽 / 饱和算术 / 近似倒数** | `vwadd/vwmul/vwmacc`、`vsadd/vssub/vnclipu`、`vfrec7/vfrsqrt7` | **待扩展（易补）** | CoralNPU 支持整型扩宽与饱和，按需扩进 Route B / 第 9 章 |
| **BF16 向量 / 分段跨步访存** | `vfncvtbf16`/`vfwcvtbf16`/`vfwmaccbf16`、`vlseg/vsseg`、`vluxei/vsuxei` | **待工程落地** | 分别对应 BF16 推理与转置/AoS 内存布局 |
| **浮点扩宽 & 64-bit 元素** | **`vfwadd/vfwsub/vfwmul/vfwmacc`**、**`e64`** | **硬件不支持（红线）** | `RvvDecode.scala` 译码期 trap；本章 pass 已内置拦截护栏 |

> **关键认知**：并不是“只能走 LLVM 自动向量化后端”。工业级 RVV 编译器（IREE、Buddy-MLIR）都采用 **三路线混合架构**：常规算术/归约走 Route A，LLVM 选不出来的 RVV 特色指令走 Route B（`llvm.intr.riscv.*`），只有极端热点微内核或兜底函数才放 Route C（`<riscv_vector.h>`）。

---

## 二、三路线架构总览（Route A / B / C）

| 路线 | 实现方式 | 本章完整代码所在小节 | 优势 / 边界 |
| :--- | :--- | :--- | :--- |
| **Route A：MLIR `vector` → LLVM** | `linalg.vectorize` + `CoralReduceToRvvPass`（1D/2D、可配 `LMUL` 与双累加器 `numAcc`）→ 共享 32-bit `LLVMTypeConverter` + `Lower1DConstantMaskToArith` | [6.1 节](01-vlen-vectorization.md) | 复用 LLVM 寄存器分配与调度；**覆盖面有限**，发不出 `vslideup`、`vfirst.m`、`vmerge`、`vnclip` 等特色指令 |
| **Route B：MLIR → `llvm.intr.riscv.*`** | `CoralRvvIntrinsicsPass` 在 MLIR 中直接发射可伸缩 `<vscale x 2*LMUL x T>` RVV LLVM Intrinsics，仍由 LLVM 做寄存器分配与调度 | [6.2 节](02-reduce-scan.md) | **精准命中 RVV 特色指令**，无需维护汇编/寄存器分配器；支持任意长度 strip-mining 动态尾块 |
| **Route C：`<riscv_vector.h>` C 微内核 / 兜底库** | `BlockLowering` 调用预编译叶子库 `collectives.c`（以及第 7 章 `coral_zvt.S`） | [6.2 节](02-reduce-scan.md) | 峰值可控；但难与周围 Triton 算子融合，小行宽频繁水平归约有 `+1.5%–5.8%` 额外开销 |

```mermaid
flowchart TD
    A["Triton Kernel / MLIR Module"] --> B{"算子形态"}
    B -->|1D/2D 仿射逐元素与规约| C["Route A: CoralReduceToRvvPass + RVVVectorizePipeline<br/>(LMUL=1/2/4, numAcc=1/2, fastMathReduce)"]
    B -->|scan / argmax / where / quant| D["Route B: CoralRvvIntrinsicsPass<br/>(scalable llvm.intr.riscv.*)"]
    B -->|未结构化 / 兜底微内核| E["Route C: BlockLowering -> collectives.c"]
    C --> F["共享 32-bit LLVMTypeConverter + Lower1DConstantMaskToArith"]
    D --> G["LLVM 寄存器分配 / 指令调度 (llc)"]
    F --> G
    E --> H["clang -march=rv32imf_zicsr_zve32f_zvl128b -O2"]
    G --> I["CoralNPU Zve32f 标准 RVV 1.0 ELF (0 vfw*, 0 e64)"]
    H --> I
```

---

## 三、让向量化「更快」的 6 个方法（CoralNPU `VLEN=128` 实测指引）

| 优先级 | 方法 | 原理 | 状态与实测收益 |
| :---: | :--- | :--- | :--- |
| **1** | **提高 `LMUL`（`m1`→`m2`→`m4`）+ 双累加器展开（`numAcc=2`）** | `VLEN=128`、`e32` 下 `m1` 仅 4 个 lane，大量寄存器闲置；提高 `LMUL` 并用 2 路独立累加器隐藏 `vfadd.vv`/`vadd.vv` RAW 流水线延迟（注意勿溢出 32 KiB DTCM） | **已实现并在 RTL 实测**：`N=256 f32 sum` 从 **`1116c` 降到 `818c`（`m2, acc=2`, −26.7%）/ `817c`（`m4, acc=1`, −26.8%）** |
| **2** | **暴露 `fastMathReduce`（`vfredusum.vs` vs `vfredosum.vs`）** | `reassociateFPReductions=false` 强制发射串行 IEEE-754 `vfredosum.vs`；开启 `fast_math_reduce=True` 允许发射无序归约 `vfredusum.vs` | **已实现并在 RTL 实测**：`m4, acc=2, fast_math=True` 达 **`808c`（−27.6%，1.38× vs `m1`）**；默认保持严格模式给精度门禁 |
| **3** | **动态 `vsetvli` + `ta/tu` 取代定长 `maskedload`** | Route B 已全程使用 `<vscale x 2*LMUL x T>` + `vsetvli`，无需 `create_mask + maskedload + passThru` 尾块分支；同时天然适配不同 `VLEN` | **Route B 已实现**（4 算子合并 Live RTL 仅 **`530c`**）；Route A 可逐步迁移到 scalable |
| **4** | **`linalg` 级算子融合（减少 DTCM 往返）** | `softmax` / `layernorm` 的瓶颈往往在多次读写 DTCM；把 `elementwise + reduce` 融在向量寄存器里（见第 8 章 `CoralElementwiseFusion`） | 第 8 章主线覆盖 |
| **5** | **对齐 `SEW/LMUL` 减少 `vsetvli` 切换 + 善用 `.vx`/`.vf`** | 同段循环内连续排布同位宽指令；标量操作数直接用 `vadd.vx`/`vfmacc.vf`，省掉广播 `vfmv.v.f` | Route B `cumsum` 已自动生成 `vadd.vx` / `vslideup.vi` |
| **6** | **保证 Unit-Stride 布局（衔接第 5 章）** | 第 5 章 `tts`→`linalg` 暴露连续内存，确保生成高速 `vle32.v`/`vse32.v` 而非 `vlse32.v` 或标量循环 | 第 5 章 + `vec_add` 实测 `199c` |

---

## 本章小节目录（3 节线性主线，全部内嵌完整源码）

- [6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级](01-vlen-vectorization.md) `[已验证]`：完整内嵌 `CoralReduceToRvvPass.cpp` 与 `RVVVectorizePipeline.cpp`，讲清 1D/2D、`numAcc=2`、`Lower1DConstantMaskToArith`、`fastMathReduce` 与 `Zve32f` 支持/trap 矩阵。
- [6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核](02-reduce-scan.md) `[已验证]`：完整内嵌 `CoralRvvIntrinsicsPass.cpp` 与 `collectives.c`，展示真实 `vslideup.vi`/`vmseq.vx`/`vfirst.m` 汇编与小行宽周期教训。
- [6.3 节：接入 `libtriton.so`、三路线 Live RTL 实测与周期对比验收](03-rvv-acceptance.md) `[已验证]`：`CMakeLists.txt`/`triton_coral.cc` 接线、完整内嵌 `test_rvv_auto_codegen_e2e.py`（**5/5 PASS**）、`N=256` 真实 RTL 周期基准表、官方 `01-vector-add.py` 与 `check_rvv_codegen.py` 严格编译门禁。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
