# 第 6 章：Triton 向量化与标准 RVV 1.0 三路线指令生成（阶段 S5）

> **本章目标**：彻底解决“只靠通用 LLVM 自动向量化发不出完整 RVV 1.0 指令、也跑不满 `VLEN=128` 算力”的问题。本章已按 **三路线混合架构（Route A / B / C）** 在 `compiler-1` 重新构建并完成 Live RTL 门禁实测（`5/5 PASS`，0 非法 `vfw*`，0 `e64`）。

---

## 一、先回答两个核心问题

### 1. 第 6 章只能走 LLVM 自动向量化后端吗？

**不是，也不应该。** 工业级 RVV 编译器（如 IREE、Buddy-MLIR）都不会“自己重写汇编后端”，也不会“只靠通用 `vector` 方言碰运气让 LLVM 选指令”，而是采用 **三路线混合架构**：

| 路线 | 实现方式 | 本章文件 | 自动生成的标准 RVV 1.0 指令 | 优势 / 边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Route A：MLIR `vector` → LLVM** | `linalg.vectorize` + `CoralReduceToRvvPass`（1D/2D、可配 `LMUL` 与双累加器 `numAcc`）→ 共享 32-bit `LLVMTypeConverter` | [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)<br>[CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp) | `vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`、`vfadd.vv`/`vadd.vv`/`vfmacc.vf`、`vfredosum.vs`/`vfredusum.vs`、`vfred{max,min}.vs`、`vred{sum,max,min}.vs` | 复用 LLVM 寄存器分配与调度；**覆盖面有限**，发不出 `vslideup`、`vfirst.m`、`vmerge`、`vnclip` 等特色指令 |
| **Route B：MLIR → `llvm.intr.riscv.*`** | 新增 `CoralRvvIntrinsicsPass`，在 MLIR 中直接发射可伸缩 `<vscale x 2*LMUL x T>` RVV LLVM Intrinsics，仍由 LLVM 做寄存器分配与调度 | [CoralRvvIntrinsicsPass.cpp](../../examples/ch06/CoralRvvIntrinsicsPass.cpp) | 动态 `vsetvli`、`vle32.v`、**`vslideup.vi`**（`cumsum`）、`vadd.vv/vx`、**`vmseq.vx` + `vfirst.m`**（`argmax`/`find_eq`）、**`vmerge.vvm`**（掩码选择）、**`vnclip.wx` + `vse16.v`**（量化窄化） | **精准命中 RVV 特色指令**，不用维护汇编/寄存器分配器；支持任意长度 strip-mining 动态尾块 |
| **Route C：`<riscv_vector.h>` C 微内核 / 兜底库** | `BlockLowering` 遇到未结构化算子时调用预编译叶子库 `collectives.c`（以及第 7 章 `coral_zvt.S`） | [collectives.c](../../examples/ch06/collectives.c)<br>[BlockRvvLowering.cpp](../../examples/ch06/BlockRvvLowering.cpp) | `u32` `vred{maxu,minu,and,or,xor}.vs`、并列 `argmax`/`argmin`、兜底 `vfred*/vred*` | 峰值最稳；但难与周围 Triton 算子自动融合，小行宽频繁水平归约反而会有 `+1.5%–5.8%` 额外开销 |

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

### 2. 怎么支持生成「更多」RVV 指令？（本章已落地的 4 条改造）

1. **放开 `CoralReduceToRvvPass` 维度限制**：从仅支持 `1D (dim=0)` 升级为支持 **`1D` + `2D` 最内层轴（`dim=1`）**，覆盖 `softmax`/`layernorm` 行归约场景；
2. **补齐 Route B `CoralRvvIntrinsicsPass`**：把标准 MLIR `vector` 方言不好表达、LLVM 自动选不出来的 `vslideup.vi`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx`、`vse16.v` 直接通过 `llvm.call_intrinsic` 自动生成；
3. **修复 LLVM 24 折叠尾块 bug**：新增 `Lower1DConstantMaskToArith`，解决 `canonicalizer` 把静态尾块 `vector.create_mask(k)` 折叠成 `vector.constant_mask [k]` 后 `CoralRV32VectorToLLVMPass` 报 `failed to legalize` 的真实问题（`N=251` 实测抓出并修复）；
4. **内置 `Zve32f` 硬件合法性护栏**：在 `CoralLinalgVectorizePass` 与 `CoralReduceToRvvPass` 中统一拦截 `elemBits > 32`（`e64`）与浮点头扩宽 `vfw*`，防止 `RvvDecode.scala` trap。

---

## 二、让向量化「更快」的 6 个方法（CoralNPU `VLEN=128` 实测指引）

| 优先级 | 方法 | 原理 | 状态与实测收益 |
| :---: | :--- | :--- | :--- |
| **1** | **提高 `LMUL`（`m1`→`m2`→`m4`）+ 双累加器展开（`numAcc=2`）** | `VLEN=128`、`e32` 下 `m1` 仅 4 个 lane，大量寄存器闲置；提高 `LMUL` 并用 2 路独立累加器隐藏 `vfadd.vv`/`vadd.vv` RAW 流水线延迟（注意勿溢出 32 KiB DTCM） | **已实现并在 RTL 实测**：`N=256 f32 sum` 从 **`1116c` 降到 `818c`（`m2, acc=2`, −26.7%）/ `817c`（`m4, acc=1`, −26.8%）** |
| **2** | **暴露 `fastMathReduce`（`vfredusum.vs` vs `vfredosum.vs`）** | `reassociateFPReductions=false` 强制发射串行 IEEE-754 `vfredosum.vs`；开启 `fast_math_reduce=True` 允许发射无序归约 `vfredusum.vs` | **已实现并在 RTL 实测**：`m4, acc=2, fast_math=True` 达 **`808c`（−27.6%，1.38× vs `m1`）**；默认保持严格模式给精度门禁 |
| **3** | **动态 `vsetvli` + `ta/tu` 取代定长 `maskedload`** | Route B 已全程使用 `<vscale x 2*LMUL x T>` + `vsetvli`，无需 `create_mask + maskedload + passThru` 尾块分支；同时天然适配不同 `VLEN` | **Route B 已实现**（4 算子合并 Live RTL 仅 **`530c`**）；Route A 可逐步迁移到 scalable |
| **4** | **`linalg` 级算子融合（减少 DTCM 往返）** | `softmax` / `layernorm` 的瓶颈往往在多次读写 DTCM；把 `elementwise + reduce` 融在向量寄存器里（见第 8 章 `CoralElementwiseFusion`） | 第 8 章主线覆盖 |
| **5** | **对齐 `SEW/LMUL` 减少 `vsetvli` 切换 + 善用 `.vx`/`.vf`** | 同段循环内连续排布同位宽指令；标量操作数直接用 `vadd.vx`/`vfmacc.vf`，省掉广播 `vfmv.v.f` | Route B `cumsum` 已自动生成 `vadd.vx` / `vslideup.vi` |
| **6** | **保证 Unit-Stride 布局（衔接第 5 章）** | 第 5 章 `tts`→`linalg` 暴露连续内存，确保生成高速 `vle32.v`/`vse32.v` 而非 `vlse32.v` 或标量循环 | 第 5 章 + `vec_add` 实测 `199c` |

---

## 三、能力边界总览（诚实区分 3 层）

1. **已从 Triton/MLIR 自动生成并 Live RTL 验证（`L06` 5/5 PASS）**：
   - Route A：`vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`、`vfadd.vv`/`vadd.vv`/`vfmacc.vf`、`vfredosum.vs`/`vfredusum.vs`/`vfred{max,min}.vs`、`vred{sum,max,min}.vs`（1D、2D 最内层轴、非整除尾块 `N=251`）；
   - Route B：`vsetvli`、`vle32.v`/`vse32.v`/`vse16.v`、`vslideup.vi`、`vadd.vv`/`vadd.vx`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx`。
2. **仅 Route C 叶子库覆盖 / 后续章节接通**：`u32` `vred{maxu,minu,and,or,xor}.vs`（已在 `collectives.c`）、`BF16` 转换向量、完整 `tl.dot` Zvt（第 7 章）、超越函数 `coral_libm.c`（第 8 章）。
3. **硬件不支持（`RvvDecode.scala` 译码期 trap）**：所有浮点扩宽 **`vfwadd/vfwsub/vfwmul/vfwmacc`** 与 **`e64`**（`Zve32f` 仅限 ≤32-bit 元素）。

---

## 本章小节目录（重构为 3 节线性主线）

- [6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级](01-vlen-vectorization.md) `[已验证]`：`CoralReduceToRvvPass.cpp`（1D/2D + `numAcc=2` + `Zve32f` 护栏）+ `RVVVectorizePipeline.cpp`（`Lower1DConstantMaskToArith` + `fastMathReduce` + 共享 32-bit `LLVMTypeConverter`）+ CoralNPU 支持/非法 RVV 指令表。
- [6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核](02-reduce-scan.md) `[已验证]`：`CoralRvvIntrinsicsPass.cpp`（`cumsum` `vslideup.vi`、`find_eq` `vmseq.vx+vfirst.m`、`select_eq` `vmerge.vvm`、`nclip` `vnclip.wx+vse16.v`），以及与 Route C `collectives.c` 的对比和小行宽周期教训。
- [6.3 节：接入 `libtriton.so`、三路线 Live RTL 实测与周期对比验收](03-rvv-acceptance.md) `[已验证]`：`CMakeLists.txt`/`triton_coral.cc` 接线、`test_rvv_auto_codegen_e2e.py` **5/5 PASS**、`N=256` 真实 RTL 周期基准表、官方 `01-vector-add.py` 与 `check_rvv_codegen.py` 严格编译门禁。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
