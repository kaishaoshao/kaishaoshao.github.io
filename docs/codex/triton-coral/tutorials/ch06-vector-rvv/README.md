# 第 6 章：Triton 向量化与标准 RVV 1.0 三路线指令生成（阶段 S5）

> **本章目标**：彻底解决“只靠通用 LLVM 自动向量化发不出完整 RVV 1.0 指令、也跑不满 `VLEN=128` 算力”的问题。本章采用 **三路线混合架构（Route A / B / C）**，把原先遗留的 3 类缺口全部在 `compiler-1` 落地并通过 **`7/7` Live RTL 门禁**（0 非法 FP32→FP64 `vfw*`，0 `e64`），并拆分为 **6 篇轻量单主题小节**（每篇最多内嵌 1 个主源码文件）。

---

## 一、三套方案对比（只能走 LLVM 后端吗？）

**不是，也不应该。** 工业级 RVV 编译器（如 IREE、Buddy-MLIR）既不“重写汇编后端”，也不“只靠通用 `vector` 方言碰运气让 LLVM 选指令”，而是组合以下 **三套方案**：

| 方案 | 实现方式 | 能发哪些标准 RVV 1.0 指令 | 优点 / 边界 | 对应小节 |
| :--- | :--- | :--- | :--- | :---: |
| **Route A：MLIR `vector` → LLVM 自动选指令** | `linalg.vectorize` + `CoralReduceToRvvPass`（1D/2D、可配 `LMUL` 与双累加器）→ 共享 32-bit `LLVMTypeConverter` | `vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`、`vfadd.vv`/`vadd.vv`/`vfmacc.vf`、`vfredosum.vs`/`vfredusum.vs`/`vfred{max,min}.vs`、`vred{sum,max,min}.vs` | 复用 LLVM 寄存器分配与调度；**覆盖面有限**，发不出 `vslideup`、`vfirst.m`、`vmerge`、`vnclip` 等特色指令 | [6.1](01-vector-pipeline.md)<br>[6.2](02-reduce-loop.md) |
| **Route B：MLIR 直接发射 `llvm.intr.riscv.*`**（**核心主力**） | `CoralRvvIntrinsicsPass` 把特色算子直接降为可伸缩 `<vscale x 2*LMUL x T>` RVV Intrinsics，仍由 LLVM 做寄存器分配与调度 | 动态 `vsetvli`、`vslideup.vi`、`vslidedown.vx`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vrgather.vv`、`vmsgt.vi`、`vcompress.vm`、`vid.v`、`viota.m`、`vwadd/vwmul/vwmacc`、`vsadd`、`vnclip/vnclipu`、`vfrec7/vfrsqrt7`、`vluxei32/vsuxei32` | **精准命中 RVV 特色指令**，不用维护汇编/寄存器分配器；支持任意长度 strip-mining 动态尾块 | [6.3](03-rvv-intrinsics.md) |
| **Route C：`<riscv_vector.h>` C 微内核 / 兜底库** | `BlockLowering` 分派 `collectives.c` 与 `rvv_bf16_seg.c` | `u32` 位归约 `vred{maxu,minu,and,or,xor}.vs`、`vlseg2e32/vsseg2e32`、BF16 `vfncvtbf16/vfwcvtbf16/vfwmaccbf16` | 峰值可控、适合 tuple/扩展指令；但难与周围算子自动融合，小行宽频繁水平归约会有 `+1.5%–5.8%` 额外开销 | [6.4](04-leaf-kernels.md) |

```mermaid
flowchart TD
    A["Triton Kernel / MLIR Module"] --> B{"算子形态"}
    B -->|1D/2D 仿射逐元素与规约| C["Route A: CoralReduceToRvvPass + RVVVectorizePipeline<br/>(LMUL=1/2/4, numAcc=1/2, fastMathReduce)"]
    B -->|tl.cumsum / tl.argmax / 13 种特色原语| D["Route B: BlockLowering -> CoralRvvIntrinsicsPass<br/>(scalable llvm.intr.riscv.*, 26 opcodes)"]
    B -->|u32 位归约 / vlseg2 / BF16 扩展| E["Route C: collectives.c + rvv_bf16_seg.c"]
    C --> F["共享 32-bit LLVMTypeConverter + Lower1DConstantMaskToArith"]
    D --> G["LLVM 寄存器分配 / 指令调度 (llc)"]
    F --> G
    E --> H["clang -march=rv32imf_zicsr_zve32f_zvl128b[_zvfbfmin_zvfbfwma] -O2"]
    G --> I["CoralNPU 标准 RVV 1.0 ELF (0 非法 vfw*, 0 e64)"]
    H --> I
```

---

## 二、CoralNPU RVV 1.0 指令族覆盖盘点（`63aff6ea2a` Live RTL）

| 指令族 | 代表指令 | 状态 | 实现路线 |
| :--- | :--- | :---: | :--- |
| **配置与连续访存** | `vsetvli` / `vsetivli`、`vle32.v` / `vse32.v` / `vse16.v` | `[已验证]` | Route A / B |
| **基础浮点 / 整型算术** | `vfadd/vfsub/vfmul/vfdiv/vfmacc/vfmax/vfmin`、`vadd/vsub/vmul/vand/vor/vxor/vsll/vsrl/vsra/vmax/vmin` | `[已验证]` | Route A（`vec_add` **`199c`**） |
| **归约（fp32 / i32）** | `vfredosum.vs`、`vfredusum.vs`、`vfred{max,min}.vs`、`vred{sum,max,min}.vs` | `[已验证]` | Route A（1D/2D）+ Route C 兜底 |
| **归约（u32 / 位运算）** | `vredmaxu.vs`、`vredminu.vs`、`vredand.vs`、`vredor.vs`、`vredxor.vs` | `[已验证]` | `BlockLowering` → Route C `collectives.c` |
| **Triton `tl.cumsum` / `tl.argmax` / `tl.argmin`** | `vslideup.vi`、`vmseq.vx` + `vfirst.m` | `[已验证]` | `BlockLowering` → Route B（**`910c` / `629c`**） |
| **扫描 / 查找 / 选择 / 排列 / 压缩 / 索引** | `vslideup.vi`、`vslidedown.vx`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vrgather.vv`、`vmsgt.vi`、`vcompress.vm`、`vid.v`、`viota.m` | `[已验证]` | Route B（13 原语 / 26 操作码 **`765c`**） |
| **整型扩宽 / 饱和窄化 / 倒数近似** | `vwadd.vv`、`vwmul.vv`、`vwmacc.vv`、`vsadd.vv`、`vnclip.wx`、`vnclipu.wx`、`vfrec7.v`、`vfrsqrt7.v` | `[已验证]` | Route B（全部 Live exact） |
| **分段 / 索引访存 & BF16** | `vluxei32/vsuxei32`（Route B）；`vlseg2e32/vsseg2e32`、`vfncvtbf16/vfwcvtbf16/vfwmaccbf16`（Route C） | `[已验证]` | Route B + `rvv_bf16_seg.c`（**`201c`**） |
| **浮点扩宽 & 64-bit 元素** | **`vfwadd/vfwsub/vfwmul/vfwmacc`**、**`e64`** | **硬件 trap** | `RvvDecode.scala` 红线；Pass 已内置护栏 |

---

## 三、让向量化「更快」的 6 个方法（CoralNPU `VLEN=128` 实测指引）

| 优先级 | 方法 | 原理 | 实测收益 |
| :---: | :--- | :--- | :--- |
| **1** | **提高 `LMUL`（`m1`→`m2`→`m4`）+ 双累加器 `numAcc=2`** | 隐藏 `vfadd.vv`/`vadd.vv` RAW 流水线延迟，充分利用 32 个向量寄存器 | `N=256 f32 sum`：**`1117c → 819c`（`m2,acc=2`）/ `818c`（`m4,acc=1`）** |
| **2** | **暴露 `fastMathReduce`（`vfredusum.vs`）** | 默认 `False` 严格 IEEE-754 `vfredosum.vs`；开启 `True` 允许无序归约 | `m4, acc=2, fast_math=True`：**`809c`（`1.38×` vs `m1`）** |
| **3** | **动态 `vsetvli` + `ta/tu` 取代定长 `maskedload`** | Route B 使用 `<vscale x 2*LMUL x T>`，省去尾块分支 | 13 原语合并 Live RTL 仅 **`765c`** |
| **4** | **`linalg` 级算子融合（减少 DTCM 往返）** | 把 `elementwise + reduce` 融在寄存器里（见第 8 章） | 第 8 章主线覆盖 |
| **5** | **对齐 `SEW/LMUL` 减少 `vsetvli` 切换 + `.vx`/`.vi`** | 同段循环对齐位宽，标量/立即数避免 `vfmv.v.f` 广播 | LLVM 已自动发 `vslideup.vi` / `vmsgt.vi` / `vadd.vx` |
| **6** | **保证 Unit-Stride 布局（衔接第 5 章）** | 生成高速 `vle32.v`/`vse32.v`，而非跨步或标量循环 | `vec_add` 实测 **`199c`** |

---

## 本章小节目录（6 篇轻量线性主线）

- [6.1 节：路线 A① — 统一 RV32V 向量化管线与 LLVM 24 两大坑修复](01-vector-pipeline.md) `[已验证]`：内嵌 `RVVVectorizePipeline.cpp` + `Zve32f` 支持/trap 矩阵。
- [6.2 节：路线 A② — 1D/2D 归约与双累加器循环](02-reduce-loop.md) `[已验证]`：内嵌 `CoralReduceToRvvPass.cpp` + `N=256` 周期对比表。
- [6.3 节：路线 B — 13 个 `llvm.intr.riscv.*` 可伸缩原语](03-rvv-intrinsics.md) `[已验证]`：内嵌 `CoralRvvIntrinsicsPass.cpp` + 26 操作码映射表。
- [6.4 节：路线 C — `rvv_bf16_seg.c` 与 `collectives.c` 微内核](04-leaf-kernels.md) `[已验证]`：内嵌 `rvv_bf16_seg.c` + `collectives.c` + 小行宽开销教训。
- [6.5 节：实战 — 官方 Triton `01-vector-add.py`（标量 vs RVV）](05-official-vector-add.md) `[已验证]`：独立讲解官方 Vector Add（学完第 4 章即可 `--mode scalar` 提前试跑），内嵌 `official_vector_add_rvv.py`。
- [6.6 节：接入 `libtriton.so`、`7/7` Live RTL 实测与验收](06-rvv-acceptance.md) `[已验证]`：`CMakeLists.txt` / `triton_coral.cc` / `BlockLowering` / `compiler.py` 接线 + 7/7 实测输出 + 辅助校验。

> 代码文件索引见 [examples/ch06/README.md](../../examples/ch06/README.md)。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
