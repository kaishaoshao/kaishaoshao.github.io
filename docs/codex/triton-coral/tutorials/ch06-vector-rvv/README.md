# 第 6 章：Triton 向量化与标准 RVV 1.0 三路线指令生成（阶段 S5）

> **本章目标**：彻底打通 CoralNPU `RV32IMF_Zve32f`（`VLEN=128`）+ `Zvfbfmin`/`Zvfbfwma` 的 **三路线混合架构（Route A / B / C）**，把原先遗留的 **3 类缺口全部实现并 Live RTL 实测通过（`7/7 PASS`，0 非法 FP32→FP64 `vfw*`，0 `e64`）**，且全部源码完整无删减内嵌至 6.1–6.3 节。

---

## 一、CoralNPU RVV 1.0 完整覆盖盘点（3 类缺口已全部闭环）

| 指令族 | 代表指令 | 状态（`63aff6ea2a` Live RTL） | 路线与实现位置 |
| :--- | :--- | :---: | :--- |
| **配置与连续访存** | `vsetvli` / `vsetivli`、`vle32.v` / `vse32.v` / `vse16.v` | **已自动生成 `[已验证]`** | Route A / B |
| **基础浮点 / 整型算术** | `vfadd/vfsub/vfmul/vfdiv/vfmacc/vfmax/vfmin`、`vadd/vsub/vmul/vand/vor/vxor/vsll/vsrl/vsra/vmax/vmin`（含 `.vx`/`.vf`/`.vi`） | **已自动生成 `[已验证]`** | Route A（`vec_add` **`199c`**） |
| **归约（fp32 / i32）** | `vfredosum.vs`、`vfredusum.vs`、`vfred{max,min}.vs`、`vred{sum,max,min}.vs` | **已自动生成 `[已验证]`** | Route A（1D/2D、`LMUL=1/2/4`、`numAcc=1/2`）+ Route C 兜底 |
| **归约（u32 / 位运算）** | `vredmaxu.vs`、`vredminu.vs`、`vredand.vs`、`vredor.vs`、`vredxor.vs` | **已接通 `[已验证]`** | `BlockLowering::lowerReduceOp` 自动分派至 `collectives.c`（缺口 1 已闭环） |
| **Triton `tl.cumsum` / `tl.argmax` / `tl.argmin`** | `vslideup.vi` + `vadd.vv/vx`、`vmseq.vx` + `vfirst.m` | **Triton 端到端自动生成 `[已验证]`** | `BlockLowering` 自动重定向到 Route B（`910c` / `629c`，缺口 1 已闭环） |
| **扫描 / 查找 / 选择 / 排列 / 压缩 / 索引** | `vslideup.vi`、`vslidedown.vx`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vrgather.vv`、`vmsgt.vi`、`vcompress.vm`、`vid.v`、`viota.m` | **Route B 已自动生成 `[已验证]`** | [CoralRvvIntrinsicsPass.cpp](../../examples/ch06/CoralRvvIntrinsicsPass.cpp)（13 原语 / 26 操作码 **`765c`**，缺口 2 已闭环） |
| **整型扩宽 / 饱和窄化 / 倒数近似** | `vwadd.vv`、`vwmul.vv`、`vwmacc.vv`（`i16→i32`）、`vsadd.vv`、`vnclip.wx`、`vnclipu.wx`、`vfrec7.v`、`vfrsqrt7.v` | **Route B 已自动生成 `[已验证]`** | 同上（全部经 `coral-rvv-sim` 精确验证，缺口 2 已闭环） |
| **分段 / 索引访存** | `vluxei32.v`、`vsuxei32.v`（Route B）；`vlseg2e32.v`、`vsseg2e32.v`（Route C） | **已实现并 Live RTL `[已验证]`** | Route B + [rvv_bf16_seg.c](../../examples/ch06/rvv_bf16_seg.c)（缺口 3 已闭环） |
| **BF16 转换与乘加** | `vfncvtbf16.f.f.w`、`vfwcvtbf16.f.f.v`、`vfwmaccbf16.vv`（`zvfbfmin`+`zvfbfwma`） | **已实现并 Live RTL `[已验证]`** | [rvv_bf16_seg.c](../../examples/ch06/rvv_bf16_seg.c)（与 `vlseg2` 合并 **`201c`**，缺口 3 已闭环） |
| **浮点扩宽 & 64-bit 元素** | **`vfwadd/vfwsub/vfwmul/vfwmacc`**、**`e64`** | **硬件不支持（红线）** | `RvvDecode.scala` 译码期 trap；本章 pass 已内置拦截护栏（门禁 7/7） |

---

## 二、三路线架构总览（Route A / B / C）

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

## 三、让向量化「更快」的 6 个方法（CoralNPU `VLEN=128` 实测指引）

| 优先级 | 方法 | 原理 | 状态与实测收益 |
| :---: | :--- | :--- | :--- |
| **1** | **提高 `LMUL`（`m1`→`m2`→`m4`）+ 双累加器展开（`numAcc=2`）** | `VLEN=128`、`e32` 下 `m1` 仅 4 个 lane；提高 `LMUL` 并用 2 路独立累加器隐藏 `vfadd.vv`/`vadd.vv` RAW 流水线延迟 | **RTL 实测**：`N=256 f32 sum` 从 **`1117c` 降到 `819c`（`m2, acc=2`）/ `818c`（`m4, acc=1`）** |
| **2** | **暴露 `fastMathReduce`（`vfredusum.vs` vs `vfredosum.vs`）** | 默认 `False` 严格发射 `vfredosum.vs`；开启 `True` 允许无序归约 `vfredusum.vs` | **RTL 实测**：`m4, acc=2, fast_math=True` 达 **`809c`（1.38× vs `m1`）** |
| **3** | **动态 `vsetvli` + `ta/tu` 取代定长 `maskedload`** | Route B 全程使用 `<vscale x 2*LMUL x T>` + `vsetvli`，无需尾块分支，天然适配任意 `VLEN` | **Route B 已实现**（13 原语全部 Live exact **`765c`**） |
| **4** | **`linalg` 级算子融合（减少 DTCM 往返）** | 把 `elementwise + reduce` 融在向量寄存器里（见第 8 章 `CoralElementwiseFusion`） | 第 8 章主线覆盖 |
| **5** | **对齐 `SEW/LMUL` 减少 `vsetvli` 切换 + 善用 `.vx`/`.vi`** | 同段循环内连续排布同位宽指令；标量/小立即数直接编码 `.vx`/`.vi` | LLVM 已自动发射 `vslideup.vi` / `vmsgt.vi` / `vadd.vx` |
| **6** | **保证 Unit-Stride 布局（衔接第 5 章）** | 第 5 章 `tts`→`linalg` 暴露连续内存，确保生成高速 `vle32.v`/`vse32.v` | `vec_add` 实测 **`199c`** |

---

## 本章小节目录（3 节线性主线，全部内嵌完整源码）

- [6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级](01-vlen-vectorization.md) `[已验证]`：完整内嵌 `CoralReduceToRvvPass.cpp` 与 `RVVVectorizePipeline.cpp`。
- [6.2 节：路线 B & C — 13 个 `llvm.intr.riscv.*` 原语、`vlseg2`/`BF16` 与 `collectives.c`](02-reduce-scan.md) `[已验证]`：完整内嵌 `CoralRvvIntrinsicsPass.cpp`（13 原语 / 26 操作码）、`rvv_bf16_seg.c`（`vlseg2/vsseg2` + BF16）、`collectives.c`。
- [6.3 节：接入 `libtriton.so` / `BlockLowering`、`7/7` Live RTL 实测与验收](03-rvv-acceptance.md) `[已验证]`：`CMakeLists.txt`、`triton_coral.cc`、`BlockLowering`（自动接通 `tl.cumsum`/`tl.argmax`/`u32`）、`compiler.py` 与完整内嵌 `test_rvv_auto_codegen_e2e.py`（**7/7 PASS**）。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
