# 第 6 章：Triton 向量化与标准 RVV 1.0 指令生成（阶段 S5）

> **本章目标**：搞清楚怎么把 Triton 的 **Block / `tl.arange` / `mask` / `tl.sum/max/min` / `tl.dot`** 真正翻译成 **CoralNPU 单核标准 RVV 1.0（`Zve32f` / `VLEN=128`）指令**。重构后去掉了冗余的旧 6.3 与奇怪的 6.5，精简为 **3 节线性主线**。

---

## 一、先回答核心问题：第 6 章能自动生成“全部” RVV 指令吗？

**不能——如实区分 3 层：**

1. **已自动生成（`L06` 门禁 4/4 Live RTL 验证，0 非法 `vfw*`）**：
   - `vsetvli`/`vsetivli`、`vle32.v`/`vse32.v`、`vfadd.vv`/`vadd.vv`/`vadd.vx`/`vfmacc.vf`（以及 LLVM `LoopVectorize` 自动生成的标准 `Zve32f` 逐元素指令）；
   - `vfredosum.vs`、`vfredmax.vs`、`vfredmin.vs`、`vredsum.vs`、`vredmax.vs`、`vredmin.vs`（Triton `tl.sum`/`max`/`min` 与 MLIR `CoralReduceToRvvPass` 两条路均已编入 `libtriton.so`）。
2. **叶函数已验证、尚未从 Triton 主线自动接通**：`u32` `vred{maxu,minu,and,or,xor}.vs`、并列 `argmax`/`argmin`（`vmseq.vx + vfirst.m`）、`tl.cumsum`（`vslideup.vx`）、非前缀复杂 mask（`v0.t + vmerge`）、`BF16` 向量、`vnclip`/`vsadd` 饱和窄化（Ch09）。
3. **硬件不支持（`RvvDecode.scala` 译码期 trap）**：所有宽化浮点 **`vfw*`** 与 **`e64`**（`Zve32f` 仅限 ≤32-bit 元素）。

---

## 二、核心原理：GPU `TritonGPU` vs Coral 单核 RVV 映射总表

在 GPU 上 Triton 把 `BLOCK` 拆给多线程 warp；在 **CoralNPU（`warp_size = 1`, `VLEN = 128 bit`）** 上没有 warp，只有 **动态 `vl`（`vsetvli`）** 和 **寄存器分组 `LMUL`（`m1=4`、`m2=8` 个 `fp32`）**：

| Triton 语言特性 | 单核 RVV 1.0 翻译方式 |
| :--- | :--- |
| **`tl.arange(0, BLOCK)` + 连续 `tl.load/store`** | 经 Ch05 `structured` 生成连续 `linalg.generic` → LLVM 自动发射 `vsetvli` + `vle32.v` / `vse32.v`（**不能**靠栈 `alloca`） |
| **`mask = offs < N, other = val`** | 前缀尾块靠 `vsetvli` 截断 `vl`；非前缀 mask 用 `vector.create_mask + vector.maskedload` 或 `v0.t + vmerge` |
| **`tl.sum` / `tl.max` / `tl.min`** | 推荐 **`CoralReduceToRvvPass`**：`LMUL=2` 循环内纵向 `vadd.vv`/`vfadd.vv` 累加 + 循环外唯一 1 次 `vred*.vs`/`vfred*.vs` |
| **`tl.dot(A, B)`** | RVV 路径 `vfmacc.vf`（`03-matmul` `1.98×`）或 Zvt 路径 `CORAL_ENABLE_ZVT=1`（第 7 章） |

```mermaid
flowchart TD
    A["Triton Kernel (@triton.jit)"] --> B{"算子形态"}
    B -->|1D 仿射逐元素| C["Ch05 structured -> linalg.generic -> Bufferize"]
    C --> D["clang -march=rv32imf_zicsr_zve32f_zvl128b -O2"]
    D --> E["vsetvli / vle32.v / vfadd.vv / vse32.v (9.39x vs scalar)"]

    B -->|tl.sum / tl.max / tl.min| F["BlockLowering -> collectives.c (兜底)"]
    B -->|MLIR linalg.reduce| G["CoralReduceToRvvPass -> CoralRV32VectorToLLVMPass"]
    F --> H["vfred{osum,max,min}.vs / vred{sum,max,min}.vs"]
    G --> I["vsetivli zero,8,e32,m2 / vle32.v / vadd.vv / vredsum.vs"]
```

---

## 本章小节目录（精简为 3 节）

- [6.1 节：按 VLEN/LMUL 向量化与统一 32-bit RV32V 降级](01-vlen-vectorization.md) `[已验证]`：讲清 `BLOCK`/`VLEN`/`vl`/`mask`、修复 LLVM 24 `index=32` 转换，并内置 **CoralNPU 支持 vs 非法 RVV 指令总表**。
- [6.2 节：归约、极值下标与前缀扫描](02-reduce-scan.md) `[已验证]`：`CoralReduceToRvvPass.cpp`（循环内纵向累加 + 循环外 1 次归约）与 `collectives.c` 叶函数库。
- [6.3 节：接入主线、端到端生成标准 RVV 与验收](03-rvv-acceptance.md) `[已验证]`：`CMakeLists.txt` / `triton_coral.cc` 接入代码、**`L06/test_rvv_auto_codegen_e2e.py`（4/4 PASS）** Live RTL 反汇编证据、官方 `01-vector-add.py` 与完整能力边界。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
