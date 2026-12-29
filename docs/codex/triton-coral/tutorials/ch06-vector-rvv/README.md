# 第 6 章：Triton 特性到 Coral RVV 1.0 向量化与指令生成（阶段 S5）

> **本章重写说明（`coral-tutorial-v1 @ dec4456d9a`）**：旧版只罗列了独立自检脚本和 `collectives.c`，**没讲清楚如何把 Triton 的 Block 语义真正翻译成单核 RVV 1.0（`Zve32f` / `VLEN=128`）**。新版已把 **`CoralReduceToRvvPass` + `RVVVectorizePipeline` 正式编入 `libtriton.so`**，并把 **`tt.reduce`（`tl.sum` / `tl.max` / `tl.min`）接到真实 `vfred*.vs` / `vred*.vs` 指令**，补齐 [L06/test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py) 端到端反汇编 + Live RTL 门禁（**4/4 PASS，0 非法 `vfw*`**）。

---

## 一、先搞懂核心差异：GPU `TritonGPU` vs Coral 单核 RVV

在 GPU 上，Triton 依赖 **`TritonGPU`** 把一个 `BLOCK`（比如 `64` / `1024`）拆给**很多线程 / warp** 并行算；而在 **CoralNPU 单核 RVV（`warp_size = 1`，`VLEN = 128 bit`）** 上：
- **没有多线程 warp**，没有 shared memory warp shuffle；
- 只有 **32 个向量寄存器（每个 `128 bit = 16 B = 4 × fp32`）**、**寄存器分组 `LMUL`（`m1=4`、`m2=8`、`m4=16` 个 `fp32`）** 和 **动态向量长度 `vl`（`vsetvli` / `vsetivli`）**。

所以，利用 Triton 特性生成合法 RVV 指令的本质是下面这张 **“Triton 特性 → Coral RVV” 映射总表**：

| Triton 语言特性 | 单核 RVV 语义翻译 | 当前 `dec4456d9a` 真实状态 |
| :--- | :--- | :--- |
| **`tl.arange(0, BLOCK)` + 连续 `tl.load/store`** | 还原为连续步长 `linalg.generic` → 按 `vl = vsetvli(rem, e32, m2)` 发射 `vle32.v` / `vse32.v`（**不能**靠栈 `alloca [BLOCK x T]`） | **`[已验证]`** `structured`（默认 `auto`）自动生成 `vsetvli`/`vle32.v`/`vfadd.vv`/`vse32.v`（`01-vector-add` **`199c` / `9.39×`** vs 标量） |
| **`mask = offs < N, other = val`** | 前缀尾块直接交给 `vsetvli` 动态 `vl` 截断；非连续空洞 mask 用 `v0.t` 谓词 + `vmerge`（填 `other`）；MLIR 路径用 `vector.create_mask + vector.maskedload` | **`[已验证]`** `structured` 前缀尾块 + `CoralReduceToRvvPass` 动态掩码（整除快路径直接 `vector.load`） |
| **`tl.sum` / `tl.max` / `tl.min`（`tt.reduce`）** | **两种方式**：<br>① **快且教科书式**：`CoralReduceToRvvPass`（`m2` 向量寄存器常驻纵向累加 + **循环外唯一 1 次 `vred*.vs`/`vfred*.vs`**）<br>② **兜底/直降**：`BlockLowering` 调用 `collectives.c`（`vred*.vs` / `vfred*.vs`） | **`[已验证]`** 两条路均已编入 `libtriton.so` 并通过 **4/4 Live RTL + 反汇编门禁**（`vfredosum.vs`/`vfredmax.vs`/`vfredmin.vs`/`vredsum.vs`/`vredmax.vs`/`vredmin.vs`） |
| **`tl.argmax` / `tl.argmin`（并列首索引）** | 先 `vredmax`/`vredmin` 找极值，再 `vmseq.vx` + `vfirst.m` 定位首个命中 lane | `collectives.c` 已实现并由 `check_rvv_codegen.py` 验证（18 指令）；**待接入 `tt.reduce` 多操作数自动分派** |
| **`tl.cumsum`（`tt.scan`）** | `vslideup.vx` Hillis-Steele 对数步长前缀和 | `collectives.c` 已实现并验证；**待接入 `tt.scan` lowering** |
| **`tl.dot(A, B)`** | RVV 路径 `vfmacc.vf` 外积累加（`03-matmul` **`57,462c` / `1.98×`**）；Zvt 路径 `coral.tile_mma`（`CORAL_ENABLE_ZVT=1`） | **`[已验证]`**（见 [第 7 章](../ch07-matrix-zvt/README.md)） |
| **硬件非法指令避坑（`RvvDecode.scala`）** | 严禁发射 **`vfw*` 宽化浮点** 与 **`e64`**（`Zve32f` 仅限 ≤32-bit 元素，译码期直接 trap） | **`[已验证]`** `L06` 门禁脚本对所有 ELF 自动断言 **0 条非法 `vfw*`** |

---

## 二、当前已打通的 3 条真实 RVV 生成路径

```mermaid
flowchart TD
    A["Triton Kernel (@triton.jit)"] --> B{"算子形态"}
    B -->|1D 仿射逐元素| C["structured 管线 (Ch05): tts -> linalg.generic -> SliceFusion -> Bufferize"]
    C --> D["clang -march=rv32imf_zicsr_zve32f_zvl128b -O2 (LLVM LoopVectorize)"]
    D --> E["vsetvli / vle32.v / vfadd.vv / vse32.v (0 alloca, 9.39x vs scalar)"]

    B -->|tl.sum / tl.max / tl.min (tt.reduce)| F["direct 路径: BlockLowering::lowerReduceOp()"]
    F --> G["LLVM::CallOp @coral_rvv_reduce_{sum,max,min}_{f32,i32}"]
    G --> H["collectives.c (vfredosum/max/min.vs, vredsum/max/min.vs)"]

    B -->|MLIR linalg.reduce (libtriton.so API)| I["CoralReduceToRvvPass (LMUL=2 纵向累加 + 循环外 1 次归约)"]
    I --> J["addCoralVectorToRVVLLVM (vector.load/maskedload + 统一 32-bit index)"]
    J --> K["llc -> vsetivli zero,8,e32,m2 / vle32.v / vadd.vv / vredsum.vs / vfredosum.vs"]
```

### 教科书级 RVV 归约输出（`libtriton.so` 实测 `red_sum_i32`，零 `unrealized_conversion_cast`）

```asm
red_sum_i32:
	vsetivli	zero, 8, e32, m2, ta, ma   # 一次处理 8 个 i32 (VLEN=128, LMUL=2)
	vmv.v.i		v8, 0                      # 向量累加器清零
.LBB0_1:                                   # 向量寄存器常驻主循环（零横向归约！）
	add		a4, a1, a0
	vle32.v		v10, (a4)
	vadd.vv		v8, v8, v10                # 纵向并行累加
	addi		a2, a2, 8
	addi		a0, a0, 32
	bge		a3, a2, .LBB0_1
.LBB0_2:                                   # 退出循环后仅执行 1 次横向归约
	lw		a0, 0(a6)
	vmv.s.x		v10, a0
	vredsum.vs	v8, v8, v10
	vsetivli	zero, 1, e32, m1, ta, ma
	vse32.v		v8, (a6)
	ret
```

> **重要实测教训（为什么 `collectives.c` 在小向量 `N=16..32` 上反而慢 1.5%–5.8%？）**：  
> `collectives.c` 内部用 `LMUL=1 (vl=4)` 且在**每 4 个元素的循环体内就做一次 `vfredosum.vs` 横向归约**，加上函数调用开销，实测 `02-fused-softmax (4×17)` 从 `4,688c → 4,856c`（`+3.6%`）、`FlagGems layernorm (2×32)` 从 `8,650c → 9,151c`（`+5.8%`）。  
> 这恰恰说明：**真正高效的 RVV 归约必须像 `CoralReduceToRvvPass` 那样“循环内纵向 `vadd.vv`/`vfadd.vv` 累加，循环外唯一 1 次 `vred*.vs`/`vfred*.vs`”**，小向量 `N<=32` 则直接内联避免调用开销。

---

## 本章小节目录

- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](01-vlen-vectorization.md) `[已验证]`：区分逻辑 `BLOCK`、物理 `VLEN`、`vl` 与逐 lane 掩码，说明 `CoralRV32VectorToLLVMPass`（统一 32-bit `index`）与 `vector.load`/`maskedload` 降级。
- [6.2 节：实现归约、向量化并列 argmax/argmin 与整数扫描](02-reduce-scan.md) `[已验证]`：`collectives.c` 设备叶函数库（`vmseq.vx + vfirst.m`、8 种整数 + `zve32f` 浮点归约）与已编入 `libtriton.so` 的 `CoralReduceToRvvPass.cpp`。
- [6.3 节：RVV 支持矩阵、接入代码与端到端门禁](03-rvv-instructions.md) `[已验证]`：CoralNPU 支持 vs 非法 RVV 清单、完整 `CMakeLists.txt` / `triton_coral.cc` 接入代码，以及 **`L06/test_rvv_auto_codegen_e2e.py`（4/4 PASS）** Live RTL 实测报告。
- [6.4 节：用 RVV 跑通 Triton 官方 `01-vector-add.py`（端到端收官）](04-official-vector-add-rvv.md) `[已验证]`：对照标量 RV32F（`fadd.s`）与 RVV 1.0（`vfadd.vv`）完成官方源码闭环。
- [6.5 节：自动向量化完全指南（三条路径、目录分层与 `vfmacc.vf` 实战）](05-auto-vectorization-guide.md) `[已验证]`：对比三条路径与 `03-matmul` `vfmacc.vf`（**`1.98×`**）实战。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
