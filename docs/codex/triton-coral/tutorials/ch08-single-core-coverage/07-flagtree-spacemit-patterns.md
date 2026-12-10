# 8.7 节：从 FlagTree / SpacemiT 借鉴 RISC-V NPU 编译器实战模式与 RVV/Zvt 深度优化

## 1. 这节课做什么

在 8.1–8.6 节完成了单核全算子覆盖与 8 大单核 MLIR 优化 Pass 之后，本节横向对标开源多后端 Triton 编译器 **FlagTree**（特别是其 RISC-V 向量 + 矩阵生产后端 **`third_party/spacemit`** 与 **`TLE`** 语言扩展），系统提炼可以直接移植到 CoralNPU（`RV32IMF_Zve32x_Zvl128b + Zvt`）的四大类工业实战模式：

1. **Triton → Linalg 生产级管线编排与 5 大真实踩坑避障**（附可编译 LLVM 24 C++ Pass [CoralLoopPtrCarryPass.cpp](../../examples/ch08/passes/CoralLoopPtrCarryPass.cpp)）；
2. **RVV 深度代码生成优化 5 大模式**（附锁定 LLVM 24 实测 RV32V 汇编对比数据）；
3. **Zvt 矩阵单元深度优化 5 大模式**（从在线 Packing 演进到离线预排布 `linalg.mmt4d` 与 Epilogue 直出融合）；
4. **显式片上存储、自定义 Op Bufferization 与手写微核逃生舱**（并自然衔接到第 9–11 章的片外多级存储与多核）。

### 为什么 FlagTree / SpacemiT 是 CoralNPU 最好的工业参照？

| 架构维度 | FlagTree `third_party/spacemit`（RISC-V K3） | CoralNPU（本书目标） | 可直接复用的设计 |
| --- | --- | --- | --- |
| **前端与中端主线** | Triton TTIR → `tts` (`triton-shared`) → Linalg/MemRef | 相同（第 5 章已落地完整 6-Op `tts`） | Pass 排序、Structured/Unstructured 双轨、避坑规整 |
| **向量扩展** | RISC-V RVV 1.0（可伸缩向量） | RISC-V `Zve32x_Zvl128b`（RVV 1.0 嵌入式子集） | 自适应 `LMUL`、`vsetvli` 尾块裁剪、向量寄存器常驻累加 |
| **矩阵扩展** | RISC-V IME / `XSMT` 打包矩阵乘 | Coral `Zvt`（`16×16×32` INT8 / `16×16×16` FP16） | `linalg.mmt4d` 4D 预打包、DPS 零拷贝视图、Epilogue 融合 |
| **片上存储约束** | 显式片上 TCM（`scope="tcm"`） | 32 KiB DTCM + 8 KiB ITCM | 显式 TCM 分配与 TLE 多级存储/多级 Tiling 抽象 |

---

## 2. Triton → Linalg 生产管线的 5 大实战避坑（源自 `spacemit`）

对照 `FlagTree/third_party/spacemit/lib/Conversion/TritonToLinalgExperimental/TritonToLinalgExperimentalPass.cpp`，实际把 FlagGems / 大模型算子跑通时会高频撞上以下 5 个边界坑，顺序错了就会在 `PtrAnalysis` 或 Bufferization 阶段直接崩溃：

| 实战模式 / 避坑点 | 根因 | Coral 落地策略 |
| --- | --- | --- |
| **1. `ConvertScanOp` 放在 `PtrAnalysis` 之前** | `PtrAnalysis` 只识别有限的值产生者；若 masked `tt.store` 直接消费 `tt.scan`（`cumsum`/`cumprod`），会因未知操作数报错拒绝。 | 在 `TritonToStructured` 前先将 `tt.scan` 展开为标准 `scf.for` / `tensor` / `vector` 操作。 |
| **2. `LoopPtrCarryToOffsetPass`（循环指针转整数偏移）** | `scf.while`/`scf.for` 中常见 `ptr = ptr + stride` 指针递推；下游 `PtrAnalysis` 与 `cf.br` 很难合法化循环携带的裸指针 `!tt.ptr` / `!ptr.ptr`。 | 在 `PtrAnalysis` 之前自动改写为携带标量整数 `offset` 的 `iter_args`，循环体内再 `base + offset`。 |
| **3. `ScfbufferStandardizedPass`（`i1` 填充规整为 `i8`）** | `linalg.fill` 作用于 `tensor<...xi1>` 在 One-Shot Bufferization 与 LLVM 降级时易触发按位打包/对齐异常。 | 提前将 `i1` 张量 `linalg.fill` 规整为 `i8` 填充再按元素截断，或保留在 RVV `v0` 掩码寄存器中。 |
| **4. 跳过 LLVM 22–24 的 `remove-dead-values`（K-loop Bug）** | 上游 LLVM ≥ 22 的 `remove-dead-values` 会误删 K-loop `scf.for` 中“循环体内活跃、循环外未用结果”的指针偏移 `iter_args`，导致 `different number of inits and region iter_args` 校验崩溃。 | 在锁定 LLVM 24 管线中**不要**对含 K-loop `iter_args` 的阶段盲目插入 `createRemoveDeadValuesPass()`，改用 `CSE + Canonicalizer`。 |
| **5. Structured + Unstructured 双轨并存** | 真实 FlagGems 算子同时包含规则步长（GEMM / Softmax）与非规则查表（Embedding / Gather / Scatter / TopK）。 | 第 5 章完整 6-Op `tts` 中：规则指针走 `tts.make_tptr` + `tts.load/store`，非仿射索引自动落 `tts.gather/scatter` 兜底。 |

### 可编译参考 Pass：[CoralLoopPtrCarryPass.cpp](../../examples/ch08/passes/CoralLoopPtrCarryPass.cpp)

教程在 `examples/ch08/passes/CoralLoopPtrCarryPass.cpp` 提供了可直接编译进 `libtriton.so` 的 MLIR C++ 规整 Pass（已在 [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h) 注册为 `--coral-flagtree-canonicalize`），一次性落地三条模式：
- **`StripMmt4dOperandCasts`**：清理馈入 `linalg.mmt4d` 的冗余 `tensor.cast`，防止动态/静态形状壳干扰 Zvt 矩阵匹配；
- **`StandardizeBoolFillToI8`**：将静态 `i1` 张量的 `linalg.fill` 规整为 `i8` 填充 + 逐元素 `arith.trunci`，避开 Bufferization 位打包陷阱；
- **循环裸指针 `iter_args` 静态守卫**：在进入 Bufferization 前检查 `scf.for` 不得遗留未改写为整数偏移的非规则指针 `iter_args`。

---

## 3. RVV 深度代码生成优化 5 大模式（超越基础向量化）

第 6 章的 `RVVVectorizePipeline.cpp` 完成了从 `linalg` 到 RVV 1.0 的功能打通；要进一步榨干 CoralNPU（`VLEN=128` + 8 KiB ITCM + 32 KiB DTCM）的性能，还应吸取以下 5 项 RVV 专属优化：

1. **寄存器压力感知的自适应 `LMUL`（`m1 / m2 / m4`）**
   - RVV 拥有 32 个物理向量寄存器：Elementwise / 简单归约等低压力循环把 `LMUL` 提到 `m2` 或 `m4`，可把循环迭代次数、`vsetvli` 和分支指令直接砍 **2×–4×**；
   - LayerNorm 融合或与 Zvt 共享上下文的高压力循环则压回 `m1`，严防向量寄存器 spill 到 32 KiB DTCM。
2. **向量寄存器常驻累加 + 出循环唯一次 `vredsum.vs` / `vredmax.vs`**
   - 切忌在归约循环的每一轮都执行高延迟的横向归约 `vredsum.vs`（同时引入 `vmv.s.x` / `vmv.x.s` 跨标量-向量流水线停顿）；
   - 正确做法是循环体内用低延迟纵向加法 `vadd.vv`（带 `tu` 尾保留策略）累加进向量寄存器 `vacc`，**出循环后再执行唯一 1 次 `vredsum.vs`**。
3. **动态 `vsetvli` / `llvm.vp.*` 尾块裁剪（极省 8 KiB ITCM）**
   - 对连续前缀掩码（`offs < N`），使用硬件 `vsetvli vl, remaining, e32, m2, ta, ma` 自动裁掉尾块，既省掉 `v0` 掩码计算，又不需要生成“向量主循环 + 标量尾循环”两份代码，显著节省 8 KiB ITCM。
4. **扩宽 / 缩窄指令融合（`vwmul` / `vwmacc` / `vnclip`）**
   - 将 INT8→INT32 或 FP16→FP32 的反量化与重定量化直接融合为 RVV widening/narrowing 指令，避免显式 `sext`/`fpext` 导致临时向量寄存器数量翻倍。
5. **强制 `ta, ma`（Tail/Mask Agnostic）+ 循环内 `vsetvli` 外提**
   - 非保留旧值的算子统一启用 `ta, ma` 消除非活跃 lane 假依赖；固定宽度的 `vsetvli` 经 LICM 提到循环外。

### 实测对照（锁定 LLVM 24 `clang -march=rv32imf_zve32x_zvl128b -O2`）

对比 1024 元素 `i32` 求和的两种 RVV 代码生成策略（均已用本机锁定 LLVM 24 实测生成）：

```asm
# 基线（LMUL=1，循环内每轮做 vredsum.vs，每次仅处理 4 元素 -> 256 轮）：
.LBB0_2:
  vsetvli  a6, a4, e32, m1, ta, ma
  vsetivli zero, 1, e32, m1, ta, ma
  vmv.s.x  v8, a2
  vsetvli  zero, a4, e32, m1, ta, ma
  vle32.v  v9, (a5)
  vredsum.vs v8, v9, v8      # 每轮都触发横向归约 + 跨标量依赖！
  vmv.x.s  a2, v8
  ...

# 优化（LMUL=2 向量寄存器常驻累加 + 出循环唯一次 vredsum.vs，每次处理 8 元素 -> 128 轮）：
.LBB1_2:
  vsetvli  a3, a3, e32, m2, ta, ma
  vle32.v  v10, (a4)
  vsetvli  zero, zero, e32, m2, tu, ma
  vadd.vv  v8, v8, v10       # 循环体零横向归约、零 vmv.s.x/vmv.x.s！
  ...
.LBB1_3:
  vsetvli  a0, zero, e32, m2, ta, ma
  vmv.s.x  v10, zero
  vredsum.vs v8, v8, v10     # 整条归约只在退出循环后执行 1 次！
  vmv.x.s  a0, v8
```

| 指标（`N = 1024` `i32` 求和） | 基线（`m1` + 循环内 `vredsum`） | 优化（`m2` 向量累加 + 末次 `vredsum`） | 收益 |
| --- | --- | --- | --- |
| 循环迭代轮数 | `256` 轮 | `128` 轮 | **−50.0%** |
| 循环体动态指令总数 | `3,072` 条（12 条/轮） | `1,152` 条（9 条/轮） | **−62.5%** |
| 高延迟横向归约 `vredsum.vs` 次数 | `256` 次 | **`1` 次** | **−99.6%** |
| 标量-向量跨域搬运（`vmv.s.x`/`vmv.x.s`） | `512` 次 | **`2` 次** | **−99.6%** |

---

## 4. Zvt 矩阵单元深度优化 5 大模式

第 7 章与 8.6 节 Pass 4 / Pass 8 已完成 `coral.tile_mma`、`linalg.pack` 外提与 QDQ 融合；对标 `spacemit` 的 `XSMT` + `linalg.mmt4d` 实践，矩阵路径还有 5 项高价值进阶方向：

1. **权重离线 4D 预排布 + `linalg.mmt4d`（彻底消除权重在线 Packing）**
   - 推理场景下权重矩阵 `B` 是静态常数：提前按 Coral Zvt 物理分块 `[N/16, K/32, 16, 32]` 离线排布，中端直接落 `linalg.mmt4d`（并用 `StripMmt4dOperandCasts` 清理多余 `tensor.cast`），运行时彻底省掉 `B` 的在线 `linalg.pack` 与 DTCM 拷贝。
2. **多 Tile 累加器寄存器分块（`2×2` 外积复用）**
   - 当硬件提供多个 Zvt 累加 tile 寄存器（如 `tr0..tr3`）时，沿 `M/N` 做 `2×2` 微核展开：1 次 `A_tile` 加载复用给 2 个 `B_tile`，1 次 `B_tile` 加载复用给 2 个 `A_tile`，将 DTCM → Zvt 带宽压力减半（算术强度提升 2×）。
3. **K 维全程驻留 Zvt，禁止循环内 Zvt ↔ RVV 反复切换**
   - 整条 K 维归约全部留在 Zvt 累加器内完成，避免每拍 K 都切换 `mtype`/`vtype` 状态引发流水线冲刷；出 K 循环后再统一交接给 RVV。
4. **Zvt Epilogue 直出融合（零中间 INT32 Tile 落 DTCM）**
   - 累加结果直接按行/子块送入 RVV 寄存器做 `sitofp → mul scale → add bias → GELU/ReLU → requant i8`，省去 `16×16×4 = 1 KiB` 中间 DTCM 缓冲及一次完整读写。
5. **K 维指令交错调度与 RTL 周期校准的 `SchedMachineModel`**
   - 在 LLVM 后端（参见姊妹教程 `docs/codex/llvm-coral-zvt` 第 6 章）把下一轮 `k+1` 的加载/打包指令与当前轮 `k` 的 `vtmms.tvv` 交错排程，并用真实 Verilator RTL 周期校准延迟表。

---

## 5. 片上存储扩展、自定义 Op Bufferization 与手写微核逃生舱

除上述单算子优化外，FlagTree 在**语言扩展与架构解耦**上还有 3 项非常契合 CoralNPU 的设计：

1. **显式片上 TCM 分配与 DPS 零拷贝加载（源自 `spacemit/language/smt/core.py`）**
   - `smt.alloc(shape, dtype, scope="tcm")` 显式标注片上高速存储（对应 Coral 32 KiB DTCM），配合 `smt.descriptor_load(base, offsets, destination=buf)` 的目标传递风格（DPS），从前端就消除 One-Shot Bufferization 的冗余 `memref.alloc` 临时拷贝。
2. **自定义 Op 接入 One-Shot Bufferization 的标准范式（源自 `TritonTilingExt/IR/BufferizableOpInterfaceImpl.cpp`）**
   - 当你在 Coral 后端新增自定义计算 Op（如 `coral.tile_mma` 或自定义融合归约 Op）时，给它实现 `BufferizableOpInterface`（声明哪些操作数只读、哪些可原地覆写 `bufferizesToMemoryWrite`），即可在不破坏零动态分配约束的前提下直接穿过 One-Shot Bufferization。
3. **`smt_rvisa` 手写微核逃生舱与 `TLE` 多级存储抽象（衔接到第 9–11 章）**
   - **逃生舱模式**：当自动向量化/自动调度在极端算子（如 8 KiB ITCM 极限 FlashAttention、手调 Zvt 微核）上达不到硬件峰值时，`FlagTree/spacemit` 通过 `@srv.raw_kernel` + `tle.dsl_region` 允许在普通 `@triton.jit` 宿主函数内嵌入寄存器级微核（甚至走 LLVM-direct 路径直出 `llvm.func`），兼顾“95% 算子全自动编译 + 5% 核心算子极致手调”。
   - **多级存储抽象（`TLE`）**：原版 Triton 只有 Global + Local 两层内存抽象，很难直接表达 CoralNPU 的 **HBF → 3D DRAM → 共享 SRAM → 核私有 DTCM** 四级存储与多级 Tiling；这正是我们接下来第 9–11 章引入 `coral_mem` 区域模型与 `coral_rt` 显式双缓冲调度的核心动机。

---

## 6. 编译验证

运行 8.6 节的一键优化验证脚本 [examples/ch08/check_optimizations.py](../../examples/ch08/check_optimizations.py)，它会自动用锁定 LLVM 24 `clang++ -std=c++20 -Wall -Wextra -Werror` 一并编译校验本节新增的 `CoralLoopPtrCarryPass.cpp` 与 8.6 的全部 8 个 C++ 优化 Pass：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py \
  --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install"
```

至此，**第一阶段（第 1–8 章 · 完整单核 Triton 编译器、9 个可编译 C++ 优化/规整 Pass 与工业实战模式）全部收口**。接下来最后 3 章进入片外多级存储与物理多核扩展（可按需延后实施）：[第 9 章：单核多级存储与显式 DMA](../ch09-single-core-memory/README.md)。
