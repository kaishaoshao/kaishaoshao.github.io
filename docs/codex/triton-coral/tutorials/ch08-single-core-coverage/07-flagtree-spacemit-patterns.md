# 8.7 节：从 FlagTree（SpacemiT）与 Triton-Ascend 借鉴 NPU 编译器实战模式与 RVV/Zvt 深度优化

## 1. 这节课做什么

在 8.1–8.6 节完成了单核全算子覆盖与 8 大单核 MLIR 优化 Pass 之后，本节横向对标两大最具代表性的开源 Triton NPU 生产后端——**FlagTree（`third_party/spacemit` RISC-V 后端 + `TLE`）**与 **Triton-Ascend（`third_party/ascend`）**，系统提炼可直接移植到 CoralNPU（`RV32IMF_Zve32x_Zvl128b + Zvt` + 8 KiB ITCM + 32 KiB DTCM）的完整工程模式与 P0/P1/P2 演进路线。

### 为什么同时对标 FlagTree（SpacemiT）与 Triton-Ascend？（高度互补）

| 架构维度 | FlagTree `spacemit`（强在 RISC-V ISA 落地） | Triton-Ascend（强在 NPU 存储/双缓冲/代价模型） | CoralNPU 对应落点 |
| --- | --- | --- | --- |
| **中端结构化管线** | `TritonToLinalgExperimental` 顺序避坑、`LoopPtrCarryToOffset`、`i1→i8` 规整 | `BlockPtrDecompose`、`CFGStructuring`、`DiscreteMaskAccessConversion`、规则表驱动 `PtrAnalysisRules` | 第 5 章完整 6-Op `tts` 与中端规整 |
| **向量指令生成** | RVV 1.0 自适应 `LMUL`、向量寄存器常驻累加、`vsetvli` 尾块 | 离散空洞掩码不退标量、`SinkI1ProducersIntoUsers` | 第 6 章 `RVVVectorizePipeline` 深度优化 |
| **矩阵与片上存储** | `XSMT` + `linalg.mmt4d` 4D 预打包、`smt.alloc(scope="tcm")` + DPS 加载 | `UBUsageOpt` 片上压峰、`BroadcastUBOpt`、`MergeSmallBlock` | 第 7 章 `coral.tile_mma` + 32 KiB DTCM 压峰 |
| **调度与多级存储** | `TLE` 多级存储/Tiling 抽象、`smt_rvisa` 手写微核逃生舱 | `AutoBlockify` 持久化核、`DynamicCVPipeline` 自动双缓冲与同步墙、`costmodel` 静态 Roofline | 第 8.6 / 第 9–11 章自动调度与调优剪枝 |

---

## 2. Triton → Linalg 生产中端的 8 大实战模式与避坑

把真实 FlagGems 与大模型算子跑通时，中端最容易在 `PtrAnalysis`、控制流和 Bufferization 阶段报错。整合 `FlagTree/spacemit` 与 `triton-ascend` 的一线实战经验，以下 8 条规律最为关键：

| 实战模式 / 避坑点 | 来源 | 根因与 Coral 落地策略 |
| --- | --- | --- |
| **1. `ConvertScanOp` 前置到 `PtrAnalysis` 之前** | FlagTree `spacemit` | `PtrAnalysis` 不识别 `tt.scan` 产出的值，masked `tt.store(scan_res)` 会被拒；前置展开 `tt.scan` 可彻底规避。 |
| **2. `LoopPtrCarryToOffsetPass`（循环指针转整数偏移）** | FlagTree `spacemit` | `scf.while`/`scf.for` 携带 `ptr += stride` 会让下游 `PtrAnalysis` 与 `cf.br` 无法合法化 `!tt.ptr`；改写为整数 `offset` 的 `iter_args`。 |
| **3. `ScfbufferStandardizedPass`（`i1` 填充规整为 `i8`）** | FlagTree `spacemit` | `linalg.fill` 作用于 `tensor<...xi1>` 在 Bufferization 易触发按位打包/对齐灾难；规整为 `i8` 填充再截断或留在 RVV `v0`。 |
| **4. 跳过 LLVM 22–24 的 `remove-dead-values`（K-loop Bug）** | FlagTree `spacemit` | 上游 LLVM ≥ 22 的 `remove-dead-values` 会误删 K-loop `scf.for` 的 `iter_args` 导致校验崩溃；在锁定 LLVM 24 中改用 `CSE + Canonicalizer`。 |
| **5. Structured + Unstructured 双轨并存** | 两仓共识 | 规则步长走 `tts.make_tptr` + `tts.load/store`，非仿射查表自动落 `tts.gather/scatter` 兜底（第 5 章已落地）。 |
| **6. `BlockPtrDecompose` + `CFGStructuring`** | Triton-Ascend | 将 `tl.make_block_ptr` / `tl.advance` 统一分解为显式偏移与步长，让 `PtrAnalysis` 统一吃下普通指针与块指针；并将非结构化 `cf.br` 还原为 `scf.if`/`scf.for`。 |
| **7. `DiscreteMaskAccessConversion`（离散空洞掩码保向量）** | Triton-Ascend | 遇到 `Dropout` 随机掩码、`offs % 2 == 0` 等非前缀掩码时，不粗暴退回全标量 `gather/scatter`，而是区分“规则地址 + 离散掩码”以保留 RVV 向量访存。 |
| **8. 规则表驱动的 `PtrAnalysisRules`** | Triton-Ascend | 将巨型 `PtrAnalysis::visitOp` 拆成按 Op 注册的可插拔规则表，新增索引模式只需注册一条规则，大幅降低维护成本。 |

### 可编译参考 Pass：[CoralLoopPtrCarryPass.cpp](../../examples/ch08/passes/CoralLoopPtrCarryPass.cpp)

已在 [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h) 注册为 `--coral-flagtree-canonicalize`，核心模式（完整代码见源文件）：

```cpp
// 1) 清理馈入 linalg.mmt4d 的冗余 tensor.cast，避免动态/静态形状壳干扰 Zvt 匹配
struct StripMmt4dOperandCasts : OpRewritePattern<linalg::Mmt4DOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::Mmt4DOp op, PatternRewriter &rewriter) const override {
    bool changed = false;
    rewriter.modifyOpInPlace(op, [&]() {
      for (OpOperand &operand : op->getOpOperands()) {
        auto castOp = operand.get().getDefiningOp<tensor::CastOp>();
        if (!castOp) continue;
        auto srcTy = dyn_cast<RankedTensorType>(castOp.getSource().getType());
        auto dstTy = dyn_cast<RankedTensorType>(castOp.getType());
        if (srcTy && dstTy && srcTy.hasStaticShape() &&
            srcTy.getElementType() == dstTy.getElementType()) {
          operand.set(castOp.getSource());
          changed = true;
        }
      }
    });
    return changed ? success() : failure();
  }
};

// 2) 将静态 i1 张量的 linalg.fill 规整为 i8 填充 + 逐元素 trunci，避开 Bufferization 位打包陷阱
struct StandardizeBoolFillToI8 : OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::FillOp op, PatternRewriter &rewriter) const override {
    auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!resTy || !resTy.getElementType().isInteger(1) || !resTy.hasStaticShape())
      return failure();
    Location loc = op.getLoc();
    Type i8 = rewriter.getI8Type();
    Value extVal = arith::ExtUIOp::create(rewriter, loc, i8, op.getInputs()[0]);
    Value emptyI8 = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), i8);
    Value filledI8 = linalg::FillOp::create(rewriter, loc, extVal, emptyI8).getResult(0);
    // 再经 linalg.generic 逐元素 trunci 回 i1，下游消费者类型零改动
    ...
  }
};
```

---

## 3. RVV 深度代码生成优化 5 大模式

第 6 章的 `RVVVectorizePipeline.cpp` 完成了从 `linalg` 到 RVV 1.0 的功能打通；要进一步榨干 CoralNPU（`VLEN=128` + 8 KiB ITCM + 32 KiB DTCM）的性能，还应吸取以下 5 项 RVV 专属优化：

1. **寄存器压力感知的自适应 `LMUL`（`m1 / m2 / m4`）**：Elementwise / 简单归约等低压力循环把 `LMUL` 提到 `m2` 或 `m4`，将循环次数、`vsetvli` 与分支指令直接砍 **2×–4×**；LayerNorm 融合或 Zvt 旁路高压力区压回 `m1`，严防 spill 到 32 KiB DTCM。
2. **向量寄存器常驻累加 + 出循环唯一次 `vredsum.vs` / `vredmax.vs`**：循环体内仅用低延迟纵向加法 `vadd.vv`（带 `tu` 尾保留策略）累加进 `vacc`，彻底消除每轮横向归约与 `vmv.s.x`/`vmv.x.s` 跨流水线停顿，出循环后再做唯一 1 次 `vredsum.vs`。
3. **动态 `vsetvli` / `llvm.vp.*` 尾块裁剪（极省 8 KiB ITCM）**：对连续前缀掩码（`offs < N`）直接用硬件 `vsetvli vl, remaining, e32, m2, ta, ma` 裁尾，既省 `v0` 掩码计算，又不需要生成“向量主循环 + 标量尾循环”两份代码，显著节省 8 KiB ITCM。
4. **扩宽 / 缩窄指令融合（`vwmul` / `vwmacc` / `vnclip`）**：将 INT8→INT32 或 FP16→FP32 的反量化/重定量化融合为 RVV 扩宽/缩窄指令，避免显式 `sext`/`fpext` 导致临时向量寄存器翻倍。
5. **强制 `ta, ma`（Tail/Mask Agnostic）+ 循环内 `vsetvli` 外提**：非保留旧值的算子统一启用 `ta, ma` 消除非活跃 lane 假数据依赖；固定宽度 `vsetvli` 经 LICM 提到循环外。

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

1. **权重离线 4D 预排布 + `linalg.mmt4d`（彻底消除权重在线 Packing）**：推理权重 `B` 按 Coral Zvt 物理分块 `[N/16, K/32, 16, 32]` 离线排布，中端直接落 `linalg.mmt4d`（配合 `StripMmt4dOperandCasts`），运行时完全零 Packing。
2. **多 Tile 累加器寄存器分块（`2×2` 外积复用）**：若硬件有多个 Zvt 累加 tile 寄存器（如 `tr0..tr3`），沿 `M/N` 做 `2×2` 微核展开，1 次 `A_tile` 复用给 2 个 `B_tile`、1 次 `B_tile` 复用给 2 个 `A_tile`，将 DTCM → Zvt 带宽压力减半（算术强度 2×）。
3. **K 维全程驻留 Zvt，禁止循环内 Zvt ↔ RVV 反复切换**：整条 K 维累加完全留在 Zvt 累加器内算完，出 K 循环再统一交接给 RVV，避免反复重配 `mtype`/`vtype` 冲刷流水线。
4. **Zvt Epilogue 直出融合（零中间 INT32 Tile 落 DTCM）**：累加结果按行/子块直出给 RVV 寄存器做 `sitofp → mul scale → add bias → activation → requant i8`，省去 `16×16×4 = 1 KiB` 中间 DTCM 缓冲及一次完整读写。
5. **K 维指令交错调度与 RTL 周期校准的 `SchedMachineModel`**：在 LLVM 后端（参见姊妹教程 `docs/codex/llvm-coral-zvt` 第 6 章）把 `k+1` 拍加载/打包与 `k` 拍 `vtmms.tvv` 交错排程，并用真实 Verilator RTL 周期校准延迟表。

---

## 5. 片上存储压峰、自动双缓冲、静态代价模型与微核逃生舱（源自 `triton-ascend` & `FlagTree`）

1. **片上 DTCM 极限压峰组合拳（`triton-ascend/ComputeBlockOpt` + `spacemit/language/smt`）**
   - **`UBUsageOpt` + `SinkI1ProducersIntoUsers` + `MoveLoadIntoUser`**：将 `i1` 掩码计算和 `load` 下沉到紧贴使用者的位置，大幅缩短寄存器与 32 KiB DTCM 活跃区间，同时配合 `BroadcastUBOpt` 与 `MergeSmallBlock` 消除冗余广播缓冲；
   - **`smt.alloc(shape, dtype, scope="tcm")` + DPS `descriptor_load(..., destination=buf)`**：从前端显式标注片上 TCM 分配并采用目标传递风格（DPS），源头避免 One-Shot Bufferization 的冗余 `memref.alloc`。
2. **`AutoBlockify`：解决“GPU 大 Grid vs Coral 少物理核”矛盾（`triton-ascend/AutoBlockify`）**
   - FlagGems 等 GPU 风格算子动辄启动 `grid=(4096,)`，而 CoralNPU 只有 1–4 颗物理核；通过编译期自动持久化分块（Persistent Blockified Loop），把大 Grid 折叠成核内循环，一次核启动消化多块逻辑 program，显著降低控制核启停与队列开销。
3. **编译器内置静态代价模型与 Roofline 分析器（`triton-ascend/costmodel`）**
   - 在 Verilator RTL（`coral-rvv-sim`）上靠 `@triton.autotune` 暴力实跑 20 组 `BLOCK_SIZE` 耗时过长。
   - 借鉴 `AscendModel`（`HardwareConfig` + `EstimateCycles` + `PipelineAnalysis` + `RooflineAnalysis`）：在 MLIR 层注入 Coral 硬件参数（32 KiB DTCM、128-bit VLEN、Zvt `16×16×32`、单通道 DMA 带宽），静态估算 `FLOPs`、`Bytes` 与流水线周期，编译期先剪掉 90% 低效 Tile，再把 Top-2 交给 RTL 实测。
4. **`DynamicCVPipeline`：从手工双缓冲演进到编译器自动双缓冲（衔接第 9–11 章）**
   - Ascend 的 **Cube + Vector + MTE(DMA) + UB** 与 CoralNPU 的 **Zvt + RVV + 单通道 DMA + DTCM** 完全同构：
     - `DecoupleComputeAndMemory` / `SeparateMemoryFromCompute` 自动拆分搬运段与计算段；
     - `AllocMultiCache` 自动插入 Ping-Pong 双缓冲槽位；
     - `BlockDependencyGraph` + `FlagIdManager` + `CycleDetector`（死锁环检测）+ `SyncWall` 自动分配硬件事件 ID 与最小同步屏障——正是第 9–11 章从手工 `coral_mem.copy` / `tile_queue.c` 迈向全自动编译器的终局形态。
5. **自定义 Op Bufferization、轻量 Annotation 与手写微核逃生舱**
   - **`TritonTilingExt::BufferizableOpInterfaceImpl`**：为 `coral.tile_mma` 等自定义 Op 实现 `BufferizableOpInterface`，零拷贝穿过 One-Shot Bufferization；
   - **`TritonToAnnotation`**：用轻量属性注解挂载 `multi_buffer=2` / `dtcm_resident` 等优化提示，不污染标准 Linalg/MemRef 生态；
   - **`smt_rvisa` + `tle.dsl_region`（逃生舱）与 `TLE`**：对 5% 的极限算子（如 8 KiB ITCM 极限 FlashAttention）允许在 `@triton.jit` 中嵌入寄存器级手写微核；并用 `TLE` 思路补齐多级存储（HBF → 3D DRAM → SRAM → DTCM）与多级 Tiling 抽象。

---

### 落地代码 1：三大 NPU 编译器优化 Pass（[CoralAscendOptPasses.cpp](../../examples/ch08/passes/CoralAscendOptPasses.cpp)）

已在 [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h) 统一注册为 `--coral-sink-i1-producers`、`--coral-auto-blockify` 与 `--coral-alloc-multi-cache`（全部经锁定 LLVM 24 `-std=c++20 -Wall -Wextra -Werror` 编译通过）：

```cpp
// Pass A: CoralSinkI1ProducersPass —— 将单使用者 i1 掩码计算下沉到消费者紧前，压低 DTCM/寄存器活跃期
for (Operation *op : llvm::reverse(candidates)) {
  Value res = op->getResult(0);
  if (!res.hasOneUse()) continue;
  Operation *user = *res.getUsers().begin();
  if (op->getBlock() == user->getBlock() && op->getNextNode() != user &&
      llvm::all_of(op->getOperands(), [&](Value v) { return domInfo.properlyDominates(v, user); }))
    op->moveBefore(user);
}

// Pass B: CoralAutoBlockifyPass —— 把单 program kernel 包装成按物理核数步进的持久化循环
Value coreId = func.getArgument(0), totalPrograms = func.getArgument(1);
Value step = arith::ConstantIndexOp::create(builder, loc, numCores_);
auto loop = scf::ForOp::create(builder, loc, coreId, totalPrograms, step);
for (Operation *op : bodyOps) {
  op->moveBefore(loop.getBody()->getTerminator());
  op->replaceUsesOfWith(coreId, loop.getInductionVar());
}

// Pass C: CoralAllocMultiCachePass —— 将循环内单缓冲 DTCM memref.alloc 提升为 2 槽 Ping-Pong 双缓冲
auto multiAlloc = memref::AllocOp::create(hoistBuilder, loc, multiTy); // memref<2xD0x...xT>
Value iterIdx = arith::DivUIOp::create(innerBuilder, loc, rel, loop.getStep());
Value slot = arith::AndIOp::create(innerBuilder, loc, iterIdx, mask);  // slot = iter % 2
auto view = memref::SubViewOp::create(innerBuilder, loc, sliceTy, multiAlloc, offsets, sizes, strides);
alloc.replaceAllUsesWith(view.getResult());
alloc.erase();
```

### 落地代码 2：静态 Roofline 代价模型与 `@triton.autotune` 剪枝器（[coral_costmodel.py](../../examples/ch08/coral_costmodel.py)）

对标 `triton-ascend/costmodel/lib/AscendModel/Analysis/RooflineAnalysis.cpp`，按 CoralNPU 固定硬件参数（32 KiB DTCM、24 KiB 可用预算、128-bit VLEN、Zvt 512 ops/cyc、16 B/cyc DMA）静态估算每组候选 Tile 的 DTCM 占用与周期，先剪掉 OOM 与低效配置，只留 Top-2 送进 `coral-rvv-sim`：

```python
def estimate_matmul_i8_roofline(m, n, k, tile_m, tile_n, tile_k, *, double_buffered=False, hw=CoralHardwareConfig()):
    slots = 2 if double_buffered else 1
    dtcm = slots * (tile_m * tile_k + tile_k * tile_n) + tile_m * tile_n * 4
    total_ops = 2 * m * n * k
    num_m, num_n, num_k = math.ceil(m / tile_m), math.ceil(n / tile_n), math.ceil(k / tile_k)
    total_bytes = num_m * num_n * (num_k * (tile_m * tile_k + tile_k * tile_n) + tile_m * tile_n * 4)
    if dtcm > hw.usable_dtcm_bytes or tile_m % 16 or tile_n % 16 or tile_k % 32:
        return RooflineReport(..., fits_dtcm=False, bottleneck="OOM_DTCM")
    compute_cyc = total_ops / (hw.zvt_i8_ops_per_cycle * min(hw.num_cores, num_m * num_n))
    dma_cyc = total_bytes / hw.dma_bytes_per_cycle
    # 单缓冲串行叠加 DMA + 计算；双缓冲跨核重叠取 max(compute, dma)
    est = max(compute_cyc, dma_cyc) if double_buffered else (compute_cyc + dma_cyc)
    return RooflineReport(..., fits_dtcm=True, estimated_total_cycles=est,
                          bottleneck="memory-bound" if dma_cyc > compute_cyc else "compute-bound")
```

## 6. CoralNPU 落地优先级路线图与编译验证

| 优先级 | 借鉴模块 | 对应 CoralNPU 落地章节 | 直接收益 |
| --- | --- | --- | --- |
| **P0（立竿见影）** | `LoopPtrCarryToOffset`、`BlockPtrDecompose`、`SinkI1ProducersIntoUsers`、`UBUsageOpt` | 第 5 章 `tts` & 第 8.6 章 DTCM 优化 | 打通 `tl.make_block_ptr` 与循环指针，直接压低 32 KiB DTCM 峰值 |
| **P1（性能跃升）** | RVV 自适应 `LMUL` + 向量累加、`DiscreteMaskAccessConversion`、`AutoBlockify`、`linalg.mmt4d`、静态 `Roofline/CostModel` | 第 6 / 7 / 8 章 | 向量归约指令 −62.5%、消除权重在线 Packing、免暴力 RTL autotune |
| **P2（多核自动调度终局）** | `DynamicCVPipeline`（`AllocMultiCache` + `FlagIdManager` + `CycleDetector`）+ `smt_rvisa` 逃生舱 | 第 11 章进阶 | 从手工双缓冲队列升级为编译器自动生成 `coral_mem` + `coral_rt` 双缓冲流水线 |

### 一键编译与运行验证（全部 10 个 C++ Pass 文件 / 12 个注册 Pass + 静态代价模型）

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"

# 1. 编译校验全部 10 个 C++ Pass 文件（-std=c++20 -Wall -Wextra -Werror）+ 8 组优化指标 + FileCheck：
python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py \
  --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install"

# 2. 运行 CoralNPU 静态 Roofline 代价模型与 autotune 剪枝自检：
python3 -B docs/codex/triton-coral/examples/ch08/coral_costmodel.py
```

实测预期输出：

```text
PASS C++ passes (-Wall -Wextra -Werror): CoralAscendOptPasses.cpp, CoralDTCMTilingPass.cpp, CoralElementwiseFusion.cpp, CoralKernelEntryPass.cpp, CoralLoopInterchangePass.cpp, CoralLoopPtrCarryPass.cpp, CoralQdqFusionPass.cpp, CoralSoftwarePipeliningPass.cpp, CoralStaticMemoryPlanner.cpp, CoralZvtPackingPass.cpp
PASS coral_costmodel: pruned 10->2 Zvt INT8 configs (best=(64, 64, 32), db=True, DTCM=24576B/24576B, est=49152 cyc, memory-bound); Softmax OOM(4096) rejected, block=256 OK (2048B)
```

至此，**第一阶段（第 1–8 章 · 完整单核 Triton 编译器、12 个可编译 MLIR 优化/规整 Pass、静态 Roofline 代价模型与双工业对标实战模式）全部收口**。接下来最后 3 章进入片外多级存储与物理多核扩展（可按需延后实施）：[第 9 章：单核多级存储与显式 DMA](../ch09-single-core-memory/README.md)。
