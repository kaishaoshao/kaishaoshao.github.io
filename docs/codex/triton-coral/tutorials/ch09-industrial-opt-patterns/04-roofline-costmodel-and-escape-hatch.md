# 9.4 节：静态 Roofline 代价模型、自动调优剪枝与手写微核逃生舱

> **本节定位**：当编译器本身足够强之后，决定工程研发效率与极限性能上限的最后两块拼图分别是：
> 1. **编译期自动决策（静态 Roofline 代价模型）**：灵感来自 `triton-ascend/third_party/ascend/costmodel/lib/AscendModel`，在进入昂贵的 Verilator RTL 仿真（`coral-rvv-sim`）或实机调优前，毫秒级剪枝掉 OOM 和低效 tile 配置；
> 2. **专家级逃生舱与高阶扩展**：灵感来自 FlagTree 的 `TritonTilingExt::BufferizableOpInterfaceImpl`、`smt_rvisa` 手写微核逃生舱、`TLE` 多级存储原语以及 `triton-ascend` 的 `TritonToAnnotation` 源码注解机制。
>
> 本节给出完整可运行的 [coral_costmodel.py](../../examples/ch08/coral_costmodel.py) 全量代码、10 组候选 tile 的精确量化对照表、逃生舱代码模板，以及面向 `triton-coral` 实战开发的 **P0 / P1 / P2 工程落地路线图**。

---

## 一、为什么 CoralNPU 迫切需要静态 Roofline 代价模型？

在 GPU 上，`@triton.autotune` 可以轻松在 1 秒内暴力实测 30 组 `(BLOCK_M, BLOCK_N, BLOCK_K, num_stages)`。但在 CoralNPU 上：
- **Verilator RTL 仿真极慢**：单次 256×256×256 INT8 矩阵乘 RTL 仿真可能需要数十秒甚至数分钟，暴力扫 20 组配置动辄半小时；
- **DTCM 容量极其刚性（可用仅 24 KiB）**：任何超过 24,576 B 的 tile 组合在编译期或链接期就会直接爆 DTCM，根本不值得浪费编译与仿真时间；
- **4 核 Zvt 屋脊点极高**：CoralNPU 单核 Zvt INT8 算力 512 Ops/cycle，4 核并行 2,048 Ops/cycle，而共享 AXI DMA 带宽为 16 B/cycle（128-bit 总线），硬件屋脊点（Ridge Point）为：

$$\text{Ridge Point} = \frac{512 \times 4 \text{ Ops/cycle}}{16 \text{ Bytes/cycle}} = 128 \text{ Ops/Byte}$$

对于 Zvt INT8 分块矩阵乘 $(M, N, K)$、Tile 大小 $(T_M, T_N, T_K)$ 与缓冲槽数 $S \in \{1, 2\}$（单缓冲 / Ping-Pong 双缓冲）：

1. **片上 DTCM 工作集约束**：
   $$\text{DTCM} = S \cdot (T_M \cdot T_K + T_K \cdot T_N) + 4 \cdot T_M \cdot T_N \le 24\,576 \text{ Bytes}$$
2. **总算力与总访存周期**：
   $$C_{\text{comp}} = \frac{2 M N K}{512 \cdot \min(4, \lceil M/T_M \rceil \lceil N/T_N \rceil)}, \qquad C_{\text{dma}} = \frac{\text{TotalBytes}}{16}$$
3. **总预测周期（反映单缓冲串行 vs 双缓冲重叠）**：
   $$C_{\text{est}} = \begin{cases} \max(C_{\text{comp}}, C_{\text{dma}}) & \text{if double-buffered (}S=2\text{)} \\ C_{\text{comp}} + C_{\text{dma}} & \text{if single-buffered (}S=1\text{)} \end{cases}$$

---

## 二、完整 Python 源码：`coral_costmodel.py`

源文件位于 [examples/ch08/coral_costmodel.py](../../examples/ch08/coral_costmodel.py)（已纳入 `verify_all_standalone.py --host-only` 零依赖宿主回归门禁）：

```python
#!/usr/bin/env python3
"""Static CoralNPU Cost Model & Roofline Autotune Pruner (inspired by triton-ascend/costmodel).

Avoids slow brute-force @triton.autotune sweeps on Verilator RTL (coral-rvv-sim) by
statically predicting DTCM footprint, DMA vs compute cycles, Roofline bottleneck
(Memory-bound vs Compute-bound), and pruning candidate tile configs down to Top-K!
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CoralHardwareConfig:
    """CoralNPU fixed microarchitecture parameters (matches Ch01-Ch12 specs)."""
    itcm_bytes: int = 8 * 1024
    dtcm_bytes: int = 32 * 1024
    stack_and_abi_reserve: int = 8 * 1024     # 4 KiB stack + 256B ABI + .data/.bss safety margin
    vlen_bits: int = 128
    rvv_f32_flops_per_cycle: float = 8.0      # 4 lanes * 2 (FMA) @ VLEN=128
    zvt_i8_ops_per_cycle: float = 512.0       # 16x16x32 MAC = 8192 ops / 16 cycles
    dma_bytes_per_cycle: float = 16.0         # 128-bit AXI DMA bus
    num_cores: int = 4

    @property
    def usable_dtcm_bytes(self) -> int:
        return self.dtcm_bytes - self.stack_and_abi_reserve


@dataclass(frozen=True)
class RooflineReport:
    tile: tuple[int, ...]
    double_buffered: bool
    fits_dtcm: bool
    dtcm_bytes: int
    total_ops: int
    total_bytes: int
    arithmetic_intensity: float
    compute_cycles: float
    dma_cycles: float
    estimated_total_cycles: float
    bottleneck: str  # "OOM_DTCM" | "memory-bound" | "compute-bound"


def estimate_matmul_i8_roofline(
    m: int, n: int, k: int,
    tile_m: int, tile_n: int, tile_k: int,
    *,
    double_buffered: bool = False,
    hw: CoralHardwareConfig = CoralHardwareConfig(),
) -> RooflineReport:
    """Roofline estimate for Zvt INT8xINT8->INT32 tiled matmul on CoralNPU."""
    slots = 2 if double_buffered else 1
    # Working set in DTCM: A(tile_m x tile_k x 1B) + B(tile_k x tile_n x 1B) * slots + C(tile_m x tile_n x 4B)
    dtcm = slots * (tile_m * tile_k + tile_k * tile_n) + tile_m * tile_n * 4
    total_ops = 2 * m * n * k
    num_m = math.ceil(m / tile_m)
    num_n = math.ceil(n / tile_n)
    num_k = math.ceil(k / tile_k)
    # Each output tile loads A and B across K, then stores C once.
    total_bytes = num_m * num_n * (num_k * (tile_m * tile_k + tile_k * tile_n) + tile_m * tile_n * 4)
    ai = total_ops / max(1, total_bytes)

    if dtcm > hw.usable_dtcm_bytes or tile_m % 16 or tile_n % 16 or tile_k % 32:
        return RooflineReport(
            tile=(tile_m, tile_n, tile_k), double_buffered=double_buffered,
            fits_dtcm=False, dtcm_bytes=dtcm, total_ops=total_ops, total_bytes=total_bytes,
            arithmetic_intensity=ai, compute_cycles=math.inf, dma_cycles=math.inf,
            estimated_total_cycles=math.inf, bottleneck="OOM_DTCM",
        )

    compute_cyc = total_ops / (hw.zvt_i8_ops_per_cycle * min(hw.num_cores, num_m * num_n))
    dma_cyc = total_bytes / hw.dma_bytes_per_cycle
    # Single-buffer serializes DMA + compute; double-buffer overlaps cross-core DMA with compute!
    est = max(compute_cyc, dma_cyc) if double_buffered else (compute_cyc + dma_cyc)
    bottleneck = "memory-bound" if dma_cyc > compute_cyc else "compute-bound"
    return RooflineReport(
        tile=(tile_m, tile_n, tile_k), double_buffered=double_buffered,
        fits_dtcm=True, dtcm_bytes=dtcm, total_ops=total_ops, total_bytes=total_bytes,
        arithmetic_intensity=ai, compute_cycles=compute_cyc, dma_cycles=dma_cyc,
        estimated_total_cycles=est, bottleneck=bottleneck,
    )


def estimate_softmax_f32_roofline(
    rows: int, cols: int, block_n: int,
    *,
    hw: CoralHardwareConfig = CoralHardwareConfig(),
) -> RooflineReport:
    """Roofline estimate for 1D-per-row FP32 Fused Softmax (2 live FP32 tiles: x + exp)."""
    dtcm = 2 * block_n * 4
    total_ops = rows * cols * 8          # max, sub, exp (~4), sum, div
    total_bytes = rows * cols * 4 * 2    # 1 read + 1 write (fused, zero intermediate DRAM!)
    ai = total_ops / max(1, total_bytes)
    if dtcm > hw.usable_dtcm_bytes or block_n <= 0 or (block_n & (block_n - 1)):
        return RooflineReport(
            tile=(block_n,), double_buffered=False, fits_dtcm=False, dtcm_bytes=dtcm,
            total_ops=total_ops, total_bytes=total_bytes, arithmetic_intensity=ai,
            compute_cycles=math.inf, dma_cycles=math.inf,
            estimated_total_cycles=math.inf, bottleneck="OOM_DTCM",
        )
    compute_cyc = total_ops / hw.rvv_f32_flops_per_cycle
    dma_cyc = total_bytes / hw.dma_bytes_per_cycle
    est = compute_cyc + dma_cyc
    bottleneck = "memory-bound" if dma_cyc > compute_cyc else "compute-bound"
    return RooflineReport(
        tile=(block_n,), double_buffered=False, fits_dtcm=True, dtcm_bytes=dtcm,
        total_ops=total_ops, total_bytes=total_bytes, arithmetic_intensity=ai,
        compute_cycles=compute_cyc, dma_cycles=dma_cyc,
        estimated_total_cycles=est, bottleneck=bottleneck,
    )


def prune_matmul_autotune(
    m: int, n: int, k: int,
    candidates: list[tuple[int, int, int, bool]],
    *,
    top_k: int = 2,
    hw: CoralHardwareConfig = CoralHardwareConfig(),
) -> list[RooflineReport]:
    """Prune OOM / suboptimal candidates via static Roofline, returning only Top-K for RTL."""
    reports = [
        estimate_matmul_i8_roofline(m, n, k, tm, tn, tk, double_buffered=db, hw=hw)
        for tm, tn, tk, db in candidates
    ]
    feasible = [r for r in reports if r.fits_dtcm]
    feasible.sort(key=lambda r: r.estimated_total_cycles)
    return feasible[:top_k]


def _self_test() -> None:
    hw = CoralHardwareConfig()

    # 1. Matmul 256x256x256 INT8: prune 10 candidates (incl. OOM double-buf 64x64x64 & 128x128x64) -> Top-2!
    candidates = [
        (16, 16, 32, False), (16, 16, 32, True),
        (32, 32, 32, False), (32, 32, 32, True),
        (32, 32, 64, False), (32, 32, 64, True),
        (64, 64, 32, False), (64, 64, 32, True),    # Fits 24 KiB DTCM (24576B) with Ping-Pong!
        (64, 64, 64, True),  (128, 128, 64, False), # OOM (> 24 KiB usable DTCM)
    ]
    top2 = prune_matmul_autotune(256, 256, 256, candidates, top_k=2, hw=hw)
    assert len(top2) == 2
    best = top2[0]
    assert best.fits_dtcm and best.double_buffered and best.dtcm_bytes <= hw.usable_dtcm_bytes
    assert best.tile == (64, 64, 32), best
    oom = estimate_matmul_i8_roofline(256, 256, 256, 64, 64, 64, double_buffered=True, hw=hw)
    assert not oom.fits_dtcm and oom.bottleneck == "OOM_DTCM"

    # 2. Softmax FP32: 4096-element block OOMs DTCM; 256-element block fits cleanly
    sm_oom = estimate_softmax_f32_roofline(32, 4096, block_n=4096, hw=hw)
    sm_ok = estimate_softmax_f32_roofline(32, 256, block_n=256, hw=hw)
    assert not sm_oom.fits_dtcm and sm_ok.fits_dtcm and sm_ok.dtcm_bytes == 2048

    print(
        f"PASS coral_costmodel: pruned 10->2 Zvt INT8 configs "
        f"(best={best.tile}, db={best.double_buffered}, DTCM={best.dtcm_bytes}B/{hw.usable_dtcm_bytes}B, "
        f"est={best.estimated_total_cycles:.0f} cyc, {best.bottleneck}); "
        f"Softmax OOM(4096) rejected, block=256 OK ({sm_ok.dtcm_bytes}B)"
    )


if __name__ == "__main__":
    _self_test()
```

### 10 组 Zvt INT8（`256×256×256`）候选配置实测评估表

运行 `coral_costmodel.py` 后，模型在不到 **1 毫秒**内给出全部 10 组配置的精确评估，自动剔除 2 组 OOM 配置，并把最优 Top-2 交给 `coral-rvv-sim` 做最终硬件周期校验：

| 候选 `(T_M, T_N, T_K)` | 双缓冲 | 能否装入 DTCM | 占用 DTCM | 总 DMA 流量 | 算术强度 | 计算周期 | DMA 周期 | 预测总周期 | 瓶颈判定 | 剪枝决策 |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `(16, 16, 32)` | 否 | ✅ | 2,048 B | 2,359,296 B | 14.2 | 16,384 | 147,456 | 163,840 | `memory-bound` | 剪枝 |
| `(16, 16, 32)` | 是 | ✅ | 3,072 B | 2,359,296 B | 14.2 | 16,384 | 147,456 | 147,456 | `memory-bound` | 剪枝 |
| `(32, 32, 32)` | 否 | ✅ | 6,144 B | 1,310,720 B | 25.6 | 16,384 | 81,920 | 98,304 | `memory-bound` | 剪枝 |
| `(32, 32, 32)` | 是 | ✅ | 8,192 B | 1,310,720 B | 25.6 | 16,384 | 81,920 | 81,920 | `memory-bound` | 剪枝 |
| `(32, 32, 64)` | 否 | ✅ | 8,192 B | 1,310,720 B | 25.6 | 16,384 | 81,920 | 98,304 | `memory-bound` | 剪枝 |
| `(32, 32, 64)` | 是 | ✅ | 12,288 B | 1,310,720 B | 25.6 | 16,384 | 81,920 | 81,920 | `memory-bound` | 剪枝 |
| `(64, 64, 32)` | 否 | ✅ | 20,480 B | 786,432 B | 42.7 | 16,384 | 49,152 | 65,536 | `memory-bound` | **Top-2 保留** |
| **`(64, 64, 32)`** | **是** | ✅ | **24,576 B** | **786,432 B** | **42.7** | **16,384** | **49,152** | **49,152** | `memory-bound` | **Top-1 最优（−70.0%）** |
| `(64, 64, 64)` | 是 | ❌ | 32,768 B | 786,432 B | 42.7 | ∞ | ∞ | ∞ | **`OOM_DTCM`** | 直接拒绝 |
| `(128, 128, 64)` | 否 | ❌ | 81,920 B | 524,288 B | 64.0 | ∞ | ∞ | ∞ | **`OOM_DTCM`** | 直接拒绝 |

> **关键洞察**：从表中可以一眼看清——`(64, 64, 32, double_buffered=True)` 恰好卡满 `24,576 B / 24,576 B` 可用 DTCM，既把外部访存流量压到最小，又靠 Ping-Pong 双缓冲把 16,384 cycles 计算完全隐藏在 49,152 cycles DMA 之内，比朴素 `(16, 16, 32)` 单缓冲提速 **3.33×**！

### 接入 `CoralDriver` / `flaggems_adapter.py` 的方式

在 [第 4 章](../ch04-jit-runtime/03-jit-cache.md) 的 JIT 分派入口或 [8.2 节](../ch08-single-core-coverage/02-single-core-acceptance.md) 的 FlagGems 适配器中，只需不到 10 行胶水代码即可启用静态剪枝：

```python
from coral_costmodel import CoralHardwareConfig, prune_matmul_autotune

def select_coral_matmul_configs(m: int, n: int, k: int, all_configs: list[dict], top_k: int = 2):
    hw = CoralHardwareConfig()
    tuples = [
        (cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], cfg.get("num_stages", 1) >= 2)
        for cfg in all_configs
    ]
    kept = prune_matmul_autotune(m, n, k, tuples, top_k=top_k, hw=hw)
    kept_keys = {(r.tile, r.double_buffered) for r in kept}
    return [
        cfg for cfg in all_configs
        if ((cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"]), cfg.get("num_stages", 1) >= 2) in kept_keys
    ]
```

---

## 三、四大高阶工业扩展机制（Bufferize 接口、注解、TLE 与微核逃生舱）

### 1. 为 `coral.tile_mma` 挂接 `BufferizableOpInterface`（借鉴 FlagTree `TritonTilingExt`）

在第 7 章，如果 `coral.tile_mma` 在 Bufferization 之前以 Tensor 形态存在，上游 One-Shot Bufferization 默认不认识自定义方言操作，会报错 `op was not bufferized`。FlagTree 在 `third_party/spacemit/lib/Dialect/TritonTilingExt/IR/BufferizableOpInterfaceImpl.cpp` 中给出了教科书级解法——通过 **External Model** 把 `BufferizableOpInterface` 挂接到自定义 Op，直接复用 `DestinationStyleOpInterface` 的就地更新语义：

```cpp
// 为 coral.tile_mma 实现 One-Shot Bufferization External Model（参考 FlagTree TritonTilingExt）
struct TileMmaBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          TileMmaBufferizableInterface, coral::TileMmaOp> {

  // A、B 操作数只读；累加器 C 既读又写（就地累加，零额外拷贝！）
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const bufferization::AnalysisState &) const {
    return true;
  }

  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                               const bufferization::AnalysisState &) const {
    auto mma = cast<coral::TileMmaOp>(op);
    return opOperand.getOperandNumber() == mma.getAccOperandIndex();
  }

  bufferization::AliasingValueList getAliasingValues(
      Operation *op, OpOperand &opOperand,
      const bufferization::AnalysisState &) const {
    auto mma = cast<coral::TileMmaOp>(op);
    if (opOperand.getOperandNumber() == mma.getAccOperandIndex())
      return {{mma.getResult(), bufferization::BufferRelation::Equivalent}};
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto mma = cast<coral::TileMmaOp>(op);
    FailureOr<Value> aBuf = getBuffer(rewriter, mma.getA(), options, state);
    FailureOr<Value> bBuf = getBuffer(rewriter, mma.getB(), options, state);
    FailureOr<Value> cBuf = getBuffer(rewriter, mma.getAcc(), options, state);
    if (failed(aBuf) || failed(bBuf) || failed(cBuf))
      return failure();
    coral::TileMmaMemrefOp::create(rewriter, mma.getLoc(), *cBuf, *aBuf, *bBuf, mma->getAttrs());
    bufferization::replaceOpWithBufferizedValues(rewriter, op, *cBuf);
    return success();
  }
};
```

一旦注册该接口，`coral.tile_mma` 就可以无缝与上游 `linalg.generic`、`scf.for` 一起走通单趟 One-Shot Bufferization，并且自动享受累加器 `C` 的零拷贝原地复用。

### 2. `TritonToAnnotation`（源码级编译提示，借鉴 `triton-ascend`）

通用自动分析很难在所有算子上猜中最佳缓冲策略。`triton-ascend` 在 Python 侧提供了 `tl.annotation`（降级为 `annotation.mark` IR），允许算子作者用一行声明直接指导后端而不破坏跨平台兼容性：

```python
# 在 CoralNPU 上可映射为同名自定义注解（非 Coral 后端直接忽略为 no-op）：
# - multi_buffer=2      -> 强制 CoralAllocMultiCachePass 为该张量分配 Ping-Pong 双槽
# - mem_scope="dtcm"    -> 锁定驻留 32 KiB DTCM，禁止溢出到片外 SRAM
# - rvv_lmul=4          -> 强制向量化器选用 LMUL=4（如 9.2 节 sum_vec_acc_m4）
```

### 3. `TLE` 显式多级存储抽象与 `smt_rvisa` 手写微核逃生舱（借鉴 FlagTree）

对于通用自动编译器难以榨干最后 15% 硬件极限的算子（例如 FlashAttention 的 Online Softmax + Zvt 交替循环、超低比特 INT4 解包微核），FlagTree 提供了两层渐进式逃生舱：

1. **中层 `TLE`（Triton-Like Extensions）**：在 Triton Python 语法内显式暴露 `alloc(scope="dtcm")`、目标传递式 `descriptor_load(dst=tile_a, ...)` 与 4D `view(..., packed_size=(16, 32))`，让性能工程师显式掌控 DTCM 布局与双缓冲节奏，而不必手写一行汇编；
2. **底层 Raw Microkernel 逃生舱（对标 `smt_rvisa`）**：在普通 Triton Kernel 中用 `coral.raw_region` / 外部 `extern "C"` C+Intrinsics 微核替换最核心的内层循环，外层的 Grid 切分、DMA 搬运、PyTorch / FlagGems 接入全部继续复用 Triton 主线：

```python
# 概念示例：外层网格与片外 DMA 交给 Triton-Coral，最热的内层 16x16x32 Zvt 微核走逃生舱
@triton.jit
def flash_attn_coral_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, stride_m, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * stride_m + tl.arange(0, BLOCK_M)
    # 1. 外层地址计算与 DTCM 加载由 Triton-Coral 自动完成（Ch05 + Ch10）
    q_tile = tl.load(Q_ptr + offs)
    k_tile = tl.load(K_ptr + offs)
    v_tile = tl.load(V_ptr + offs)
    # 2. 热点内循环通过 extern_elementwise / 内联微核符号调用预先验证好的 RVV/Zvt 汇编微核
    #    （如 9.2 节风格，编译后经 lld 直接与 libcoral_microkernels.a 静态链接，零运行时开销！）
    scores = tl.extra.coral.zvt_qk_16x16x32(q_tile, k_tile)
    out_tile = tl.extra.coral.rvv_online_softmax_pv(scores, v_tile)
    tl.store(O_ptr + offs, out_tile)
```

---

## 四、面向 `triton-coral` 实践仓库的 P0 / P1 / P2 落地路线图

如果你正在 `triton-coral` 仓库按章亲手实现整个后端，建议按以下优先级分批合入本章能力（切忌一开始就全量堆叠）：

| 优先级 | 推荐落地时机 | 具体要做的事 | 预期收益 |
| --- | --- | --- | --- |
| **P0（必做）** | 完成 Ch05–Ch06 后 | ① 合入 `CoralLoopPtrCarryPass`（`i1→i8` + 未规整指针守卫）；② 在 `PassManager` 显式跳过 LLVM 24 `remove-dead-values`；③ 归约代码生成切换到 **向量累加器 + `tu` + 单次末位 `vredsum`/`vredmax`** | 杜绝中端静默错误；归约动态指令数 **−60% ~ −80%** |
| **P1（核心加速）** | 完成 Ch07–Ch08 后 | ① 合入 `CoralSinkI1ProducersPass`；② 接通 `coral_costmodel.py` 自动剪枝 `@triton.autotune`；③ 为 `coral.tile_mma` 挂接 `BufferizableOpInterface` 并启用离线 4D 权重预打包 `linalg.mmt4d` | 压低 DTCM 峰值防 OOM；RTL 调优耗时降 **5×**；GEMM 消除在线重排 |
| **P2（可选实验：魔改多核与极限优化）** | 若推进 Ch10–Ch12 实验篇 | ① 合入 `CoralAutoBlockifyPass`（4 核持久化核）与 `CoralAllocMultiCachePass`（自动 Ping-Pong 双缓冲）；② 补齐 `CycleDetector` 同步图判环；③ 为 Attention / INT4 开放微核逃生舱 | 消灭小 Grid 队列开销；多核 DMA 与计算自动重叠 |

---

## 五、本地独立验证

运行静态 Roofline 代价模型自检（零外部依赖，瞬间完成）：

```bash
python3 -B docs/codex/triton-coral/examples/ch08/coral_costmodel.py
```

预期输出：

```text
PASS coral_costmodel: pruned 10->2 Zvt INT8 configs (best=(64, 64, 32), db=True, DTCM=24576B/24576B, est=49152 cyc, memory-bound); Softmax OOM(4096) rejected, block=256 OK (2048B)
```

同时运行全书总验收入口，确认第 1–12 章所有参考代码、文档链接、锚点与编译门禁全部绿灯：

```bash
python3 -B docs/codex/triton-coral/examples/verify_all_standalone.py --host-only
```

---

## 导航

- 上一节：[9.3 节：片上 DTCM 压峰、`AutoBlockify` 持久化核与自动 Ping-Pong 双缓冲](03-npu-dtcm-blockify-multibuffer.md)
- 返回本章：[第 9 章导读](README.md)
- 下一章（可选实验篇 · 魔改分层与多核）：[第 10 章：单核多级存储与显式 DMA（coral_mem）](../ch10-single-core-memory/README.md)
- 返回：[全书总目录](../../README.md)
