# L08.3 Vortex MPM 性能剖析与后端优化：IPC、分歧率、寄存器溢出与 LMEM 布局

功能跑通只是起点，不是终点。这一节基于本机 Vortex 运行时真实的性能计数器框架（`/home/kaikai/vortex-word/vortex/sw/runtime/common/perf.cpp`），讲清**怎么采集 Vortex 硬件级指标**、**怎么读懂瓶颈在算力/访存还是分歧**，以及**面向 LLVM `RISCV` + Vortex 后端的 5 项高收益优化手段**。

## 一、采集 Vortex MPM（Machine Performance Monitor）指标

核对本机 `vortex/sw/runtime/common/perf.cpp`，Vortex 运行时通过环境变量 `VORTEX_PROFILING` 选择性能计数类别（`mpm_class`），并在 host 侧调用 `vx_device_dump_perf(hdevice, stdout)` 输出结构化的 `PERF:` 报告：

```bash
# 按需选择 MPM 类别运行（具体枚举值见 vortex/hw/VX_types.h 中的 VX_DCR_MPM_CLASS_*）
# 0 = BASE (cycles / instrs / IPC)
# 1 = CORE (调度器空闲、活跃/停顿 warp、各流水级 stall、分歧分支数、load 延迟)
# 2+ = ICACHE / DCACHE / LMEM / L2 / L3 命中率与 bank/MSHR 冲突
VORTEX_DRIVER=simx VORTEX_PROFILING=1 ./host_sgemm
```

### 核心指标解读表（对应 `perf.cpp` 中 `CoreCounters` 与 `CacheCounters`）

| 指标字段 | 物理含义 | 异常阈值 / 诊断信号 | 优先检查方向 |
|---|---|---|---|
| `cycles` / `instrs` (`IPC`) | 总周期与退役指令数 | IPC 远低于 `issue_width × SIMD_width` | 继续看下方 stall 与 divergence 分解 |
| `sched_idle` / `active_warps` | 调度器空转周期与并发活跃 warp | `active_warps` 长期只有 1（4 warp 核只用 25%） | 增大 grid/block 规模，或检查 `vx_bar` 过密导致 warp 互相空等 |
| `branches` vs `divergence` | 总分支数 vs 发生分歧的分支数 | `divergence / branches` 偏高 | 核查 `RISCVTTIImpl::getValueUniformity` 是否把 uniform 循环误判为分歧，或漏用 `+zicond` |
| `stall_scrb`（Scoreboard） | 数据相关（RAW/WAW）等待停顿 | 占比最高且 `load_lat` 高 | 访存延迟未隐藏：加大每线程独立指令级并行（ILP / 循环展开）或提升活跃 warp 数 |
| `stall_lsu` / `dcache.miss_r` | LSU 队列满 / D-Cache 读缺失 | `dcache` 命中率低或 `mshr_st` 高 | 检查跨 lane 访存是否合并（Coalesced），把 AoS 改为 SoA；引入 `__shared__` 复用 |
| `lmem.bank_st` | LMEM Bank 冲突停顿 | 共享内存算子（SGEMM/Reduction）冲突率高 | 核对 `VX_CFG_LMEM_NUM_BANKS = VX_CFG_NUM_LSU_LANES`，给二维 shared 数组加 `+1` padding |
| `stall_ibuf` / `icache.miss_r` | 取指缓存缺失 | 循环体过大（过度展开导致 I-Cache 抖动） | 适度收紧 `-mllvm -unroll-threshold` |

## 二、面向 Vortex 的 5 项编译器与核函数优化实战

### 优化 1：减少无谓 `vx_split`——精准 Uniformity 与 Zicond 无分支化

- **问题**：如果 `RISCVTTIImpl::getValueUniformity`（[L04.1](../04-simt-ir-and-cfg/01-cta-and-uniformity.md)）漏标了 `blockIdx`/`gridDim`/`blockDim` 或 `CTA_ID`/`CTA_SIZE` 为 `AlwaysUniform`，会导致 `for (int k0 = 0; k0 < K; k0 += T)` 这类全 warp 一致的循环也被插上 `vx_split`/`vx_join`，平白增加大量 `divergence` 计数和 IPDOM 压栈开销！
- **检查法**：对 SGEMM / Reduction 的反汇编统计 `vx_split` 数量：
  ```bash
  llvm-objdump -d kernel.elf | rg -c '\bvx_split\b'
  ```
  `tiled_sgemm`（[L09.1](../09-verification-and-porting/01-operator-verification-suite.md)）的外层 `k0` 循环与内层 `k` 循环都必须是 uniform 分支（**0 条 `vx_split`**），仅边界赋值通过 `+zicond`（整数）或 [L05.3](../05-simt-isel-and-mir/03-machine-branch-and-zicond.md) 的位选择（浮点）完成无分支补零！

### 优化 2：寄存器压力与 Per-Hart 栈溢出（Spill）治理

RV64 只有 32 个整数寄存器（`x0..x31`）与 32 个浮点寄存器（`f0..f31`）。在 Vortex 上，每一次寄存器 spill（`sd`/`ld` 到私有栈）都会走 LSU 访问全局/D-Cache 内存，代价极高！
- **定量观测命令**：
  ```bash
  # 统计核心热点函数内的栈访存指令数量（sp 基址的 ld/sd/flw/fsw）
  llvm-objdump -d kernel.elf \
    | awk '/<__vx_kentry_.*sgemm/,/^$/' \
    | rg -c '\b(ld|sd|lw|sw|flw|fsw)\b.*\(sp\)'
  ```
- **编译器侧抓手**：
  - 在 `RISCVVortexKEntryPass` 中把 `.body` 标为 `internal` 让 `-O2` 内联进 `__vx_kentry_*`，直接省掉一次 `ra`/callee-saved 保存与栈帧开支；
  - 对外层小循环（如 SGEMM `T=4` 的内层 `for (k = 0; k < 4; ++k)`）允许完全展开（`#pragma unroll`），把 `As`/`Bs` 标量加载和 `fmadd.s` 交错排布以隐藏 `stall_scrb`；但严禁无节制展开导致 `sp` 溢出暴涨。

### 优化 3：LMEM Bank 冲突消除（`+1` 列填充）

核对本机 `VX_config.toml` 第 380 行：`VX_CFG_LMEM_NUM_BANKS = VX_CFG_NUM_LSU_LANES`。当同一 warp 的 4 条 lane 按列访问 `Bs[k][threadIdx.x]` 时，若行宽恰好是 bank 数的整数倍（如 `T = 4`），按列跨步会全部撞到同一个 bank，推高 `lmem.bank_st`！

```cpp
// 优化前：4x4 矩阵按列读容易撞同一 bank
__shared__ float As[T][T], Bs[T][T];

// 优化后：列维 +1 padding（多占仅 16B LMEM），打散跨行 bank 映射
__shared__ float As[T][T + 1], Bs[T][T + 1];
```

### 优化 4：全局访存合并与栈交错意识

- 本机 `VX_config.toml` 已开启 `VX_CFG_LSU_STACK_INTERLEAVE_ENABLE = true`（优化每线程私有栈跨 lane 交错访问）；
- 在全局显存上，保证相邻 `threadIdx.x` 访问相邻地址（如 `a[row * K + threadIdx.x]` 而非 `a[threadIdx.x * K + col]`），让同一 warp 的 4 条 lane 合并落入同一条 D-Cache Line，直接把 `dcache.reads` 与 `stall_lsu` 压到 1/4！

### 优化 5：FMA 融合、Warp Shuffle 替代 LMEM 与可选 TFU

- **FMA 融合**：开启 `-ffp-contract=fast`（在满足浮点容差前提下），让 `acc += a * b` 编成单条 `fmadd.s` 而非 `fmul.s` + `fadd.s`，直接减半关键路径指令数；
- **Warp 内归约去 LMEM**：当 `stride < warpSize (4)` 时，用 [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md) 的 `vx_shfl_down` 替代 LMEM 读写和 `__syncthreads()`，既消除了最后两轮屏障停顿，又省掉 LMEM 带宽；
- **可选 TFU 快路径**：在允许近似超越函数且硬件开启 `VX_CFG_EXT_TFU_ENABLE=true` 的配置下，将 `__expf`/`rsqrtf` 映射到 `CUSTOM2` TFU 单指令，替代几十周期的标量 `libm` 软件多项式求值。

## 三、优化前后必须成对留存的 4 项基线记录

每次做完一项优化，在报告里必须成对记录 **Before / After**（确保正确性与收益双达标）：
1. **数值正确性**：优化后版本与 CPU 参考实现逐元素比对通过（含非整块边界）；
2. **静态指令特征**：热点函数代码字节数、`vx_split` 数量、`(sp)` spill 访存次数；
3. **动态性能指标**：`VORTEX_PROFILING=1` 下的 `cycles`、`instrs`、`IPC`、`divergence`、`stall_scrb`、`stall_lsu`；
4. **缓存/LMEM 指标**：`dcache` 命中率与 `lmem.bank_st`。

## 常见反例

| 反例 | 为什么会得出假优化结论 |
|---|---|
| 只看静态汇编少了 5 条指令，不跑 `VORTEX_PROFILING` 测周期 | 循环展开后指令数看似少了，但寄存器溢出或 I-Cache 缺失反而让总 `cycles` 翻倍 |
| 为了提速顺手删掉屏障或开 `-ffast-math` 不重跑边界/容差校验 | 速度变快是因为算错了 |
| 在 4-element 极小输入上对比优化前后 IPC | 启动固定开销（`vx_start.S` + 参数加载）占了 90%，完全看不出热点差异 |

## 这一节的产出

- 掌握 `VORTEX_PROFILING` MPM 报告采集与瓶颈归因方法。
- 建立面向 LLVM `RISCV` + Vortex 的 5 项系统化优化清单与 Before/After 量化记录规范。

下一章 [L09.1 全阶梯算子压测套件：七组编译器 Bug 探针源码与正负例验收](../09-verification-and-porting/01-operator-verification-suite.md)用真实算子把前面所有子系统一次压爆。

---

[上一节 · L08.2](02-simx-trace-and-disasm.md) · [本章目录](README.md) · [下一节 · L09.1](../09-verification-and-porting/01-operator-verification-suite.md)
