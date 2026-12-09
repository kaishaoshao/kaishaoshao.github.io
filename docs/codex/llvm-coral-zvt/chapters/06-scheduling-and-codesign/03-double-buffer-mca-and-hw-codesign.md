# L06.3 双缓冲 GEMM 甘特图实战：顺序单发射 vs 乱序队列 vs 共享/独立端口协同实验

## 1. 现场问题（Symptom）：我们明明建了独立的 `CoralUnitTileMem` 和 `CoralUnitTileMMA`，为什么甘特图里它们**没有重叠**？！

来看我们为双缓冲 GEMM 内层循环准备的 `examples/gemm_tile_loop.s`：

```asm
vtle8 t0, 0(a0)
vtmms.tvv mt0, v8, v10
vtle8 t1, 0(a1)
vtmms.tvv mt1, v9, v11
addi a0, a0, 16
addi a1, a1, 16
```

直觉上：`vtle8` 用的是 `CoralUnitTileMem`（4 拍），`vtmms.tvv` 用的是 `CoralUnitTileMMA`（16 拍），两个端口完全独立！那么 `[0,2] vtle8 t1, (a1)` 应该在 `[0,1] vtmms.tvv mt0` 发射后的**第 2 拍立刻并行发射**，把 4 拍的搬运延迟完全藏进 16 拍的矩阵乘里——对吗？

**跑一下 `llvm-mca -timeline` 看真相**：

```bash
llvm-mca -mtriple=riscv32 -mcpu=coral-rv32 \
  -iterations=10 -timeline -timeline-max-iterations=2 examples/gemm_tile_loop.s
```

实测输出的真实甘特图：

```text
Iterations:        10
Instructions:      60
Total Cycles:      341
Block RThroughput: 32.0

Timeline view:
                    0123456789          0123456789          0123456789         
Index     0123456789          0123456789          0123456789          012345678

[0,0]     DeeeE.    .    .    .    .    .    .    .    .    .    .    .    .  .   vtle8	t0, (a0)
[0,1]     .DeeeeeeeeeeeeeeeE  .    .    .    .    .    .    .    .    .    .  .   vtmms.tvv	mt0, v8, v10
[0,2]     .    .    .  DeeeE  .    .    .    .    .    .    .    .    .    .  .   vtle8	t1, (a1)
[0,3]     .    .    .    . DeeeeeeeeeeeeeeeE .    .    .    .    .    .    .  .   vtmms.tvv	mt1, v9, v11
[0,4]     .    .    .    .    .    .    . DE .    .    .    .    .    .    .  .   addi	a0, a0, 16
[0,5]     .    .    .    .    .    .    .  DE.    .    .    .    .    .    .  .   addi	a1, a1, 16
```

**惊人的发现**：
- `[0,0] vtle8` 在 cycle 0 发射（`D`），cycle 4 完成（`E`）；
- `[0,1] vtmms.tvv mt0` 在 cycle 1 发射，cycle 17 完成；
- **`[0,2] vtle8 t1` 竟然足足等了 12 拍，直到 cycle 13 才发射，刚好在 cycle 17 与 `[0,1]` 同拍完成！**
- 紧接着 `[0,4] addi a0` 甚至等到了 cycle 32 才发射，导致整个 10 轮迭代耗时 **341 拍**（而不是 320 拍的理论 MMA 吞吐极限）！

## 2. 底层原理（Under the Hood）：甘特图里的微架构真相

为什么独立端口的 `[0,2] vtle8` 和 `[0,4] addi` 被卡住了？

答案就在 `RISCVSchedCoralZvt.td` 的第一行：

```tablegen
let MicroOpBufferSize = 0; // In-order execution
```

在 LLVM MCA 的 `InOrderIssueStage` 模型中，**`MicroOpBufferSize = 0` 意味着严格顺序发射 + 顺序写回（In-Order Commit）**！
- 为了防止短延迟指令（4 拍的 `vtle8`、1 拍的 `addi`）越过前面 16 拍的 `vtmms.tvv` 提前写回寄存器堆（WAW/精确异常冲突），顺序核流水线会**故意推迟短延迟指令的发射时间**，使它的 `E`（Execute Complete）不早于前一条指令的 `E`：
  - `[0,1]` 完成在 cycle 17 → 4 拍的 `[0,2]` 最早只能在 `17 - 4 = cycle 13` 发射；
  - `[0,3]` 完成在 cycle 33 → 1 拍的 `[0,4]` 最早只能在 `33 - 1 = cycle 32` 发射！

> **这就是芯片架构师做软硬件协同设计（HW/SW Co-design）最核心的洞察**：
> 硬件团队即使花面积做了独立的 `TileMem` 和 `TileMMA` 端口，如果控制前端仍然是严格顺序写回（无解耦矩阵发射队列 / Scoreboard 乱序完成），双缓冲搬运与标量循环控制依然会被卡出大量气泡！

## 3. 三组软硬件协同对照实验（Co-Design Lab）

借助刚才的 `RISCVSchedCoralZvt.td`，你可以只改 2 行 TableGen，在 30 秒内做完三组极具价值的微架构假设实验：

| 实验编号 | 微架构假设 | `RISCVSchedCoralZvt.td` 改法 | 预期甘特图与 `Total Cycles` 变化 |
| --- | --- | --- | --- |
| **Exp 1（基线）** | 严格顺序单发射 + 独立端口 | `MicroOpBufferSize = 0`, `IssueWidth = 1`, 独立 `CoralUnitTileMem` & `CoralUnitTileMMA` | 实测 `Total Cycles = 341`，`Block RThroughput = 32.0`，`vtle8`/`addi` 被拖到 `vtmms` 尾部 |
| **Exp 2（解耦队列）** | 带解耦发射队列 / 乱序完成（类 NPU Async Queue） | `MicroOpBufferSize = 16`, `IssueWidth = 2`, 保留独立端口且 `BufferSize = 4` | `[0,2] vtle8` 立刻在 cycle 1/2 重叠发射，`addi` 完全藏进 MMA 阴影，`Total Cycles` 逼近 320 拍极限 |
| **Exp 3（端口合并）** | 省面积方案：`TileMem` 与 `TileMMA` 共用同一个 Tile 端口 | `WriteCoralTileMem` 与 `WriteCoralTileMMA` 同指向 `CoralUnitTileMMA` | `Block RThroughput` 从 `32.0` 恶化为 `34.0`（2×16 + 2×1），端口竞争立刻暴露在 `Resource pressure` 表中 |

## 4. 调度软件侧的应对：如何在顺序核上也能隐藏气泡？

假设硬件已经流片（`MicroOpBufferSize = 0` 无法更改），编译器还能做什么？
1. **指令重排（软件流水 Software Pipelining）**：把 `addi a0, a0, 16`、`addi a1, a1, 16` 放到 `vtle8` 之后、`vtmms.tvv` 之前（而不是放在 16 拍的 `vtmms.tvv` 后面被堵住）；
2. **展开与流水 MMA 阵列**：若硬件 MMA 是 4 拍流水线（`Latency = 16, ReleaseAtCycles = [4]`），同时交替发射 `mt0`/`mt1`/`mt2`/`mt3` 四组独立累加器，就能把 `Block RThroughput` 直接压缩 4 倍！

## 5. 刻意破坏实验（Break-It Lab）：验证 `Latency` 与 `ReleaseAtCycles` 的独立影响

在 `RISCVSchedCoralZvt.td` 中做两次微调并重跑 `llvm-mca -timeline examples/gemm_tile_loop.s`：
1. 保持 `Latency = 16`，把 `WriteCoralTileMMA` 的 `ReleaseAtCycles` 从 `[16]` 改为 `[4]`：观察 `Block RThroughput` 如何从 `32.0` 骤降为 `8.0`；
2. 再把 `Latency` 改为 `8`、`ReleaseAtCycles` 保持 `[16]`：观察 `Block RThroughput` 纹丝不动（仍是 `32.0`，由端口占用决定），而单次迭代延迟减半！

这个实验能让你彻底区分 **Latency（延迟）** 与 **RThroughput / ReleaseAtCycles（倒数吞吐）** 这两个最容易混淆的性能指标。

## 6. 进阶思考（Deep Dive）

- `llvm-mca` 是静态单核模型，它看不到外部 DRAM 带宽拥塞和 DMA 双缓冲同步等待。思考：当你的 CoralNPU 核函数在片上 DTCM 命中率 100% 时，`llvm-mca` 与真实 RTL 的误差通常在什么量级？当发生片外访存抖动时，又该如何把 `llvm-mca` 的计算瓶颈分析与片外带宽 Roofline 模型结合起来？

第 6 章完成了从调度器源码原理到甘特图微架构协同的跨越。最后一章，我们把全书收束为**工业级 CI 回归门禁、TableGen 排错手册、RTL 校准与向上衔接 `triton-coral` 的契约** → [第 7 章 工程化验证与上游化](../07-verification-and-upstream/README.md)。
