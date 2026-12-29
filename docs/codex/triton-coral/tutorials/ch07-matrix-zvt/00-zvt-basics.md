# 7.0 节：从零理解 Zvt 矩阵扩展（最基础入门） `[已验证]`

如果你是第一次接触 **矩阵扩展（Zvt）**、**Tile（分块）**、**K-major 打包**，或者疑惑“第 6 章已经有 RVV 向量指令了，为什么第 7 章还要做 Zvt？”，先读完本节，后面 [7.1–7.4](README.md) 会轻松很多。

---

## 一、一句话理解：标量、RVV 与 Zvt 到底差在哪里？

计算矩阵乘 `C[M, N] += A[M, K] × B[K, N]` 的本质，是反复做 **乘加（MAC：`c += a * b`）**。三种硬件的区别就是“一条指令一次算多少、数据复用有多高”：

| 计算形态 | 每条指令的 MAC 数 | 寄存器形态 | 访存复用率 | 说明 |
| :--- | :---: | :--- | :---: | :--- |
| **标量 RV32IMF** | **1 次**（`fmadd.s`） | 标量 `f0–f31` | 极低 | 每次都要从 DTCM 读 `a` 和 `b` |
| **1D 向量 RVV（`Zve32f`）** | **4 次** FP32（`vfmacc.vf`） | 1D 向量 `v0–v31`（128 bit） | 中等 | 广播 1 个 `a`，复用 4 个 `b` |
| **2D 矩阵 Zvt（`Zvtbase`）** | **整块二维外积**（`vtmms.tvv` / `vtfmm.tvv`） | **2D 累加器 `mt0`** | **极高** | 一条指令把 `A` 一列和 `B` 一行做全外积，结果常驻 `mt0` |

```mermaid
flowchart LR
  subgraph Scalar["标量: 1x1"]
    S1["1 个 a"] --> SM["1 个 MAC"]
    S2["1 个 b"] --> SM
  end
  subgraph RVV["RVV 1D: 1x4"]
    R1["广播 a"] --> RM["4 个并发 MAC"]
    R2["4 个 b (v4)"] --> RM
  end
  subgraph ZVT["Zvt 2D 外积 Tile: mt0"]
    Z1["A 的 K-major 条带 (v8)"] --> ZM["2D Tile 累加器 mt0"]
    Z2["B 的 K-major 条带 (v16)"] --> ZM
  end
```

---

## 二、新手必懂的 6 个名词

1. **Tile（分块）**：CoralNPU 单核片上只有 **32 KiB DTCM**（扣除 ABI 与栈后可用约 20–24 KiB），放不下大矩阵。所以编译器把大矩阵切成硬件能直接消化的原子小块：
   - **INT8 → INT32**：逻辑 tile **`16×16×32`**（微内核每轮处理 `TK=4`，循环 8 次）；
   - **FP16 / FP32**：逻辑 tile **`16×16×16`**。
2. **Accumulator（Tile 累加器 `mt0`）**：专门存放 2D 部分积结果 `C` 的硬件矩阵寄存器（注意是 **`mt0`**，不是标量寄存器 `t0`）。
3. **Widening（扩位累加 `INT8 × INT8 → INT32`）**：两个 `int8` 相乘最大可达 `(-128)×(-128) = 16384`，加几十次就爆 `int8` 和 `int16`，所以 `mt0` 内部必须用 `int32` 累加。
4. **K-major 打包（Layout Packing）**：把矩阵内存排布成“沿 `K` 步进时 `A` 和 `B` 都按行连续”，下面用手算彻底讲清楚。
5. **`mstatus` 三级使能开关**：RISC-V 默认关闭浮点、向量与矩阵单元，不打开会直接 trap：
   - `0x6000`：FPU（`FS`）
   - `0x6600`：FPU + RVV（`FS + VS`，Coral `start.S` 默认值）
   - **`0x60006600`**：FPU + RVV + Zvt（`FS + VS + Zvt`）
6. **`vtdiscard`（释放 Tile 状态）**：Zvt 与 RVV 共享部分内部资源。每次 Zvt 计算结束、准备返回普通 RVV 或标量代码前，**必须执行 `vtdiscard`** 清理活跃 Tile 状态。

---

## 三、手算小例子：为什么必须做 K-major 打包？

以最小的 `2×2` 矩阵乘 `C = A × B` 为例，按**外积视角**展开是 2 次外积相加：

- **`k = 0`**：取 `A` 的**第 0 列** `[a00, a10]^T` 与 `B` 的**第 0 行** `[b00, b01]` 做外积；
- **`k = 1`**：取 `A` 的**第 1 列** `[a01, a11]^T` 与 `B` 的**第 1 行** `[b10, b11]` 做外积。

矛盾出现了：在常规行主序内存里，**`A` 的第 0 列 `[a00, a10]` 不连续**（中间隔着 `a01`），而向量加载指令 `vle8.v` / `vle32.v` 一次只能连续读一行！

解法很简单：计算前把 `A[M, K]` **转置打包成 `ap[K, M]`**（每行存放同一 `k` 下的所有 `m`）；而 `B[K, N]` 每行本来就是同一 `k`，直接按行拷贝进 `bp[K, N]`。这样在微内核循环里，`vle8.v` / `vle32.v` 就能以最高效的 unit-stride 连续喂给 `vtmms.tvv` / `vtfmm.tvv`！（具体打包 C 代码见 [7.3 节 `coral_zvt_host.c`](03-zvt-lowering.md)。）

---

## 四、DTCM 内存预算怎么手算？

```text
0x10000 ── 0x10100   ABI 参数帧 (256 B)
0x10100 ── 0x12000   .rodata / .data / .bss (静态数组)
0x12000 ── 0x17000   动态 I/O 与 Tile 缓冲池 (20 KiB)
0x17000 ── 0x18000   栈区 (4 KiB, sp 初始指向 0x18000)
```

以单个 INT8 原子块 `16×32×16` 为例：`A` 占 `512 B`、`B` 占 `512 B`、`C(i32)` 占 `1024 B`，打包缓冲 `ap/bp`（每次 `TK=4`）仅各 `64 B`——全部加起来不到 `2.2 KiB`，完全装得下片上 DTCM。

---

## 五、新手最常踩的 5 个坑（FAQ）

1. **为什么 `msetmtype` 和 `msettn` 之间不能插 `vsetvli`？** — Zvt 状态机对配置序列敏感，插 `vsetvli` 会破坏硬件 tile 配置。完整安全序列见 [7.3 节](03-zvt-lowering.md)。
2. **为什么忘写 `vtdiscard` 会导致后面 RVV 出错？** — 残留的活跃 Tile 状态会干扰后续 RVV/标量访存与寄存器状态。
3. **为什么编译 Zvt 汇编必须加 `-march=..._zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm`？** — 普通 `rv32imf_zve32f` 不认识 Zvt 助记符；而默认不开启 Zvt 的普通内核不要乱加，以免污染缓存键。
4. **为什么默认 `coral-rvv-sim` 跑不了 Zvt ELF？** — 官方 `coralnpu` 确实内置 Zvt RTL，但默认 `coral-rvv-sim` 构建未开 `-DZVT_ON`；在线 Zvt 仿真需要 `smoke_die_vme`（见 [7.4 节](04-zvt-acceptance.md)）。
5. **为什么 `C` 不能和 `A` 或 `B` 共享缓冲？** — 原地覆盖会导致 K 循环后续步读到已经被污染的输入，[7.2 节](02-coral-dialect.md) 会在编译期做根缓冲别名拦截。

## 导航

- 上一节：[第 7 章总览](README.md)
- 下一节：[7.1 节：`tl.dot` 契约与 `DotToLinalg` 转换](01-dot-contract.md)
- 返回：[全书总目录](../../README.md)
