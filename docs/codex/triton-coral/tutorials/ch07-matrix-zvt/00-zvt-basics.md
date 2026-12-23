# 7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）

如果你是第一次接触 **矩阵扩展（Zvt）**、**Tile（分块）**、**K-major 打包**、或者疑惑“为什么已经有 RVV 向量指令了，还需要 Zvt？”，先读完本节再看 [7.1–7.4](README.md) 会顺畅得多。

---

## 1. 一句话理解：标量、RVV 与 Zvt 到底差在哪里？

做矩阵乘 `C[M, N] += A[M, K] × B[K, N]` 时，核心就是**反复算乘加（MAC：`c += a * b`）**。三种硬件形态的区别可以用“一次搬多少、一次算多少”直观对比：

| 计算模式 | 每次指令算多少次 MAC | 寄存器形态 | 访存复用率 | CoralNPU 实测 / 说明 |
| --- | --- | --- | --- | --- |
| **标量 RV32IMF** | **1 次**（`fmadd.s`） | 标量 `f0–f31` | 极低（每次都要从 DTCM 读 `a` 和 `b`） | 官方 `03-matmul` `16×16×16`：**`114,051` cycles** |
| **1D 向量 RVV（`Zve32f`, VLEN=128）** | **4 次** FP32（`vfmacc.vf`） | 一维向量 `v0–v31`（每条 128 bit = 4×f32） | 中等（广播 1 个 `a`，复用 4 个 `b`） | 官方 `03-matmul` `16×16×16`：**`57,462` cycles**（**`1.98×`**） |
| **2D 矩阵 Zvt（`Zvtbase`）** | **外积级 Tile 累加**（`vtmms.tvv` / `vtfmm.tvv`） | **二维 Tile 累加器 `mt0`** | **极高**（一条指令把 `A` 的一列和 `B` 的一行做全二维外积） | 本仓已用锁定 `llvm-zvt` 编出 **真实 `10,600 B` RV32+Zvt ELF** |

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
    Z1["A 的 K-major 条带 (v0)"] --> ZM["2D Tile 累加器 mt0"]
    Z2["B 的 K-major 条带 (v4)"] --> ZM
  end
```

---

## 2. 新手必懂的 6 个基础名词

1. **Tile（分块）**
   CoralNPU 只有 **32 KiB DTCM**（扣除 ABI、栈区后约 **24 KiB 可用**），装不下大矩阵（比如 `1024×1024`）。所以编译器把大矩阵切成小方块（Tile）一次算一块，在 Coral 上最小原子块是：
   - **INT8 → INT32**：`M=16, N=16, K=32`（硬件每次消化 `TK=4` 行，循环 8 次）
   - **FP16 / FP32**：`M=16, N=16, K=16`
2. **Accumulator（累加器 `mt0`）**
   矩阵乘沿着 `K` 方向不断把部分积加到同一个结果矩阵 `C` 上。`mt0` 就是专门存放这块二维结果矩阵 `C` 的硬件 Tile 寄存器（注意：**是 `mt0`，不是通用标量寄存器 `t0`！**）。
3. **Widening（扩位累加：`INT8 × INT8 → INT32`）**
   两个 8-bit 整数相乘最大是 `(-128) × (-128) = 16384`，加几十次就爆 `int8`（上限 127）和 `int16`（上限 32767）。所以硬件在累加器 `mt0` 里用 **32-bit `int32`** 存中间结果，算完再决定要不要量化回 `int8`。
4. **K-major 打包（Layout Packing）**
   **最容易蒙圈的概念！** 下面用 `2×2` 手算彻底讲明白。
5. **`mstatus` 硬件使能位（三级开关）**
   RISC-V 为了省电，默认把浮点、向量、矩阵单元全关着——直接跑指令会触发非法指令异常（trap）：
   - `0x6000`：仅开 **FPU（FS）**
   - `0x6600`：开 **FPU + RVV（FS + VS）**（Coral `start.S` 默认值）
   - **`0x60006600`**：开 **FPU + RVV + Zvt（FS + VS + Zvt）**（`lui t0, 0x60000; addi t0, t0, 0x600; csrs mstatus, t0`）
6. **`vtdiscard`（释放 Tile 状态）**
   Zvt 和 RVV 共享部分内部状态/向量口。每次 Zvt 计算完毕、准备返回普通 RVV/标量代码前，**必须执行 `vtdiscard`** 清理活跃 Tile 状态。

---

## 3. 手算小例子：为什么必须做 K-major 打包？

假设我们要算一个最简单的 `2×2` 矩阵乘 `C = A × B`（`M=2, N=2, K=2`）：

$$
A = \begin{pmatrix} a_{00} & a_{01} \\ a_{10} & a_{11} \end{pmatrix}, \quad
B = \begin{pmatrix} b_{00} & b_{01} \\ b_{10} & b_{11} \end{pmatrix}
$$

按**外积视角**展开，`C` 其实是 **2 次外积相加**（`k=0` 一次，`k=1` 一次）：

- **`k = 0`**：取 `A` 的**第 0 列** $\begin{pmatrix} a_{00} \\ a_{10} \end{pmatrix}$ 和 `B` 的**第 0 行** $\begin{pmatrix} b_{00} & b_{01} \end{pmatrix}$
  $$\begin{pmatrix} a_{00}b_{00} & a_{00}b_{01} \\ a_{10}b_{00} & a_{10}b_{01} \end{pmatrix}$$
- **`k = 1`**：取 `A` 的**第 1 列** $\begin{pmatrix} a_{01} \\ a_{11} \end{pmatrix}$ 和 `B` 的**第 1 行** $\begin{pmatrix} b_{10} & b_{11} \end{pmatrix}$
  $$\begin{pmatrix} a_{01}b_{10} & a_{01}b_{11} \\ a_{11}b_{10} & a_{11}b_{11} \end{pmatrix}$$

**发现了没？**
- 常规行主序内存里，`A` 的第 0 列（`a00`, `a10`）**不连续**（中间隔着 `a01`）！向量指令 `vle8.v` / `vle32.v` 一次只能连续读一行！
- 所以我们要提前把 `A[M, K]` **转置打包**成 `ap[K, M]`（每一行都是同一个 `k` 下所有 `m`），而 `B[K, N]` **本来每一行就是同一个 `k`**，直接按行抄进 `bp[K, N]`！

对应到真实源码 [coral_zvt_host.c](../../examples/ch07/coral_zvt_host.c) 里就是这两行：

```c
for (unsigned k = 0; k < 4; ++k) {
  for (unsigned m = 0; m < 16; ++m)
    ap[k * 16 + m] = a[m * 32 + k0 + k];       // A 按列转置成连续的 K-major 行！
  for (unsigned n = 0; n < 16; ++n)
    bp[k * 16 + n] = b[(k0 + k) * 16 + n];     // B 本身就是连续的 K-major 行！
}
```

这样在汇编里每轮循环只需要最快的单位步长加载：`vle8.v v0, (a0)` 和 `vle8.v v4, (a1)`，接着一条 **`vtmms.tvv mt0, v0, v4`** 就把外积累加进 `mt0`！

---

## 4. 一张图看懂 `tl.dot` 的完整编译路线（双出口）

```mermaid
flowchart TD
  T["Triton Python: tl.dot(a, b)"] --> TT["TTIR: tt.dot"]
  TT --> P1{"当前运行环境是什么？"}
  P1 -->|"默认 coral-rvv-sim (未开 -DZVT_ON)"| RVV["Block2DDotLowering.cpp\nRVV vfmacc.vf 外积累加\n(03-matmul 实测 57,462 cycles)"]
  P1 -->|"Zvt 硬件 / 支持 Zvt 的 RTL"| L["DotToLinalg.cpp\nlinalg.matmul"]
  L --> C["LowerCoralTile.cpp\ncoral.tile_mma"]
  C --> D["func.call @coral_zvt_accumulate_i8"]
  D --> ASM["coral_zvt_host.c + coral_zvt.S\n真实 Zvt 机器码 ELF (10,600 B)"]
```

> **非常重要（核查官方 `coralnpu` 后更新）**：官方 `coralnpu` 仓库**确实内置完整 Zvt 硬件 RTL**（`hdl/verilog/rvv/design/Zvt/*.sv` 13 个模块 + `RvvDecode.scala` + `flags.bzl` 中的 `VME_CORE_MINI_AXI_VOPTS = [..., "-DZVT_ON", "-DZVTBF16FMM_ON"]`），且分支 `feat/ncoral-dma-events-zvt` 自带 `experiments/multicore/device/zvt.c`！但 **`utils/coral_sim/build.py:142` 默认构建的 `coral-rvv-sim` 指向的是 `//tests/verilator_sim:rvv_core_mini_axi_sim`（未开 `--enableVme=True -DZVT_ON`）**，因此：
> - **要在 `coral-rvv-sim` 上真跑出数值**：走 `Block2DDotLowering.cpp` 的 **RVV `vfmacc.vf`** 路径（已跑通官方 `03-matmul` `16×16×16`，`max_err=0.00e+00`）；
> - **要生成并验证真实 Zvt 硬件指令 ELF**：使用本节的 **`LowerCoralTile` + `coral_zvt_host.c` + `coral_zvt.S`** 路径（锁定 `llvm-zvt` 已 100% 验证所有机器码编码）。

---

## 5. DTCM 内存预算手算（装得下吗？）

CoralNPU 单核片上 **DTCM 共 32 KiB**（`0x10000–0x18000`）：

```text
0x10000 ── 0x10100   ABI 参数帧 (256 B)
0x10100 ── 0x12000   .rodata / .data / .bss (静态变量，如 g_a/g_b/g_c)
0x12000 ── 0x17000   动态 I/O 与 Tile 缓冲池 (20 KiB)
0x17000 ── 0x18000   栈区 (4 KiB, sp 初始指向 0x18000)
```

手算一块原子 Tile 占多少字节：
- **INT8 `16×32×16`**：
  - `A[16×32]` = `512 B` + `B[32×16]` = `512 B` + `C[16×16]`（`int32`）= `1,024 B` → **总计 `2,048 B`（2 KiB）**，打包临时条带 `ap/bp` 各仅 `64 B`！
- **FP32 `16×16×16`**：
  - `A[16×16]` = `1,024 B` + `B[16×16]` = `1,024 B` + `C[16×16]` = `1,024 B` → **总计 `3,072 B`（3 KiB）**。

---

## 6. 逐行看懂真实 `coral_zvt.S` 与锁定的机器码

完整源码见 [coral_zvt.S](../../examples/ch07/coral_zvt.S)。下面每一条机器码都来自 **`compiler-1` 锁定 `llvm-zvt` 实际链接生成的 `10,600 B` ELF 反汇编**：

```asm
  /* 1. 打开 Zvt + RVV 状态位 (mstatus |= 0x60000600) */
  lui       t0, 0x60000
  addi      t0, t0, 0x600
  csrs      mstatus, t0

  /* 2. 切到 e32 视图并清零 Tile 累加器 mt0（对标官方 zvt.c，中间勿插 vsetvli！） */
  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtzero    mt0

  /* 3. 切到 e8->e32 扩位模式，流式读 4 个 K-major 条带并累加 */
  li        t0, 16419
  li        t1, 256
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vle8.v    v8, (a0)
  vle8.v    v16, (a1)
  vtmms.tvv mt0, v8, v16      # FP32 版用 vtfmm.tvv mt0, v8, v16

  /* 4. 切回 e32 行视图，把 16 行结果逐行搬出（行步长 = 64 B, LMUL=4） */
  li        t0, 16417
  li        t1, 18
  msetmtype t0, t1
  li        t1, 16
  msettn    zero, t1
  vtmv.v.t  v4, t2
  vse32.v   v4, (t3)          # addi t3, t3, 64

  /* 5. 释放 Tile 状态，安全回到 RVV/标量环境 */
  vtdiscard                   # 机器码: 43c06057
```

---

## 7. 初学者最常踩的 6 个坑（FAQ）

1. **为什么 `clang -march=..._zvt` 报错 `unsupported standard user-level extension 'zvt'`？**
   锁定 `llvm-zvt` 里的真实扩展名**不是** `zvt`，而是细分后的：
   ```text
   -march=rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm
   ```
2. **为什么 `vtzero t0` 和 `vtmms.tvv t0, v0, v4` 编译报错？**
   `t0` 是标量整数寄存器！Tile 累加器的寄存器名是 **`mt0`**（例如 `vtzero mt0`、`vtmms.tvv mt0, v0, v4`）。
3. **为什么 `vtmv.v.t v8, mt0` 也报错？**
   `vtmv.v.t` 的第二个操作数是**行索引 GPR 寄存器**（例如 `t3 = 0..15`），不是 `mt0`！它表示“把当前活跃 Tile 的第 `t3` 行搬进向量寄存器 `v8`”。
4. **为什么 `coral_zvt.S` / `coral_zvt_host.c` 不能写 `kernel_entry()`？**
   因为链接进 `triton-coral` 时，`entry.c.in` 已经导出了 `kernel_entry()`，重复定义会导致 `ld.lld: duplicate symbol`。
5. **为什么 `mstatus` 要同时写 `0x60000000` 和 `0x600`？**
   `0x60000000` 只开了 Zvt；微内核里同时用到了 `vle8.v` / `vse32.v` 等 RVV 指令，不加 `0x600`（VS）会立刻触发非法指令异常。
6. **怎么在本地不装 Zvt 硬件的情况下验证 K-major 打包没写反？**
   直接用主机 `cc -O2 -DCORAL_ZVT_HOST_REF` 编译 [coral_zvt_host.c](../../examples/ch07/coral_zvt_host.c) 运行，它会在 `i8(16×32×16)` 与 `f32(16×16×16)` 两组数据上逐元素校验 **`diff = 0`**！

---

## 8. 一键复现与验收命令

在已部署 `triton-coral` 的环境（如 `compiler-1` `tutorial-verify @ 68e6bb7ba2`）执行：

```bash
export TRITON_DEFAULT_BACKEND=coral
export TRITON_BACKENDS_IN_TREE=1
export CORAL_LLVM_ROOT=/home/compiler-1/work/coral-tutorial-verify/llvm-zvt/install
.venv/bin/python -u -B third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

预期输出（全部实测通过）：

```text
PASS 1/3: Real RV32+Zvt ELF linked cleanly (10600B) with ALL 10 Zvt/RVV opcodes verified!
   insn: 3e8: 8262f057     	msetmtype	t0, t1
   insn: 3f0: 84037057     	msettn	zero, t1
   insn: 3f4: 43e06057     	vtzero	mt0
   insn: 424: f28800f7     	vtmms.tvv	mt0, v8, v16
   insn: 4b0: f2881077     	vtfmm.tvv	mt0, v8, v16
   insn: 45c: 43f3e257     	vtmv.v.t	v4, t2
   insn: 470: 43c06057     	vtdiscard
PASS 2/3: PASS HOST REF: Zvt K-major pack i8(16x32x16) & f32(16x16x16) exact diff=0
PASS 3/3: libtriton.so lowered coral.tile_mma -> call @coral_zvt_accumulate_i8
=== ALL 3/3 REAL ZVT CODEGEN & PACKING TESTS PASSED ===
```

## 9. 进阶：如何在官方 `coralnpu` 里编出带 Zvt 的 Verilator 仿真器

默认 `utils/coral_sim/build.py:142` 编译的 `coral-rvv-sim` 指向 `//tests/verilator_sim:rvv_core_mini_axi_sim`（未启用 `--enableVme=True -DZVT_ON`）。如需在 Verilator RTL 上真正执行 `vtmms.tvv` / `vtfmm.tvv`，在 `coralnpu` 仓使用 `VME_CORE_MINI_AXI_VOPTS`（`-DZVT_ON -DZVTBF16FMM_ON`）：

```bash
# 位于 coralnpu 分支 feat/ncoral-dma-events-zvt
python3 experiments/multicore/tools/die/build_sim.py --vme --jobs 12
# 产物：bazel-bin/experiments/multicore/smoke_die_vme
```

> 关键避坑（对照官方 `experiments/multicore/device/zvt.c`）：
> 1. `msetmtype` 必须切两次模式（`16417, 18` 用于 `vtzero`/`vtmv.v.t`；`16419, 256` 用于 `vtmms.tvv`），**中间严禁插 `vsetvli`**（会重置 `mtype`/`altfmt`）；
> 2. `msettn` 是 `msettn zero, t1`（`t1 = 16`），不是 `msettn t1, zero`；
> 3. `vtmv.v.t v4, t2; vse32.v v4, (t3)` 每行 16×`int32` = **64 B**（`LMUL=4` 占 `v4–v7`），行指针步长为 **`+64`**。

## 导航

- 上一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 下一节：[7.1 节：提供 Coral 真实 dot 形状和类型契约](01-dot-contract.md)
- 返回：[第 7 章目录](README.md) · [全书总目录](../../README.md)
