# 0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础

> **适用章节**：第 6 章（RVV 归约与扫描）、第 7 章（Zvt 矩阵扩展）与第 8 章（单核数值与官方工作负载）。

从第 6 章开始，教程不再只用标量 RV32I，而是逐步启用 **RVV 1.0 向量扩展**、**Coral Zvt 矩阵扩展** 以及完整的 **FP32/FP16 数值语义**。

## 1. RVV 1.0 向量长度无关（VLA）编程模型

与固定位宽的 SIMD（如 SSE 128-bit / AVX2 256-bit）不同，RISC-V Vector 1.0 是**向量长度无关（Vector-Length Agnostic, VLA）**的——同一份 ELF 二进制可以不重新编译就运行在 `VLEN=128` 和 `VLEN=256` 的硬件或 QEMU 上（第 6.3 节正是这样验收的）。

必须分清五个量：

| 符号 | 含义 | 决定方式 |
| --- | --- | --- |
| `BLOCK` | Triton 源码中的逻辑块元素数（如 `64`） | `tl.constexpr` 编译期确定 |
| `VLEN` | 硬件单条向量寄存器宽度（单位 bit，如 `128` 或 `256`） | 目标硬件配置 |
| `SEW` / `LMUL` | 单个元素位宽（如 `e32`=32 bit）与寄存器分组倍数（如 `m1`） | 指令编码 / `vsetvli` 配置 |
| `VLMAX` | 当前配置下一次最多可处理的元素数：`LMUL × VLEN / SEW` | 例如 `VLEN=128, e32, m1` 时 `VLMAX=4` |
| `vl` | 本轮实际处理的元素数，由 `vsetvli vl, avl, e32, m1` 返回 `min(avl, VLMAX)` | 运行时循环动态更新 |

### 经典 RVV 1.0 VLA 分段循环（Strip-Mining）长什么样？

下面这段 10 行 RV32V 汇编是第 6 章所有向量内核的基本骨架——同一份机器码在 `VLEN=128`（每轮 4 个 `i32`）和 `VLEN=256`（每轮 8 个 `i32`）上自动以最大硬件宽度全速跑完，尾块零越界：

```asm
# void vadd_i32(const int32_t *a0, const int32_t *a1, int32_t *a2, size_t a3 /* n */)
vadd_loop:
  beqz   a3, vadd_done
  vsetvli t0, a3, e32, m1, ta, ma   # 请求 a3 个 32-bit 元素，实际本轮处理数返回到 t0 (vl)
  vle32.v v1, (a0)                  # 只从 a0 读 t0 个 i32（尾块天然不越界）
  vle32.v v2, (a1)                  # 只从 a1 读 t0 个 i32
  vadd.vv v3, v1, v2                # 逐 lane 整数加法
  vse32.v v3, (a2)                  # 只向 a2 写 t0 个 i32
  sub    a3, a3, t0                 # 剩余元素数 -= vl
  slli   t1, t0, 2                  # 字节步进 = vl * sizeof(int32_t)
  add    a0, a0, t1
  add    a1, a1, t1
  add    a2, a2, t1
  j      vadd_loop
vadd_done:
  ret
```

- **`ta` / `ma`（Tail/Mask Agnostic）vs `tu` / `mu`（Undisturbed）**：`ta/ma` 表示超出 `vl` 或被掩码屏蔽的 lane 允许硬件覆盖为全 1（更利于乱序重命名）；当 Triton `tl.load(..., mask=m, other=val)` 需要**明确保留 `other`** 时，必须先用 `vmv.v.x` 将目标寄存器填为 `other`，再使用 **`mu`（mask-undisturbed）** 策略执行带掩码的 `vle32.v v1, (a0), v0.t`！

### 连续前缀 vs 带空洞的 Mask

- **连续有效前缀**（如 `offsets < N` 的尾块）：直接把剩余合法元素数 `n` 作为 AVL 传给 `vsetvli`，硬件自动只访问 `0..vl-1` 个元素，天然不越界。
- **非连续带空洞的 Mask**（如只选偶数 lane）：仅靠 `vl` 无法表达空洞，必须同时保留逐 lane 掩码寄存器 `v0`（在 MLIR/LLVM 侧对应 `vector.maskedload/store` → `llvm.intr.masked.*` 或带动态长度的 `llvm.vp.*`），并在 load 的 inactive lane 保留 `other`（passthrough）。

### 第 6 章用到的两个经典 RVV 算子套路

1. **跨分段归约（`vredsum.vs` / `vredmax.vs`）**：每轮把上一轮累计结果 `acc` 通过 `vmv.s.x` 塞入 `seed` 寄存器的 lane 0，执行向量归约后再用 `vmv.x.s` 取出新的 lane 0。
2. **跨分段前缀扫描（`vslideup` + `vslidedown`）**：段内用倍增步长 `shift = 1, 2, 4, ... < vl` 做 Hillis-Steele 向上滑移相加（目标操作数初始化为 `0`，低位保持 `0`）；再整段加上上一段末值 `carry`，最后用 `vslidedown(..., vl - 1)` 取出本段最后一个有效 lane 作为下一段 `carry`。

## 2. Coral Zvt 矩阵扩展与状态切换约束

Coral NPU 在 RVV 之外通过自定义扩展 **Zvt** 提供矩阵乘加速（`llc`/`llvm-objdump` 的 `-mattr=+m,+zve32x,+zvl128b,+zvtbase,+zvt8e,+zvti8i32mm`；clang 用 `-march` 或 `-Xclang -target-feature`，不要直接传 `-mattr`）：

- **逻辑 Tile vs 硬件微内核子块**：
  - 第 7 章的 Triton 前端契约 `min_dot_size` 约定 INT8 逻辑 tile 下界为 **`16×16×32`**（累加器为 INT32）。
  - 现有硬件 Zvt 叶微内核每次执行 **`16×16×4`**，输入 `A`/`B` 需要按 **K-major**（4 行 × 16 字节）在局部缓冲打包并对超出 `M/N/K` 的尾块补零，外层沿 `K` 步进累加，写回 `C` 时严格只写 `[0, valid_m) × [0, valid_n)`，保护 padding。
- **Zvt `16×16×4` K-major 微内核执行时序**（第 7.3 节核心指令链）：

```text
1. 宿主/软件打包：将 A[16×4] 与 B[4×16] 按 K-major 连续排入局部 DTCM 缓冲（越界行/列补 0）
2. msetmtype     ：锁存矩阵累加器 tile 形状与元素类型（INT8 × INT8 -> INT32）
3. vtmms.tvv     ：沿 K 维以步长 4 连续做 INT8→INT32 矩阵乘累加（活跃区内严禁插入 vsetvli！）
4. vtmv.v.t      ：把 16×16 累加器逐行搬回向量寄存器，并按 [0, valid_m) × [0, valid_n) 裁剪写回 C
```

- **关键指令**：
  - `msetmtype`：配置矩阵 tile 类型与形状状态；
  - `vtmms.tvv`：执行有符号 INT8→INT32 矩阵乘累加；
  - `vtmv.v.t`：从矩阵累加器取出行向量写回。
- **最关键的硬件避坑点（第 7.2 / 7.3 / 7.4 节）**：
  - 在 `msetmtype` 到最后一次矩阵结果取出的**Zvt 活跃区段内，不能插入会重置向量/矩阵配置的 `vsetvli`**，因此设备微内核将配置、加载、累加和取行封装在同一段汇编块内。
  - 当同一会话中交替运行 RVV 算子与 Zvt 矩阵（`reduce_sum → matmul_i8 → reduce_sum`）时，必须验证切换后的向量和矩阵配置都能正确重新建立（`S8.state-reload`）。

## 3. 单核数值语义与官方工作负载要点（第 8 章）

| 主题 | 必须掌握的语义细节 |
| --- | --- |
| **整数溢出回绕** | Triton/Coral 的 `i32` 加法按 32 位补码模运算（`2147483647 + 1 == -2147483648`，位模式 `0x80000000`）。`CoralOptions.sanitize_overflow = False`，且 `arith.addi` 不能带 `nsw`/`nuw` 标志。 |
| **IEEE-754 FP32 特殊位模式** | 严格浮点下必须保留 `+0.0` / `-0.0`、次正规数（subnormal）、`±Inf` 和 NaN 类别（允许 NaN payload 变化）。测试适配器用 `encoding=ieee_bits` 按原始 32-bit 整数搬运和回读，避免 Python 浮点隐式转换。 |
| **binary16 (FP16) 转 FP32** | FP16 符号 1 bit、指数 5 bit（偏置 15）、尾数 10 bit。规格数转 FP32 时指数加 `112`（`127 - 15`）、尾数左移 13 bit；次正规数（`exp == 0, mant != 0`）需先左移规格化再拼指数。 |
| **Softmax / LayerNorm** | Softmax 必须先减行最大值使输入 `x <= 0` 再计算多项式 `exp` 防上溢；LayerNorm 在裸机 RV32F 下用 `fsqrt.s` 计算 `1 / sqrt(var + eps)`，且注意反向锁式 kernel 有 9 个指针（超出 ABI v3 的 8 指针上限，需要拆分或扩展 ABI）。 |
| **Philox-4×32-10 RNG** | Triton `tl.rand` 使用 10 轮 Philox 4×32 生成伪随机 `uint32`，每轮需要 32×32→64 位乘法的高 32 位（对应 RV32M `mulhu` 指令），再用折叠映射转换为 `[0, 1)` 均匀浮点。 |
| **精确别名 vs 部分重叠** | `X` 与 `Out` 指向完全相同的基址且逐元素一一对应时（`x == out`），按 lane 交错或先整块读再写均合法；若缓冲区间**部分错位重叠**，逐 lane 边读边写会破坏后续 lane 要读的旧值，必须拒绝或先完整缓存输入。 |

延伸阅读：[LLVM RISC-V Vector 扩展文档](https://llvm.org/docs/RISCV/RISCVVectorExtension.html) · [MLIR Vector 方言](https://mlir.llvm.org/docs/Dialects/Vector/)。

下一步学习 [0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](06-coral-memory-dma-multicore.md)。

---

## 导航

- 上一节：[0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](04-riscv-rv32-abi-elf.md)
- 下一节：[0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](06-coral-memory-dma-multicore.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
