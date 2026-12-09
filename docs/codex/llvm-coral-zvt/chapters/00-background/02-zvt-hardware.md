# L00.2 Zvt 硬件状态机：`mt0-mt15`、`mtype`/`vtype`/`vl` 与指令族

## 1. 现场问题（Symptom）：为什么不能把矩阵指令当成“大号 `add`”？

刚接触 AI 加速器后端的工程师，常把矩阵乘指令 `vtmms.tvv` 想象成一条普通三操作数指令 `rd = op(rs1, rs2)`。一旦带着这种直觉去改 LLVM，立刻会在三个地方撞墙：

1. **Tile 寄存器不是普通虚拟寄存器**：`mt0`–`mt15` 占指令位 `[11:8]`，不能由寄存器分配器随意分配或自由拷贝；
2. **隐式状态耦合极其强烈**：一条 `vtmms.tvv` 的实际计算维度与数据类型根本不在操作数里，而是隐藏在 CSR/配置寄存器 `mtype`、`vtype`、`vl`、`tn`/`tm`/`tk` 中；
3. **跨指令破坏（State Clobber）**：一条普通的 RVV `vsetvli` 会改写 `vtype` 与 `vl`，从而改变甚至重置 Zvt 矩阵执行上下文。

理解编译器约束前，必须先用“编译器视角”给硬件建一张精确的读写状态机。

## 2. 底层原理（Under the Hood）：CoralNPU 与 Zvt 四大架构状态

CoralNPU 的目标 ISA 基线是 **RV32IMF + `Zve32x`（嵌入式 32-bit 向量扩展）+ Zvt（Vector Matrix Extension, draft v0.3 `zvt-20260427`）**，提供 16×16 级别的片上 tile 矩阵乘累加，配合片内 ITCM/DTCM 与显式 DMA 运行。

站在 LLVM 后端的视角，Zvt 引入或强依赖的状态可以归结为四个核心寄存器组：

| 状态 | 硬件位宽/数量 | 谁会**写**它（`Defs`） | 谁会**读**它（`Uses`） | 编译器建模方式 |
| --- | --- | --- | --- | --- |
| **`mt0`–`mt15`** | 16 个二维 Tile 累加器 | `vtzero`、`vtle*`、`vtmms`、`vtmmu`、`vtfmm*`、`vtmv.t.v`、`vtdiscard` | `vtse*`、`vtmv.v.t`、累加型 `vtmms`/`vtfmm*` | 复用 `XSfmmbase` 的 `TR` 物理寄存器类（或经由 GPR 间接索引） |
| **`mtype` / `tn,tm,tk`** | 矩阵元素类型与 M/N/K 维度 | `msetmtype`、`msettn`、`msettm`、`msettk` | 所有 `vtle*`/`vtse*`/`vtmv*`/`vtmms*`/`vtfmm*` | 隐式副作用（`hasSideEffects = 1` + DAG Chain 保序） |
| **`vtype`** | SEW / LMUL / TA / MA + Zvt `TWiden` 高位 | `msetmtype`、`msettn/m/k`、RVV `vsetvli`/`vsetvl` | 所有 Zvt 搬运/移动/清零/矩阵乘 + 所有 RVV 指令 | 显式声明 `Defs = [VTYPE, VL]` / `Uses = [VTYPE, VL]` |
| **`vl`** | 当前有效向量长度 | `msetmtype`（清零）、`msettn/m/k`、`vsetvli` | 所有 Zvt 搬运/移动/清零/矩阵乘 + 所有 RVV 指令 | 同上，纳入 `RISCVInsertVSETVLI` 数据流跟踪 |
| **`FRM`** | 浮点舍入模式（仅 FP 矩阵乘） | `fsrm` / `csrw frm` | `vtfmm.tvv`、`vtfmm.alt.tvv` | `Uses = [VTYPE, VL, FRM]` + `mayRaiseFPException = true` |

> **关键硬件语义**：`msetmtype rs1, rs2` 一条指令会**同时写入 `mtype = rs1` 和 `vtype = rs2` 并清零 `vl`**；随后 `msettm`/`msettn`/`msettk` 配置 tile 的 M/N/K 维并返回硬件实际支持的维度值。这意味着 `msetmtype` 是一道**向量/矩阵状态的全局分水岭**。

## 3. Zvt 四大指令族与副作用契约

把 `RISCVInstrInfoZvt.td` 中的全部 20 条真实指令按数据通路分组，每组的编译器约束完全不同：

| 指令族 | 具体指令 | 寻址方式 | 关键编译器约束 |
| --- | --- | --- | --- |
| **1. 配置族** | `msetmtype`、`msettn`、`msettm`、`msettk` | GPR 输入/输出 | `hasSideEffects = 1`、`Defs = [VTYPE, VL]`，不可被 DCE 删除，也不可跨越其他 Zvt/RVV 重排 |
| **2. Tile 访存族** | `vtle8/16/32/64`、`vtse8/16/32/64` | `rs2`(tile 索引 GPR) + `(rs1)`(内存基址) | `mayLoad`/`mayStore`、`Uses = [VTYPE, VL]`；指令位 `nf[31:29]` 被复用为 EEW 选择而非向量分段数 |
| **3. Tile 移动/生命周期族** | `vtmv.v.t`、`vtmv.t.v`、`vtzero`、`vtdiscard` | `vtmv` 用 GPR 索引 tile；`vtzero` 用静态 `TR` | `Uses = [VTYPE, VL]`；**注意 `vtmv.v.t` 读隐式 tile 状态，若标为纯 `IntrNoMem` 会被 GVN 误消除（Ch01.4 详析）** |
| **4. 矩阵乘累加族** | `vtmms.tvv`、`vtmmu.tvv`、`vtfmm.tvv`、`vtfmm.alt.tvv` | 静态 `TR:$rd` + 两个向量源 `vs2`, `vs1` | 外积累加 `mt[rd] += vs2 ⊗ vs1`；长延迟、多周期占用 MMA 单元；浮点版额外读 `FRM` |

### 一次典型矩阵计算的硬件生命周期

```text
  [1. 进入 Zvt 区段]
     msetmtype  a0, a1          # 写 mtype + vtype，清 vl
     msettm/n/k zero, ...       # 设定 M=16, N=16, K=4
     vtzero     mt0             # 清零累加器 tile 0
           │
           ▼
  [2. K 维主循环（活跃 Zvt 区段 —— 严禁被无关 vsetvli 打断！）]
     vtle8      a0, (a7)        # 内存 -> tile（或 vle8.v 进向量寄存器）
     vtmms.tvv  mt0, v8, v9     # INT8 外积累加至 mt0（16拍长延迟）
           │
           ▼
  [3. 结果写回与退出区段]
     vtmv.v.t   v8, a2          # tile -> 向量寄存器（或 vtse8 直接写内存）
     vtdiscard                  # 释放 tile 状态，安全切回普通 RVV/标量
```

## 4. 可观测验证（Observe）：用 `llvm-mc` 验证四组指令的合法性

使用我们提供的最小样例 `examples/zvt.s`（涵盖配置、清零、载入、矩阵乘、取回五类操作）：

```asm
msetmtype a0, a1
vtzero mt0
vtle8 a0, 0(a1)
vtmms.tvv mt0, v8, v10
vtmv.v.t v8, a0
```

在 `coral-rv32` 完成后，单条命令即可看到完整的机器码编码：

```bash
llvm-mc -triple=riscv32 -mcpu=coral-rv32 -show-encoding examples/zvt.s
```

实测输出：

```text
	msetmtype	a0, a1                  # encoding: [0x57,0x70,0xb5,0x82]
	vtzero	mt0                             # encoding: [0x57,0x60,0xe0,0x43]
	vtle8	a0, (a1)                        # encoding: [0x07,0xf0,0xa5,0x12]
	vtmms.tvv	mt0, v8, v10            # encoding: [0xf7,0x00,0x85,0xf2]
	vtmv.v.t	v8, a0                          # encoding: [0x57,0x64,0xf5,0x43]
```

## 5. 刻意破坏实验（Break-It Lab）：越界 Tile 寄存器与非法组合

在 `llvm-mc` 里故意把 `vtzero mt0` 改成 `vtzero mt16`：

```bash
echo 'vtzero mt16' | llvm-mc -triple=riscv32 -mattr=+zvtbase
```

汇编器会直接报错拒绝——因为 `TR` 寄存器类只定义了 `mt0`–`mt15`，且指令编码中 `rd` 位域 `[11:8]` 只有 **4 bit**，硬件上根本无法编码第 17 个 tile。这直接解释了为什么后续在 SelectionDAG 层 `TileNum` 必须是编译期常量（`ImmArg`）并受限于 `[0, 15]`。

## 6. 进阶思考（Deep Dive）

1. **静态寻址 vs 动态寻址的权衡**：为什么 `vtzero`/`vtmms.tvv` 把 tile 号硬编码在 4-bit 立即数里（`TR`），而 `vtle8`/`vtmv.v.t` 却通过 GPR `rs2`/`rs1` 传递 tile 索引？这对循环展开（Loop Unrolling）和寄存器分配分别有什么利弊？
2. **无显式 `mt` 依赖边的隐患**：在 `vtmms.tvv mt0, v8, v9` 之后紧跟 `vtse8 a0, (a5)`（其中 `a0 == 0` 指向 `mt0`），从指令的操作数表看，`vtmms` 写的是物理寄存器 `$t0`（`MT0`），而 `vtse8` 读的是通用寄存器 `a0`——**二者在寄存器层面没有直接数据依赖！** 思考：当前后端靠什么阻止调度器把 `vtse8` 提到 `vtmms` 前面？（答案在 Ch03.3 的 Chain 与 `hasSideEffects` 机制里。）

下一步：拿到贯穿全书的 GEMM 微核，俯瞰 LLVM 后端的 10 个 IR 形态 → [L00.3 贯穿全书的 GEMM 微核与后端流水线](03-running-kernel-and-pipeline.md)。
