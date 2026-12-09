# L05.1 `RISCVInsertVSETVLI` 三阶段数据流格、`TWiden` 与两处硬编码审查

## 1. 现场问题（Symptom）：为什么补丁里整整 214 行（占补丁 1/4！）都花在了 VSETVLI 上？

在普通标量后端里，指令选完就能直接分配寄存器和发射。但 RISC-V Vector（以及建立在 RVV 状态机之上的 Zvt）拥有隐式全局配置寄存器 `vtype` 与 `vl`。在 MIR 刚从 SelectionDAG 出来时，**代码里一条 `vsetvli` 都没有**——全靠 `RISCVInsertVSETVLI` 这个后端 Pass 在寄存器分配后自动推导出每个位置需要的 `(AVL, SEW, VLMUL, TA, MA, TWiden)`，并在状态不兼容的边界插入最少数量的 `vsetvli`。

如果不修改这个 Pass，它会认为 Zvt Pseudo 不是向量指令（因为 `RISCVII::hasSEWOp(TSFlags)` 为假），导致该设 `vtype` 的地方没设、或者把 Zvt 的状态算错。

## 2. 底层原理（Under the Hood）：`RISCVInsertVSETVLI` 的三阶段数据流算法

`RISCVInsertVSETVLI.cpp` 与 `RISCVVSETVLIInfoAnalysis.cpp` 共同构成了一个经典的编译器数据流分析框架：

```text
  Phase 1（前向局部 + 全局数据流）
     ├─ 对每条指令调用 computeInfoForInstr(MI) 得到它的目标状态 CurInfo
     ├─ 沿 CFG 前向传播 VSETVLIInfo（在基本块交汇处做 intersect 格合并）
     └─ 得到每个基本块入口的 BlockInfo[MBB].PredState
           │
           ▼
  Phase 2（后向需求传播 & 冗余消除）
     ├─ 调用 getDemanded(MI) 判断指令究竟依赖哪些字段（VL / SEW / VLMUL / Policy / TWiden）
     └─ 利用后向活跃需求把局部可兼容的状态合并，尽量把 vsetvli 推迟或合并成更少条数
           │
           ▼
  Phase 3（发射阶段：emitVSETVLIs）
     ├─ 逐条指令比较 PrevInfo.isCompatible(Demanded, CurInfo)
     ├─ 若不兼容：在 MI 之前插入 PseudoVSETVLI / PseudoVSETIVLI
     └─ 更新 PrevInfo = transferAfter(PrevInfo, MI)
```

### `VSETVLIInfo` 的状态格（Lattice）

每个程序点的抽象状态 `VSETVLIInfo` 取值于四个格状态：
1. **`Uninitialized`**（⊤ 顶元素：尚未访问）；
2. **`Valid`**（已知精确的 `AVL` + `SEW` + `VLMUL` + `TailAgnostic` + `MaskAgnostic` + **`TWiden`**）；
3. **`UnknownSEWLMULRatio`**（只知道 `SEW/LMUL` 比值不变，但具体值未知）；
4. **`Unknown`**（⊥ 底元素：例如 `msetmtype`、函数调用或不可追踪的内联汇编破坏了 `vtype`/`vl`）。

### 补丁对 Zvt 的精确接入点

1. **在 `RISCVInsertVSETVLI.cpp` 中**：在 `transferBefore`（第 364 行）和 `emitVSETVLIs`（第 607 行），把 `isZvtMatMul || isZvtMemOp || isZvtMove` 加入原本仅检查 `RISCVII::hasSEWOp(TSFlags)` 的条件分支中。
2. **在 `RISCVVSETVLIInfoAnalysis.cpp` 中**：
   - `getDemanded()`：对 `isZvtMatMul || isZvtMemOp || isZvtMove || isZvtZero` 调用 `Res.demandVTYPE(); Res.demandVL();`；
   - `computeInfoForInstr()`：为每类 Zvt Pseudo 合成对应的 `VSETVLIInfo`：

| Zvt Pseudo 类别 | SEW | VLMUL | AVL | `TWiden` | 备注 |
| --- | ---: | --- | --- | ---: | --- |
| `PseudoVTMMS_TVV` / `PseudoVTMMU_TVV` | 8 | 从 TSFlags 取 | `AVLVLMAX` | **4** | INT8 → INT32（4 倍拓宽） |
| `PseudoVTFMM_F16_TVV` | 16 | 从 TSFlags 取 | `AVLVLMAX` | **2** | FP16 → FP32（2 倍拓宽） |
| `PseudoVTFMM_F32_TVV` | 32 | 从 TSFlags 取 | `AVLVLMAX` | **1** | FP32 → FP32（1 倍） |
| `PseudoVTFMM_ALT_TVV` | **16** | 从 TSFlags 取 | `AVLVLMAX` | **2** | **⚠️ 见下方审查 #2** |
| `PseudoVTLE*` / `PseudoVTSE*` | 8/16/32/64 | `LMUL_1` | **`AVLImm(4)`** | 0 | **⚠️ 见下方审查 #1** |
| `PseudoVTMV_V_T_E*` / `T_V_E*` | 8/16/32/64 | `LMUL_1` | `AVLVLMAX` | 0 | 向量 ↔ tile 行搬运 |
| `PseudoVTZERO` | 32 | 从 TSFlags 取 | `AVLVLMAX` | 1 | Tile 清零 |

## 3. 深度代码审查：补丁里潜伏的两处硬编码隐患

读源码不能只看“能跑”，必须像上游 Reviewer 一样盯住硬编码常量：

### 隐患 #1：`vtle*`/`vtse*` 的 `setAVLImm(4)`
- 补丁在 `computeInfoForInstr` 中把所有 `vtle`/`vtse` 的 AVL 写死成了立即数 `4`。
- **问题**：为什么是 4？它暗含了一个特定硬件微架构假设（例如某组固定 tile 行块宽度为 4）。一旦换到 `VLEN=256`、`VLEN=512` 或不同 `tm/tn` 形状时，`AVL=4` 可能会导致 tile 载入截断或多余发射 `vsetivli zero, 4, ...`！
- **上游化建议**：应从 `mtype`/Subtarget 参数推导，或将 `vtle`/`vtse` 的 `AVL` 显式编码为 intrinsic 参数而非隐藏魔法数。

### 隐患 #2：`PseudoVTFMM_ALT_TVV` 固定 `SEW=16, TWiden=2`
- 回顾 Ch01.2：`HasZvtAltFMM` 允许 **`Zvtf8f32mm`（FP8→FP32）** 或 **`Zvtf16f32mm`（BF16/alt FP16→FP32）** 触发 `vtfmm.alt.tvv`。
- 当用于 **FP8→FP32** 时，输入元素宽度应为 `SEW=8, TWiden=4`！把 `PseudoVTFMM_ALT_TVV` 焊死成 `SEW=16, TWiden=2`，会导致 FP8 矩阵乘生成错误的 `vtype` 配置。
- **修复思路**：像 `PseudoVTFMM_F16_TVV` / `PseudoVTFMM_F32_TVV` 一样，将 `PseudoVTFMM_ALT_TVV` 拆分为 `PseudoVTFMM_ALT_F8_TVV`（`SEW=8, TWiden=4`）和 `PseudoVTFMM_ALT_F16_TVV`（`SEW=16, TWiden=2`），在 `RISCVISelDAGToDAG.cpp` 按向量元素类型分派！

## 4. 可观测验证（Observe）：用 `-debug-only=riscv-vsetvli` 观察分析器内部决策

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -run-pass=riscv-insert-vsetvli \
  -debug-only=riscv-vsetvli examples/zvt-vsetvli.mir -o /dev/null 2>&1
```

在调试日志中能直接看到补丁打印的追踪信息：
```text
ZVT: computeInfoForInstr (MemOp) for ..., SEW=8
ZVT: computeInfoForInstr for ..., SEW=8
```

## 5. 刻意破坏实验（Break-It Lab）：为什么 `zvt-vsetvli.mir` 中没有插入 `vsetvli`，而 `mixed_vadd_zvt.ll` 却插了？

对比运行 `examples/demo.ll`（纯 Zvt）与 `examples/mixed_vadd_zvt.ll`（混合普通 `vadd.vv` + Zvt）的 `-debug-only=riscv-vsetvli` 输出。下一节我们将把 `mixed_vadd_zvt.ll` 放到显微镜下，亲眼见证一个极其隐蔽的编译器交互事故！

## 6. 进阶思考（Deep Dive）

- `RISCVInsertVSETVLI.cpp` 中 `isZvtZero` 并没有加到 `transferBefore` 和 `emitVSETVLIs` 的 `if` 条件里（只加在了 `InfoAnalysis` 的 `getDemanded` 里）。这是有意设计还是遗漏？如果一个函数开头只有 `vtzero mt0` 而没有 `msetmtype`，`vtzero` 之前会插入 `vsetvli` 吗？

下一节：直击真实事故现场 `mixed_vadd_zvt.ll` → [L05.2 真实事故现场：`vadd.vv` 混入 Zvt 区间](02-zvt-vsetvli-interleaving-bug.md)。
