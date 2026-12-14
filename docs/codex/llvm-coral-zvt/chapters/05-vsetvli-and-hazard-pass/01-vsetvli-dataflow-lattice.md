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

1. **在 `RISCVInsertVSETVLI.cpp` 中**：在 `transferBefore`、`computeVLVTYPEChanges` 和 `emitVSETVLIs` 三处统一纳入 `isZvtMatMul || isZvtMemOp || isZvtMove || isZvtZero`（本教程补丁 `01` 已修复基线补丁漏掉 `isZvtZero` 以及 `computeVLVTYPEChanges` 漏检导致纯 Zvt 函数跳过 VSETVLI 插入的两处真实缺陷！）。
2. **在 `RISCVVSETVLIInfoAnalysis.cpp` 中**：
   - `getDemanded()`：对 `isZvtMatMul || isZvtMemOp || isZvtMove || isZvtZero` 调用 `Res.demandVTYPE(); Res.demandVL();`；
   - `computeInfoForInstr()`：为每类 Zvt Pseudo 合成对应的 `VSETVLIInfo`：

| Zvt Pseudo 类别 | 寄存器类 | SEW | AVL | `TWiden` | 备注 |
| --- | --- | ---: | --- | ---: | --- |
| `PseudoVTMMS_TVV` / `PseudoVTMMU_TVV` | `VR` | 8 | `AVLVLMAX` | **4** | INT8 → INT32（`vtypei=1536`） |
| `PseudoVTFMM_ALT_F8_TVV` | `VR` | 8 | `AVLVLMAX` | **4** | **已修复拆分**：FP8 → FP32（`vtypei=1536`） |
| `PseudoVTFMM_F16_TVV` / `PseudoVTFMM_ALT_F16_TVV` | `VRM2` | 16 | `AVLVLMAX` | **2** | **已修复拆分**：FP16/BF16 → FP32（`vtypei=1032`） |
| `PseudoVTFMM_F32_TVV` | `VRM4` | 32 | `AVLVLMAX` | **1** | FP32 → FP32 |
| `PseudoVTLE*` / `PseudoVTSE*` | — | 8/16/32/64 | **`AVLImm(4)`** | 0 | **⚠️ 见下方审查 #1** |
| `PseudoVTMV_V_T_E*` / `T_V_E*` | `VR` | 8/16/32/64 | `AVLVLMAX` | 0 | 向量 ↔ tile 行搬运（`e*, m1, ta, ma`） |
| `PseudoVTZERO` | `TR` | 32 | `AVLVLMAX` | 1 | **已修复接入**：Tile 清零（`vtypei=528`） |

## 3. 深度代码审查：基线补丁里的三处真实缺陷与修复实录

读源码不能只看“能跑”，必须像上游 Reviewer 一样深挖边界条件：

### 隐患 #1：`vtle*`/`vtse*` 的 `setAVLImm(4)`（待微架构参数化）
- 基线补丁在 `computeInfoForInstr` 中把所有 `vtle`/`vtse` 的 AVL 写死成了立即数 `4`，暗含了 Coral 当前固定 4 行 tile 块的微架构假设。一旦未来换到 `VLEN=256/512` 或可变 `tm/tn` 形状，需改为从 Subtarget/intrinsic 参数推导。

### 缺陷 #2（已修复并验证）：`PseudoVTFMM_ALT_TVV` 混用 `VRM4` 与固定 `SEW=16`
- 基线补丁把 `PseudoVTFMM_ALT_TVV` 焊死为 `VRM4` + `SEW=16, TWiden=2`，导致 **FP8 (`nxv8i8`)** 与 **FP16/BF16 (`nxv8f16`/`nxv8bf16`)** 均配置错误。
- **已落地修复**（见 `01-coral-zvt-backend-enhancements.patch`）：在 `RISCVInstrInfoVPseudos.td` 为 `AffixSubsts` 增补 `["_F8", ""]`，在 `RISCVInstrInfoZvt.td` 拆分为 `PseudoVTFMM_ALT_F8_TVV`（`VR`, `SEW=8`）与 `PseudoVTFMM_ALT_F16_TVV`（`VRM2`, `SEW=16`），在 `RISCVISelDAGToDAG.cpp`、`RISCVVSETVLIInfoAnalysis.cpp`、`RISCVInsertVSETVLI.cpp`、`RISCVSchedCoralZvt.td` 与 `RISCVZvtHazardVerifier.cpp` 同步分派。已通过 `llvm/test/CodeGen/RISCV/zvt-alt-fmm.ll` 与 `examples/vtfmm_alt.ll` 验证 FP8 输出 `vsetvli ..., 1536`、FP16 输出 `vsetvli ..., 1032`。

### 缺陷 #3（已修复并验证）：`isZvtZero` 遗漏与 `computeVLVTYPEChanges` 纯 Zvt 函数短路
- 基线补丁在 `RISCVInsertVSETVLI.cpp` 中漏掉了两处关键判断：`transferBefore`/`emitVSETVLIs` 漏了 `isZvtZero`，且 `computeVLVTYPEChanges` 漏了全部 `isZvt*` 判断，导致**不含普通 RVV 指令的纯 Zvt 函数** `HaveVectorOp == false` 直接提前退出 Pass，一条 `vsetvli` 都不插！
- **已落地修复**：在 `RISCVInsertVSETVLI.cpp` 补齐 `isZvtZero` 与 `computeVLVTYPEChanges` 触发条件后，`llvm/test/CodeGen/RISCV/zvt-vsetvli.mir` 实测为 `PseudoVTZERO`、`PseudoVTLE8`、`PseudoVTMMS_TVV`、`PseudoVTMV_V_T_E8` 精确插入了 `528 /* e32, w1 */`、`4, 192 /* e8, m1 */`、`1536 /* e8, w4 */` 与 `192 /* e8, m1 */`！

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

## 5. 刻意破坏实验（Break-It Lab）：复现纯 Zvt 函数的 `HaveVectorOp` 短路陷阱

若把 `RISCVInsertVSETVLI.cpp` 中 `computeVLVTYPEChanges` 的 `isZvt*` 判断注释掉，重跑 `llc -run-pass=riscv-insert-vsetvli examples/zvt-vsetvli.mir`，会发现所有 `PseudoSF_VSETTNTX0` / `PseudoVSETIVLI` 瞬间消失；恢复后重新精确插入。下一节我们将把 `mixed_vadd_zvt.ll` 放到显微镜下，看混合 `vadd.vv` 与 Zvt 时发生的另一类冲突！

## 6. 进阶思考（Deep Dive）

- 在 `coral_gemm_i8_kloop`（`examples/gemm_zvt.c`）中，循环体内 `vle8.v` 要求 `TWiden=0` 而 `vtmms.tvv` 要求 `TWiden=4`，导致每次迭代都会发射两条 `vsetvli`/`vsetivli`。在硬件允许的情况下，是否可以通过“批量预载入多个向量寄存器再连续执行 `vtmms.tvv`”来摊薄 `vtype` 切换次数？

下一节：直击真实事故现场 `mixed_vadd_zvt.ll` → [L05.2 真实事故现场：`vadd.vv` 混入 Zvt 区间](02-zvt-vsetvli-interleaving-bug.md)。
