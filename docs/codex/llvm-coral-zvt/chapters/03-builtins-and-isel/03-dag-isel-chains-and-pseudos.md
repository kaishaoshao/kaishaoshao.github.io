# L03.3 `Pat` 与手写 `Select` 分工：Chain、FRM、`PseudoToVInst` 与 DAG 追踪

## 1. 现场问题（Symptom）：为什么有的 Zvt 指令一行 `Pat` 搞定，矩阵乘却要写 55 行 C++？

打开补丁，你会发现指令选择被劈成了两半：
- `mset*`、`vtle*`/`vtse*`、`vtmv*`、`vtdiscard` 全都在 `RISCVInstrInfoZvt.td` 里用声明式 `Pat<...>`；
- `vtzero`、`vtmms`/`vtmmu`/`vtfmm`/`vtfmm.alt` 却跑去了 `RISCVISelDAGToDAG.cpp` 手写 `Select()`。

这不是风格不统一，而是 SelectionDAG 机制决定的精准分工。

## 2. 底层原理（Under the Hood）：`Pat` 与手写 `Select` 的四条边界

| 指令 | 实现位置 | 为什么这样选 |
| --- | --- | --- |
| `msettn/m/k`、`msetmtype` | TableGen `Pat` | 纯 GPR 操作数，直接选成真实 MC 指令（无需经过 Pseudo） |
| `vtle8/16/32/64`、`vtse8/16/32/64` | TableGen `Pat` | 两个 `XLenVT GPR` 操作数，一一对应 `PseudoVTLE*`/`PseudoVTSE*` |
| `vtmv.v.t`、`vtmv.t.v` | TableGen `Pat`（`foreach vti`） | 借助 `AllIntegerVectors` 循环自动按 `vti.SEW` 批量生成 `_E8/_E16/_E32/_E64` 规则 |
| `vtzero` | C++ `Select()` | 需把 `ImmArg` 常量 `TileNum` 通过 `getTileReg(TileNum)` 转为物理寄存器 `TR`（`MT0`–`MT15`） |
| `vtmms`/`vtmmu`/`vtfmm`/`vtfmm.alt` | C++ `Select()` | 三重叠加：`ImmArg → TR` 物理寄存器 + 按 `Op1.getValueType()` 选 `F16/F32` Pseudo + 浮点追加动态舍入模式 `RISCVFPRndMode::DYN` |

### 精确拆解 `RISCVISelDAGToDAG.cpp` 中的操作数索引

很多读补丁的人卡在 `getConstantOperandVal(2)`、`getOperand(3)`、`getOperand(4)` 这几个魔法数字上。对一个 `ISD::INTRINSIC_VOID` 节点，LLVM SelectionDAG 的操作数槽位是**完全固定且确定的**：

```text
ISD::INTRINSIC_VOID (llvm.riscv.zvt.vtmms.tvv):
  Operand 0: Chain                          ← 副作用/内存保序链（由 IntrHasSideEffects 引入）
  Operand 1: TargetConstant(IntrinsicID)    ← 枚举值 Intrinsic::riscv_zvt_vtmms_tvv
  Operand 2: TargetConstant(TileNum)        ← 第 1 个 IR 参数（因 ImmArg 变为常量节点）
  Operand 3: Op1 (nxv8i8 / nxv8f16 / nxv8f32) ← 第 2 个 IR 参数（向量 A）
  Operand 4: Op2 (nxv8i8 / nxv8f16 / nxv8f32) ← 第 3 个 IR 参数（向量 B）
```

再对照补丁里的 C++ 代码，每一行就都透明了：

```cpp
uint64_t TileNum = Node->getConstantOperandVal(2);
SDValue Op1 = Node->getOperand(3);
SDValue Op2 = Node->getOperand(4);
SDValue Chain = Node->getOperand(0);
...
SmallVector<SDValue, 8> Operands(
    {CurDAG->getRegister(getTileReg(TileNum), XLenVT), Op1, Op2});
if (HasFRM)
  Operands.push_back(
      CurDAG->getTargetConstant(RISCVFPRndMode::DYN, DL, XLenVT));
Operands.push_back(Chain);

auto *NewNode =
    CurDAG->getMachineNode(PseudoInst, DL, Node->getVTList(), Operands);
ReplaceNode(Node, NewNode);
```

### 为什么必须把 `Chain` 接回 `Operands` 末尾？
`Node->getVTList()` 的返回值列表包含 `{MVT::Other}`（即输出 Chain）。在 `CurDAG->getMachineNode` 构造机器节点时，**所有输入 Chain 必须放在 `Operands` 的最后一位**。只要 Chain 不断，SelectionDAG 调度器就能保证：
`msetmtype` → `vtzero mt0` → `vtle8` → `vtmms.tvv mt0` → `vtse8` 绝不会在 DAG 阶段被颠倒顺序——即使 `vtmms.tvv` 写的是物理 `$t0` 而 `vtse8` 读的是 GPR `a0`！

### Pseudo 为什么存在？又在什么时候消失？

你可能会问：既然 `msetmtype` 直接选成了 MC 指令 `MSETMTYPE`，为什么 `vtmms.tvv`、`vtle8`、`vtmv.v.t` 非要多绕一层 `PseudoVTMMS_TVV`、`PseudoVTLE8`、`PseudoVTMV_V_T_E8`？

原因有两个：
1. **给 `RISCVInsertVSETVLI` 携带元信息**：MC 指令 `VTMV_V_T` 本身不知道当前的 SEW 是 8 还是 32，而 `PseudoVTMV_V_T_E8` / `PseudoVTMV_V_T_E32` 把 SEW 编码在了 opcode 和 `TSFlags` 里；同理 `PseudoVTFMM_F16_TVV`（`VRM2`）与 `PseudoVTFMM_F32_TVV`（`VRM4`）在 RA 阶段需要不同宽度的寄存器类，但在 MC 汇编阶段共享同一条指令 `VTFMM_TVV`；
2. **最终自动降级（Zero-Cost Lowering）**：借助 `RISCVInstrInfoVPseudos.td` 里的 `PseudoToVInst` 表（以及补丁加上的 `["_F32", ""]` / `["_F16", ""]` 两行），`llvm-tblgen -gen-pseudo-lowering` 会自动生成 `RISCVGenMCPseudoLowering.inc`。到了 `AsmPrinter` 发射阶段，所有 `PseudoVT*` 在零运行时开销下直接降级为对应的 MC 指令。

## 4. 可观测验证（Observe）：用 `-debug-only=isel` 追踪真实选择日志

对贯穿微核 `examples/gemm_int8_16x16.ll` 跑 ISel 调试日志：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -debug-only=isel \
  -filetype=asm examples/gemm_int8_16x16.ll -o /dev/null 2>&1 \
  | grep -E "Selecting:|Created:|PseudoVT|MSET" | head -n 35
```

你会清晰看到：
- `int_riscv_zvt_msettm`、`int_riscv_zvt_vtle8` 走 TableGen MatcherTable 自动匹配成 `MSETTM`、`PseudoVTLE8`；
- `int_riscv_zvt_vtzero`、`int_riscv_zvt_vtmms_tvv` 直接命中 C++ `Select()`，构造出带 `$t0`/`$t1` 物理寄存器与输出 Chain 的 `PseudoVTZERO`/`PseudoVTMMS_TVV`。

## 5. 刻意破坏实验（Break-It Lab）：验证浮点 `FRM` 隐式依赖

查看 `llvm/test/CodeGen/RISCV/zvt-cpu.ll` 中的 `@test_fp32_matmul`：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -mattr=+zvtf32f32mm \
  -stop-after=finalize-isel -o - llvm/test/CodeGen/RISCV/zvt-cpu.ll \
  | grep -A 8 "name:            test_fp32_matmul"
```

注意观察 `PseudoVTFMM_F32_TVV` 的操作数里多了一个常量 `7`（即 `RISCVFPRndMode::DYN = 0b111`）以及 `implicit $frm`。如果 `HasFRM` 漏设为 `true`，`CurDAG->getMachineNode` 构造出的操作数个数就会比 `VPseudoZvt_MatMul_FRM` 声明的少 1 个，`-verify-machineinstrs` 会立刻报 `Too few operands`！

## 6. 进阶思考（Deep Dive）

- 如果将来需要给 `vtmms.tvv` 支持 **GlobalISel**（RISC-V 在 LLVM 24 中正在推进的下一代指令选择器），当前写在 `RISCVISelDAGToDAG.cpp` 里的 55 行 C++ 选择逻辑还能复用吗？需要在 `GISel/RISCVInstructionSelector.cpp` 中如何对应实现？

第 3 章完成了前端到 SelectionDAG 的穿透。下一章进入 MIR 深水区：**Tile 寄存器表示、`MachineVerifier` 与可分配 Tile 寄存器架构设计** → [第 4 章 Tile 寄存器与寄存器分配](../04-tile-registers-and-ra/README.md)。
