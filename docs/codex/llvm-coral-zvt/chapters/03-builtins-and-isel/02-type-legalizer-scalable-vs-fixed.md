# L03.2 SelectionDAG 类型合法化：为什么 `<8 x i8>` 崩溃而 `<vscale x 8 x i8>` 通过

## 1. 现场问题（Symptom）：最容易写错的测试 IR，直接让 `llc` 致命崩溃

很多工程师第一次给 Zvt 写最小 LLVM IR 测试时，会凭直觉写出定长向量 `<8 x i8>`：

```llvm
declare void @llvm.riscv.zvt.vtmms.tvv(i32 immarg, <8 x i8>, <8 x i8>)

define void @demo(<8 x i8> %a, <8 x i8> %b) {
  call void @llvm.riscv.zvt.vtmms.tvv(i32 0, <8 x i8> %a, <8 x i8> %b)
  ret void
}
```

放到 Coral LLVM 24 的 `llc` 上实测，**瞬间崩溃**：

```text
SplitVectorOperand Op #3: t71: ch = llvm.riscv.zvt.vtmms.tvv t69, TargetConstant:i32<13073>, TargetConstant:i32<0>, t55, t64

LLVM ERROR: Do not know how to split this operator's operand!
```

为什么 `llc` 说它“不知道怎么拆分操作数 #3”？弄懂这一个报错，你就真正理解了 **LLVM SelectionDAG TypeLegalizer 与 RVV 可伸缩向量模型**。

## 2. 底层原理（Under the Hood）：RVV 的寄存器合法类型表

在 `RISCVISelLowering.cpp` 中，当目标只启用 `Zve32x`（默认最小向量长度 `zvl32b`，即 `VLEN >= 32`）且**未指定定长 `vscale_range` 最小固定宽度**时：

1. **哪些向量类型是“天生合法（Legal）”的？**
   - 是 **RVV 可伸缩向量（Scalable Vector, `MVT::nxv*`）**！例如：
     - `MVT::nxv4i8`、`MVT::nxv8i8`（映射到 `VR` / LMUL 寄存器组）
     - `MVT::nxv8f16`（在 `Zve32f` + `Zvfh` 下映射到 `VRM2`）
     - `MVT::nxv8f32`（在 `Zve32f` 下映射到 `VRM4`）
   - 翻看 `RISCVISelDAGToDAG.cpp` 中 Zvt 补丁的源码，作者也直接按 `MVT::nxv*` 写的断言：
     ```cpp
     case Intrinsic::riscv_zvt_vtfmm_tvv:
       if (Op1.getValueType() == MVT::nxv8f16) {
         PseudoInst = RISCV::PseudoVTFMM_F16_TVV;
       } else {
         assert(Op1.getValueType() == MVT::nxv8f32);
         PseudoInst = RISCV::PseudoVTFMM_F32_TVV;
       }
     ```
2. **定长 `<8 x i8>`（64 bit）在 TypeLegalizer 里经历了什么？**
   - 在默认 `zvl32b`（32-bit 最小 VLEN）下，定长 `<8 x i8>` 超出了单个合法定长向量宽度，或者未在 `RISCVTargetLowering` 中标记为直接映射到 `VR`；
   - `DAGTypeLegalizer` 决定对 `<8 x i8>` 执行 **SplitVecOp（把 `<8 x i8>` 拆成两个 `<4 x i8>`）**；
   - `SplitVectorOperand` 依次检查节点 opcode——遇到目标自定义 intrinsic `ISD::INTRINSIC_VOID (llvm.riscv.zvt.vtmms.tvv)`，通用合法化器根本不知道矩阵乘指令的语义能不能把输入拆成两半，于是直接调用 `report_fatal_error("Do not know how to split this operator's operand!")`！

### 重载 Intrinsic 的命名修饰（Mangling）规则

同时看 `IntrinsicsRISCVZvt.td`：

```tablegen
class ZvtMatMulIntrinsic
    : DefaultAttrsIntrinsic<[], [llvm_anyint_ty, llvm_anyvector_ty, llvm_anyvector_ty],
                            [ImmArg<ArgIndex<0>>, IntrNoMem, IntrHasSideEffects]>;
```

因为参数表里用了多态通配类型 `llvm_anyint_ty` 和 `llvm_anyvector_ty`，LLVM 要求在 IR 文本中给函数名追加精确的类型后缀：
- `msetmtype`（1 个重载类型 `i32`，第 2 参数 `LLVMMatchType<0>` 不重复修饰）→ `@llvm.riscv.zvt.msetmtype.i32`
- `vtzero`（1 个重载类型 `i32`）→ `@llvm.riscv.zvt.vtzero.i32`
- `vtmms.tvv`（3 个重载类型：`i32`, `<vscale x 8 x i8>`, `<vscale x 8 x i8>`）→ `@llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8`
- `vtmv.v.t`（返回 `<vscale x 8 x i8>` + 参数 `i32`）→ `@llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32`

## 3. 动手实现（Implementation）：合法的可伸缩向量 IR 写法

对照 `examples/demo.ll`：

```llvm
declare void @llvm.riscv.zvt.msetmtype.i32(i32, i32)
declare void @llvm.riscv.zvt.vtzero.i32(i32 immarg)
declare void @llvm.riscv.zvt.vtle8.i32(i32, ptr)
declare void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 immarg, <vscale x 8 x i8>, <vscale x 8 x i8>)
declare <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32)

define <vscale x 8 x i8> @demo(
    i32 %mtype, i32 %vtype, i32 %tidx, ptr %p,
    <vscale x 8 x i8> %a, <vscale x 8 x i8> %b) {
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  call void @llvm.riscv.zvt.vtzero.i32(i32 0)
  call void @llvm.riscv.zvt.vtle8.i32(i32 %tidx, ptr %p)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
  %res = call <vscale x 8 x i8> @llvm.riscv.zvt.vtmv.v.t.nxv8i8.i32(i32 %tidx)
  ret <vscale x 8 x i8> %res
}
```

## 4. 可观测验证（Observe）：观察合法化前后的 SelectionDAG

用 `-debug-only=isel` 运行 `examples/demo.ll`，对比 `Initial selection DAG` 与 `Type-legalized selection DAG`：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -debug-only=isel \
  -filetype=asm examples/demo.ll -o /dev/null 2>&1 | grep -E "Initial|Type-legalized|zvt|PseudoVT" | head -n 30
```

因为 `nxv8i8` 已经是合法的 `VR` 类型，TypeLegalizer 不会对它做任何 Split/Widen，原样送进指令选择阶段，最终干脆利落地生成：

```asm
	msetmtype	a0, a1
	vtzero	mt0
	vtle8	a2, (a3)
	vtmms.tvv	mt0, v8, v9
	vtmv.v.t	v8, a2
	ret
```

## 5. 刻意破坏实验（Break-It Lab）：如果上层 MLIR/Triton 只有定长向量怎么办？

在 `triton-coral` 里，很多张量切块是定长的（比如固定 VLEN=128 bit 下的 `<16 x i8>`）。试试在给 `llc` 传 `-mattr=+zvl128b` + `vscale_range(2,2)` 时，用 `llvm.vector.insert` 把定长 `<16 x i8>` 桥接成 `<vscale x 8 x i8>`：

```llvm
%sv = call <vscale x 8 x i8> @llvm.vector.insert.nxv8i8.v16i8(<vscale x 8 x i8> poison, <16 x i8> %fixed, i64 0)
```

这正是 LLVM 社区处理“定长前端向量对接 RVV 可伸缩 intrinsic”的标准零开销桥接手法（`llvm.vector.insert` / `llvm.vector.extract` 在 `VLEN` 固定时会折叠为直接复用同一个 `VR` 寄存器，零额外指令！）。

## 6. 进阶思考（Deep Dive）

- 看 `RISCVISelDAGToDAG.cpp` 中 `vtfmm_tvv` 的分支：`if (Op1.getValueType() == MVT::nxv8f16)` 选 `PseudoVTFMM_F16_TVV`，`else` 直接 `assert(Op1.getValueType() == MVT::nxv8f32)`。如果未来要支持 `nxv4f32` 或 `nxv16f16`（不同 VLEN 配置下），这里应该如何改造成表驱动查表而不是硬编码断言？

下一节：深入 `Pat` 与手写 `Select` 的操作数布局、Chain 保序与 Pseudo 降级 → [L03.3 `Pat` 与手写 `Select` 分工](03-dag-isel-chains-and-pseudos.md)。
