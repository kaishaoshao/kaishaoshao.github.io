# L00.3 贯穿全书的 INT8 Tiled GEMM 微核与 LLVM 后端全景流水线

## 1. 现场问题（Symptom）：为什么 5 行直线代码教不会你后端优化？

很多编译器入门文章只拿一个 3 行直线函数做例子，结果读者学完之后依然搞不懂：
- 循环里的 PHI 节点和 `getelementptr` 地址递增怎么和矩阵指令混合调度？
- 标量指令、普通 RVV 指令、Zvt 指令混在一起时，VSETVLI 和寄存器分配器会做什么？
- 双缓冲（Double Buffering）的 `mt0` / `mt1` 在 `llvm-mca -timeline` 甘特图里到底能不能重叠？

为了避免“玩具例子陷阱”，本教程设计了一个**贯穿全书 8 章的真实微核**：`examples/gemm_int8_16x16.ll`。

## 2. 贯穿微核：`examples/gemm_int8_16x16.ll`

这个微核包含完整的前置配置（`entry`）、双 tile K 维累加循环（`loop`）以及写回清理（`exit`）：

```llvm
define void @gemm_int8_kloop(
    i32 %mtype, i32 %vtype, i32 %K,
    ptr %a_ptr, ptr %b_ptr, ptr %c_ptr,
    <vscale x 8 x i8> %va, <vscale x 8 x i8> %vb) {
entry:
  call void @llvm.riscv.zvt.msetmtype.i32(i32 %mtype, i32 %vtype)
  %tm = call i32 @llvm.riscv.zvt.msettm.i32(i32 16)
  %tn = call i32 @llvm.riscv.zvt.msettn.i32(i32 16)
  %tk = call i32 @llvm.riscv.zvt.msettk.i32(i32 4)
  call void @llvm.riscv.zvt.vtzero.i32(i32 0)
  call void @llvm.riscv.zvt.vtzero.i32(i32 1)
  br label %loop

loop:
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %pA = getelementptr inbounds i8, ptr %a_ptr, i32 %k
  %pB = getelementptr inbounds i8, ptr %b_ptr, i32 %k
  call void @llvm.riscv.zvt.vtle8.i32(i32 2, ptr %pA)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 0, <vscale x 8 x i8> %va, <vscale x 8 x i8> %vb)
  call void @llvm.riscv.zvt.vtle8.i32(i32 3, ptr %pB)
  call void @llvm.riscv.zvt.vtmms.tvv.i32.nxv8i8.nxv8i8(i32 1, <vscale x 8 x i8> %va, <vscale x 8 x i8> %vb)
  %k.next = add nuw nsw i32 %k, 4
  %cond = icmp slt i32 %k.next, %K
  br i1 %cond, label %loop, label %exit

exit:
  call void @llvm.riscv.zvt.vtse8.i32(i32 0, ptr %c_ptr)
  call void @llvm.riscv.zvt.vtdiscard()
  ret void
}
```

## 3. 底层原理（Under the Hood）：一个核函数在 LLVM 里的 10 次变形

当上述代码从前端一路走到机器码，会依次穿过以下 10 个核心节点——这也正是本书第 1–7 章的解剖路线图：

```text
 [1] Clang Driver & Builtins (Ch02.3, Ch03.1)
       │  -mcpu=coral-rv32 -> -cc1 -target-cpu coral-rv32 -> __builtin_riscv_zvt_*
       ▼
 [2] LLVM IR & 中端优化 opt (Ch01.4)
       │  IntrNoMem / IntrHasSideEffects 决定 GVN/DCE 能否消除或重排
       ▼
 [3] SelectionDAG: Type Legalizer (Ch03.2)
       │  把 <vscale x 8 x i8> 映射为合法 RVV MVT::nxv8i8；定长 <8 x i8> 在此崩溃
       ▼
 [4] SelectionDAG: RISCVDAGToDAGISel::Select (Ch03.3)
       │  TableGen Pat + 手写 C++ Select -> PseudoVTLE8 / PseudoVTMMS_TVV ($t0, %vA, %vB)
       ▼
 [5] SSA MIR & MachineVerifier (Ch04.1)
       │  检查隐式 Defs/Uses ($vtype, $vl)、寄存器类 (TR vs VR) 与 kill 标记
       ▼
 [6] Pre-RA MachineScheduler (Ch06.1, Ch06.2)
       │  依据 CoralZvtModel (ProcResource + ReleaseAtCycles) 对 SUnit 重排
       ▼
 [7] Register Allocation (RVVRegAlloc + Greedy RA) (Ch04.2, Ch04.3)
       │  为 GPR/VR 分配物理寄存器；TR 保持固定物理寄存器 $t0/$t1
       ▼
 [8] RISCVInsertVSETVLI + Hazard Verifier (Ch05.1, Ch05.2, Ch05.3)
       │  三阶段数据流格分析 SEW/VLMUL/AVL/TWiden，并防止 Zvt 活跃区段被错误插 vsetvli
       ▼
 [9] Pseudo Expansion & AsmPrinter / MCCodeEmitter (Ch01.1, Ch01.3)
       │  PseudoVTMMS_TVV -> MCInst(VTMMS_TVV) -> 4-byte 机器码 + .riscv.attributes
       ▼
[10] Disassembler & llvm-mca 静态微架构模拟 (Ch01.3, Ch06.3, Ch07.1)
          DecoderTableZvt32 反汇编回读 + 甘特图 (-timeline) 分析流水线气泡
```

## 4. 可观测验证（Observe）：实测 `gemm_int8_16x16.ll` 端到端产出

在完成第 2、6 章的 `coral-rv32` 与 `CoralZvtModel` 后，使用 `-verify-machineinstrs` 编译该微核：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -filetype=asm examples/gemm_int8_16x16.ll -o -
```

实测输出（关键片段）：

```asm
	.attribute	4, 16
	.attribute	5, "rv32i2p1_m2p0_f2p2_zicsr2p0_zmmul1p0_zve32x1p0_zvl32b1p0_zvt8e0p3_zvtbase0p3_zvti8i32mm0p3"
gemm_int8_kloop:
# %bb.0:                                # %entry
	li	a6, 0
	msetmtype	a0, a1
	li	a0, 16
	msettm	zero, a0
	msettn	zero, a0
	li	a0, 4
	msettk	zero, a0
	vtzero	mt0
	vtzero	mt1
	li	a0, 2
	li	a1, 3
.LBB0_1:                                # %loop
	add	a7, a3, a6
	vtle8	a0, (a7)
	vtmms.tvv	mt0, v8, v9
	add	a7, a4, a6
	vtle8	a1, (a7)
	addi	a6, a6, 4
	vtmms.tvv	mt1, v8, v9
	blt	a6, a2, .LBB0_1
# %bb.2:                                # %exit
	vtse8	zero, (a5)
	vtdiscard
	ret
```

仔细看上面 20 行汇编里的四个细节：
1. `.attribute 5` 中精确包含了 `zve32x1p0` 而**没有**被迫拉入 `zve32f`；
2. 常量 `li a0, 2` 和 `li a1, 3` 被 LICM/ISel 提到循环外，循环体里只剩地址加法、`vtle8`、`vtmms.tvv` 和循环计数；
3. `addi a6, a6, 4` 被调度器放到了 `vtle8 a1, (a7)` 和 `vtmms.tvv mt1, v8, v9` 之间；
4. `-verify-machineinstrs` 全程零警告通过。

## 5. 刻意破坏实验（Break-It Lab）：用 `-stop-after` 切开编译流水线

运行以下命令，分别截取同一个函数在 3 个不同阶段的 MIR 快照，并用 `diff -u` 观察 Pass 做了什么：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -stop-after=finalize-isel \
  examples/gemm_int8_16x16.ll -o /tmp/1-isel.mir
llc -mtriple=riscv32 -mcpu=coral-rv32 -stop-after=riscv-insert-vsetvli \
  examples/gemm_int8_16x16.ll -o /tmp/2-vsetvli.mir
llc -mtriple=riscv32 -mcpu=coral-rv32 -stop-after=riscv-expand-pseudo \
  examples/gemm_int8_16x16.ll -o /tmp/3-expand.mir

grep -E "MSET|VT" /tmp/1-isel.mir
grep -E "MSET|VT" /tmp/3-expand.mir
```

观察 `PseudoVTLE8`、`PseudoVTMMS_TVV` 是在哪一步从伪指令变成最终 MC 指令 `VTLE8`、`VTMMS_TVV` 的（提示：并不是在 `riscv-expand-pseudo`，而是在 `AsmPrinter` 阶段的 `RISCVGenMCPseudoLowering.inc` 降级表中完成！）。

## 6. 进阶思考（Deep Dive）

- 在 `gemm_int8_kloop` 中，`msettm`/`msettn`/`msettk` 的返回值 `%tm`/`%tn`/`%tk` 都没有被后续使用，但编译产物里它们并没有被死代码消除删掉，只是目标寄存器变成了 `zero`。这是由 `IntrHasSideEffects` 还是 `hasSideEffects = 1` 保证的？如果把二者之一去掉，分别会在 `opt` 还是 `llc` 阶段被删掉？

下一章，我们正式掀开 Zvt 补丁与 TableGen `.inc` 生成代码的盖子 → [第 1 章 补丁解剖与 TableGen `.inc` 内部机制](../01-patch-and-tablegen/README.md)。
