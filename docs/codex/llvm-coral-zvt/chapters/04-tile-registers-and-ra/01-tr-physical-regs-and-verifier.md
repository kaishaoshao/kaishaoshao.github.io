# L04.1 `TR` 寄存器类、`getTileReg` 与 `-verify-machineinstrs` 门禁

## 1. 现场问题（Symptom）：为什么 MIR 里出现的是 `$t0`，而不是 `%tile0:tr`？

用 `-stop-before=riscv-insert-vsetvli` 导出 `examples/demo.ll` 的 MIR，仔细看这几行：

```mir
    MSETMTYPE %0, %1, implicit-def dead $vtype, implicit-def dead $vl
    PseudoVTZERO $t0, implicit $vtype, implicit $vl
    PseudoVTLE8 %2, %3, implicit $vtype, implicit $vl
    PseudoVTMMS_TVV $t0, killed renamable $v8, killed renamable $v9, implicit $vtype, implicit $vl
    renamable $v8 = PseudoVTMV_V_T_E8 %2, implicit $vtype, implicit $vl
```

两个令人意外的细节立刻跳了出来：
1. 向量参数已经被分配器标成 `renamable $v8` / `$v9`，而 tile 参数写的是 **`$t0`**（注意：在 LLVM 24 `RISCVRegisterInfo.td` 中，复用 `XSfmmbase` 的 tile 寄存器在 MIR 内部名为 `$t0`–`$t15`，对应汇编打印名 `mt0`–`mt15`——别和标量临时寄存器 `x5/t0` 混淆，`x5` 在 MIR 里统一打印为 `$x5`！）；
2. `$t0` 前面**没有 `def`**，也没有 `renamable`——它在操作数列表里是作为一个只读物理输入 `(ins TR:$rd, ...)` 出现的！

## 2. 底层原理（Under the Hood）：复用 `XSfmmbase` 的 `TR` 类与 `getTileReg`

打开 `llvm/lib/Target/RISCV/RISCVRegisterInfo.td`（以及补丁的注释）：

```tablegen
// XSfmmbase 定义了 16 个 4-bit 编号的 tile 物理寄存器（汇编名 mt0-mt15）
// Zvt 直接复用 RegisterClass TR，避免在 RISCVRegisterInfo.td 里重复造轮子
```

在 `RISCVISelDAGToDAG.cpp` 中，补丁通过辅助函数 `getTileReg(TileNum)` 完成映射：

```cpp
// TileNum (0..15) -> RISCV::MT0 .. RISCV::MT15 (属于 TR 寄存器类)
CurDAG->getRegister(getTileReg(TileNum), XLenVT)
```

### 为什么 `ZvtMatmul` 和 `VPseudoZvt_MatMul` 把 `TR:$rd` 放在 `(ins ...)` 而不是 `(outs ...)`？

```tablegen
class VPseudoZvt_MatMul<RegisterClass mtd_class, RegisterClass vr_class>
    : RISCVVPseudo<(outs), (ins mtd_class:$rd, vr_class:$vs2, vr_class:$vs1)>
```

这是刻意为之的工程取舍：
- 如果把 `TR:$rd` 放进 `(outs)`，LLVM 会要求 `int_riscv_zvt_vtmms_tvv` 有返回值，并且在 SSA 形式下每次累加都必须定义新的虚拟寄存器；
- 把 `TR:$rd` 放进 `(ins)` 并搭配 `hasSideEffects = 1` + `Chain`，对 LLVM 来说它就像一个“指定硬件累加槽位号的静态标签”，既免去了 `TR` 的 SSA 化与寄存器分配，又能把 4-bit tile 号直接透传给 `RISCVGenMCCodeEmitter.inc`！

## 3. 动手实现（Implementation）：把 `-verify-machineinstrs` 变成你的第一道防线

在 LLVM 后端开发中，最危险的事情是：**代码在没有开 verifier 时“看起来能生成汇编”，但在开 `-O2` 或复杂控制流下随机崩溃**。

`-verify-machineinstrs` 会在**每一个** Machine Pass 之后执行 `MachineVerifier`，逐条检查：
1. 每条 `MachineInstr` 的操作数个数、类型、寄存器类（`TR` vs `VR` vs `VRM2` vs `VRM4`）是否与 `MCInstrDesc` 匹配；
2. 所有隐式读写（`implicit $vtype`、`implicit $vl`、`implicit $frm`）是否完整；
3. 物理寄存器的 `live-in`、`kill`、`undef`、`dead` 标志在基本块边界上是否一致（未定义使用立刻报错！）；
4. 如果某个物理寄存器在 `(ins)` 里出现，它是否被标记为 **Reserved Register（保留寄存器）**！

> **为什么 `PseudoVTMMS_TVV $t0, ...` 能在 `-verify-machineinstrs` 下不报 “Using an undefined physical register `$t0`”？**
> 因为 `RISCVRegisterInfo::getReservedRegs()` 把全部 `TR` 物理寄存器（`mt0`–`mt15`）都标为了 **Reserved（保留寄存器）**！对 Reserved 寄存器，`MachineVerifier` 允许直接作为物理操作数引用而不要求前置 MIR `def` 或基本块 `liveins`。

## 4. 可观测验证（Observe）：实测贯穿微核通过全流程 MachineVerifier

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -verify-machineinstrs \
  -filetype=asm examples/gemm_int8_16x16.ll -o /dev/null
echo "exit=$?"
```

实测结果：`exit=0`，全程跨越 ISel → Pre-RA Sched → RVVRegAlloc → VirtRegRewriter → InsertVSETVLI → Post-RA Sched → AsmPrinter 无任何 Verifier 错误。

## 5. 刻意破坏实验（Break-It Lab）：用 `-verify-machineinstrs` 抓一个经典寄存器类错误

复制一份 `examples/zvt-vsetvli.mir`，把 `PseudoVTMMS_TVV $t0, ...` 改成 `PseudoVTMMS_TVV $x10, ...`（误把 GPR 传给了要求 `TR` 的操作数），然后跑：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -run-pass=riscv-insert-vsetvli \
  -verify-machineinstrs /tmp/bad_tr.mir -o /dev/null
```

`MachineVerifier` 会立刻拦截并给出精准诊断：`*** Bad machine code: Illegal physical register for instruction ***` —— 这比等汇编器乱编码安全一百倍。

## 6. 进阶思考（Deep Dive）

- `RISCVRegisterInfo::getReservedRegs()` 把 `TR` 标为保留寄存器后，虽然让 `MachineVerifier` 放行了 `$t0`，但也带来了一个副作用：**编译器不再自动追踪 `$t0` 的活跃区间（Liveness）**。这在单函数内还可控，一旦发生跨函数调用（Function Call）或函数内联（Inlining）会怎样？下一节我们专门剖析这个问题。

下一节：物理寄存器在 `LiveIntervals`、Coalescing 与调用约定中的真实行为 → [L04.2 物理寄存器与 ABI 语义](02-liveness-coalescing-and-abi.md)。
