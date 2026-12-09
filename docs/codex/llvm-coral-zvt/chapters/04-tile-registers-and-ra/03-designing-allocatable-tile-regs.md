# L04.3 进阶架构设计：如何把静态 `TR` 演进为可分配的虚拟 Tile 寄存器

## 1. 现场问题（Symptom）：什么时候“上层手动编号 `mt0..mt15`”会不够用？

在简单的 GEMM 微核里，上层 MLIR/Triton 手动指定 `mt0`/`mt1` 很轻松。但一旦进入复杂融合算子（如 **FlashAttention** 的 `Q·K^T` → `Softmax` → `P·V` 连续多级矩阵乘、多分支残留连接、或者多维循环展开），手动硬编码 tile 号会迅速失控：
- 不同算子块互相踩 tile；
- 活跃 tile 超过 16 个时，上层必须手写复杂的片上 DTCM 临时搬出/搬回逻辑；
- 无法享受 LLVM `Greedy Register Allocator` 的 live-range splitting、rematerialization（对 `vtzero` 直接重算而不用溢出！）等成熟优化。

LLVM 上游已经为 **Intel AMX**（`tmm0`–`tmm7`）跑通了完整的“虚拟 Tile 寄存器分配”机制。本节对照 AMX 与 RISC-V 后端，给出把 Coral `TR` 演进为可分配寄存器的 **4 步架构蓝图**。

## 2. 底层原理（Under the Hood）：让 `Greedy RA` 接管 `TR` 的 4 个必备支柱

### 支柱 1：IR 类型表示（Opaque Target Extension Type）
不要再传 `i32 immarg`，而是像 `x86_amx` 一样定义不透明目标扩展类型（或在 LLVM 24 中使用 `target("riscv.zvt.tile")`）：

```llvm
; 演进后的 SSA 形态：Tile 是真正的一等 SSA 值！
%t0 = call target("riscv.zvt.tile") @llvm.riscv.zvt.vtzero()
%t1 = call target("riscv.zvt.tile") @llvm.riscv.zvt.vtmms.tvv(
        target("riscv.zvt.tile") %t0, <vscale x 8 x i8> %a, <vscale x 8 x i8> %b)
call void @llvm.riscv.zvt.vtse8(target("riscv.zvt.tile") %t1, ptr %c_ptr)
```

看这一步带来的质变：**L01.4 的 GVN 漏洞和跨函数踩 tile 问题瞬间从根上消失！** 因为 `%t1` 显式依赖 `%t0`，SSA Def-Use 链直接精确表达了每个 tile 的读写依赖，根本不需要靠粗暴的全局 `IntrHasSideEffects` 强行串行化！

### 支柱 2：Two-Address 累加约束（`Constraints = "$rd = $rd_in"`）
矩阵乘是原地累加（`mt[d] += A * B`）。在 TableGen 中将 Pseudo 改为 Tied Operand：

```tablegen
let Constraints = "$rd = $rd_in" in
def PseudoVTMMS_TVV_ALLOC
    : RISCVVPseudo<(outs TR:$rd),
                   (ins TR:$rd_in, VR:$vs2, VR:$vs1)>;
```

`TwoAddressInstructionPass` 和 `RegisterCoalescer` 看到 `$rd = $rd_in` 后，会自动把 `%t0` 与 `%t1` 分配到同一个物理 `mtN` 寄存器，实现零拷贝原地累加；只有当 `%t0` 在累加后**仍然**被其他路径使用时，才会触发一次 tile 拷贝。

### 支柱 3：解除 Reserved 标记 + 实现 3 个核心 `TargetInstrInfo` 钩子
在 `RISCVRegisterInfo::getReservedRegs()` 中不再保留 `MT0`–`MT15`（当启用可分配模式时），并在 `RISCVInstrInfo.cpp` 中补齐寄存器分配器必调的 3 个虚函数：

| 虚函数 | 触发时机 | Zvt 实现思路 |
| --- | --- | --- |
| **`copyPhysReg()`** | `TwoAddressPass` 或 RA 需要把 `mtA` 复制到 `mtB` | Zvt 没有直接 `mt-to-mt` 搬运指令，可通过临时栈槽 `vtse` + `vtle`，或逐行 `vtmv.v.t` + `vtmv.t.v` 展开 |
| **`storeRegToStackSlot()`** | 活跃 tile 超过 16 个，Greedy RA 决定把某个 tile 溢出到栈/DTCM | 展开为 `vtse32` / `vtse8`（注意需记录当前 `mtype` 或按最大 tile 字节数对齐分配 `FrameIndex`！） |
| **`loadRegFromStackSlot()`** | 后续再次使用被溢出的 tile，从栈槽回填 | 展开为对应的 `vtle32` / `vtle8` |
| **`isAsCheapAsAMove()` / Remat** | RA 决定对 `vtzero` 溢出还是重算 | 标记 `PseudoVTZERO` 为 `isReMaterializable = 1`——RA 遇到压力时会直接丢弃并重新发射 `vtzero`，省掉整块 tile 访存！ |

### 支柱 4：Spill 栈槽大小与 `mtype` 协同（最隐蔽的硬件约束）
普通标量寄存器宽度固定（32 bit），但 Zvt 的一个 tile 占多少字节取决于当前的 `mtype`/`tm`/`tn`！
- 在 CoralNPU 固定 16×16×32-bit（1024 字节/tile）或 `VLEN` 绑定的硬件配置下，可以在 `RISCVRegisterInfo.td` 中给 `TR` 指定 `RegInfo` 固定 `SpillSize` 和 `SpillAlignment`（例如 1024 字节、64 字节对齐）；
- 若芯片支持动态可配置 tile 形状，则必须在溢出前插入配置保存/恢复，或像 Intel AMX 的 `X86LowerAMXType` / `X86PreTileConfig` Pass 一样，在 RA 之前把每个 tile 的形状元数据绑定到栈槽。

## 3. 对比总结：静态 `TR` vs 虚拟可分配 `TR`

| 维度 | 静态 `TR`（当前补丁） | 虚拟可分配 `TR`（演进方案） |
| --- | --- | --- |
| 实现复杂度 | 极低（~50 行 C++） | 中高（IR 类型 + Tied Pseudo + Spill/Reload + Config Pass） |
| 谁负责 Tile 分配 | 上层 MLIR/Triton 或手写汇编 | LLVM `Greedy RA` 自动分配与溢出 |
| 跨函数调用安全性 | 需人工/上层保证 | 由 ABI + `RegMask` 自动保护 |
| 融合大算子扩展性 | 超过 16 个 tile 极难手工调度 | 自动 Live-Range Splitting & Rematerialization |
| 适用阶段 | 芯片 bring-up、固定 microkernel | 通用 AI 编译器、复杂融合图自动代码生成 |

## 4. 进阶思考（Deep Dive）

1. 对照 CoralNPU 的片上存储结构（DTCM 容量有限，普通栈和张量缓冲可能位于不同地址空间）：如果 `storeRegToStackSlot` 把 1KB 的 tile 溢出到了慢速 DDR 栈上，性能可能会暴跌 10 倍。在真实 AI 芯片编译器里，为什么很多团队会选择“**MLIR 层做全局片上 Scratchpad 规划 + LLVM 层仅在超限时兜底溢出**”的混合分层策略？
2. 查阅 LLVM 上游 `llvm/lib/Target/X86/X86TileConfig.cpp` 和 `X86FastTileConfig.cpp`，对比 AMX 的 `ldtilecfg` 与 Zvt 的 `msetmtype` 有何异同。

第 4 章把 Tile 寄存器的现状与未来讲透了。下一章进入全书最硬核的后端 Pass 实战：**吃透 `RISCVInsertVSETVLI` 三阶段数据流格，复现真实 `vadd.vv` 干扰事故，并手写一个真正可运行的 `RISCVZvtHazardVerifier` Pass 与 `ScheduleDAGMutation`！** → [第 5 章 VSETVLI 数据流与手写 Hazard Pass](../05-vsetvli-and-hazard-pass/README.md)。
