# 第 5 章 SIMT 编译器核心（下）：SelectionDAG、MIR 与机器分支治理

> 本章立意：**IR 层插完 `vx_split`/`vx_join`，工作其实才做了一半**。上游 LLVM `RISCV` 是按标量 CPU 设计的后端：SelectionDAG 会把 `icmp + br` 合并成 `blt`、指令调度和寄存器分配会在 `vx_split` 和条件分支之间插进 `lw`/`mv`、`RISCVISelLowering::emitSelectPseudo` 会在机器层凭空造出新的条件分支。本章深入 SelectionDAG 与 MIR 层，把这三座大山逐一拆平。

## 这一章解决什么问题

| 机器层难题 | 破坏了哪条硬件/语义约束 | 本章的工程解法 |
|---|---|---|
| `vx_split` 与条件分支之间被调度器/RA 插指令 | 破坏 [L00.2](../00-hardware-and-boot/02-isa-csr-and-ipdom.md) 的 `PC + 4` 铁律 | `PseudoVXSplitBeq` 伪指令融合 + `RISCVExpandPseudoInsts` Post-RA 原子展开 |
| `token` 寄存器跨分歧存活 & 非内联 `__device__` 调用 | 分支溢出、callee 破坏 caller 的 IPDOM 栈或返回 mask | 依托 `vx_start.S` 每 hart 独立栈；所有设备函数统一走 `UnifyFunctionExitNodes` + IPDOM 深度核算 |
| `emitSelectPseudo`（尤其浮点 `select`）在 MIR 新增未保护分支 | 混合 lane 走未受 `vx_split` 保护的 `bne`/`beq` | 整数走 `+zicond` (`czero.*`)，浮点走 `fmv.x.w`+`czero` 或机器层拦截，外加 `RISCVVortexVerifySIMTPass` 终检 |

## 这一章不解决什么

不涉及共享内存与块内屏障（第 6 章），不涉及 Driver 打包与 runtime（第 7 章）。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 4 章输出的带 `int_riscv_vortex_split/join` 的结构化 IR | `PseudoVXSplitBeq` 伪指令定义、融合 Pass 与 `RISCVExpandPseudoInsts` 展开代码 |
| 理解 [L00.3](../00-hardware-and-boot/03-boot-chain-and-vxbin.md) 的每 hart 独立栈布局 | 非内联 `__device__` 调用与 `token` 寄存器的 RA 边界设计 |
| — | 整数/浮点 `select` 的 Zicond 治理策略与发射前 `RISCVVortexVerifySIMTPass.cpp` |

## 本章目录

- [L05.1 SelectionDAG 到 MIR：PseudoVXSplitBeq 原子绑定与 PC+4 铁律](01-pseudo-split-branch.md)
- [L05.2 token 寄存器活跃期、Post-RA 捆绑、非内联 __device__ 调用与每线程栈帧](02-token-ra-and-device-calls.md)
- [L05.3 机器层新增分支治理：emitSelectPseudo、Zicond 与 VerifySIMTPass](03-machine-branch-and-zicond.md)

## 开始前

本章全部涉及 LLVM 23.1.4 的 MIR / SelectionDAG 源码（`RISCVInstrInfoXVortex.td`、`RISCVExpandPseudoInsts.cpp`、`RISCVISelLowering.cpp`、`RISCVTargetMachine.cpp`），均为拟实现代码，建议配合 `llc -print-after=riscv-isel -print-after=prologepilog` 对照阅读。

## 完成这一章

- **通过条件** 反汇编中每条 `vx_split` 紧接一条 `beq`/`bne`，中间零插入指令；`-O0` 与 `-O2` 下浮点与整数 `select` 均无未受保护的 divergent 机器分支；`RISCVVortexVerifySIMTPass` 能主动捕获人为破坏的 `PC+4` 负例。
- **交付产物** `PseudoVXSplitBeq` 全链路代码、MIR 变换前后对照、以及发射前守卫 Pass 与 `lit` 测试。

---

[上一章](../04-simt-ir-and-cfg/README.md) · [全书目录](../../tutorial.md) · [下一章](../06-memory-and-sync/README.md)
