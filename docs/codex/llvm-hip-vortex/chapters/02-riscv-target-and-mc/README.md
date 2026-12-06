# 第 2 章 LLVM RISCV Target 扩展与 MC 编解码全链路

> 本章立意：**`-mcpu=vortex` 不是一个名字，而是 LLVM `RISCV` Target 里四层相互咬合的契约**——Subtarget 能力集合、逻辑 kernel 身份属性、独立命名空间的 MC 编解码表、以及从 Clang Builtin 到 SelectionDAG 的四层指令流水线。本章把所有自定义指令的底层骨架一次性立起来，为第 3～6 章的自动 Wrapper、SIMT 与 LMEM 打通工具链底座。

## 这一章解决什么问题

| 问题 | LLVM 23 核心落点 | 没做对的后果 |
|---|---|---|
| `-mcpu=vortex` 与 `xvortex` 如何驱动整个后端？ | `RISCVFeatures.td`、`RISCVProcessors.td`、`RISCVGenSubtargetInfo.inc` | 特性缺失、RV32 静默改位宽、普通 RV64 被污染 |
| 如何把逻辑 kernel 身份精准传给后端且不误伤 `generic-rv64`？ | `clang/lib/CodeGen/Targets/RISCV.cpp`（`hasFeature("xvortex")` 门控） | 普通 RV64 HIP 函数被错当 Vortex kernel 包装 |
| 如何一次把 `vx_tmc`/`vx_split`/`vx_join`/`vx_bar`/`vx_vote_*` 接入 MC？ | `RISCVInstrInfoXVortex.td` + `RISCVDisassembler.cpp`（`DecoderNamespace`） | CUSTOM0 解码冲突或关 feature 仍能汇编 |
| 如何把一条指令走完四层（设备/SDK/MC/编译器生成）并管理整个 ISA 覆盖矩阵？ | `IntrinsicsRISCVXVortex.td`、`BuiltinsRISCV.td`、`TargetBuiltins/RISCV.cpp`、ISel `Pat` | RV64 `i32`/`i64` 合法类型不匹配、矩阵无法结算 |

## 这一章不解决什么

不做 SIMT CFG/MIR 分歧转换（第 4、5 章）、不做 ELF 链接与 SimX 启动（第 3 章）、不做单源 HIP Driver 路由（第 7 章）。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 1 章观察到的 `device.ll` 与属性缺口，以及已增量构建的 LLVM 23.1.4（[build.md](../../build.md)） | `-mcpu=vortex` + `xvortex` + 收窄门控的 `vortex-hip-kernel` |
| 第 0 章核对的 CUSTOM0/1 编码表 | 全套 Vortex 核心自定义指令的 TableGen 定义与 MC 回归测试 |
| — | `VX_VOTE_ALL` 四层端到端样例 + 完整 ISA 覆盖矩阵与拒绝策略 |
| — | 第 3 章直接可用的 `store42.o`（ELF64, `lp64d`, `+xvortex`） |

## 本章目录

- [L02.1 CPU、Subtarget、xvortex Feature 与 kernel 标记契约](01-cpu-feature-and-kernel-attr.md)
- [L02.2 MC 编解码全链路：CUSTOM0/1 指令集与 DecoderNamespace](02-mc-custom-isa.md)
- [L02.3 从 Intrinsic、Clang Builtin 到 SelectionDAG 指令选择](03-intrinsic-builtin-isel.md)

## 开始前

确认 `cmake --build /home/kaikai/vortex-word/build/llvm --parallel 4 --target clang llvm-mc llvm-objdump llc opt FileCheck` 可正常增量构建。本章同时标出了**已合入 `dev/vortex` 的提交**（`2cbb216a2`、`0d3d3fcd2`、`d558c7fd0`）与**待你照着敲的拟实现代码**。

## 完成这一章

- **通过条件** `vortex-cpu.ll`、`vortex-kernel-attr.hip`、`xvortex-tmc-*.s`、`xvortex-vote.ll` 等 `lit` 测试全绿；`-mattr=-xvortex` 下所有 `vx_*` 助记符均报错；产出带 `lp64d` 与 `xvortex1p0` 的 `store42.o`。
- **交付产物** 完整 TableGen/C++ 改动、对应 `lit` 回归集与四层 ISA 覆盖矩阵。

---

[上一章](../01-hip-frontend/README.md) · [全书目录](../../tutorial.md) · [下一章](../03-kernel-abi-and-image/README.md)
