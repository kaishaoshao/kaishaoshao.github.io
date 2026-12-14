# L07.3 RTL/QEMU 周期校准、上游评审红线与 `triton-coral` 契约衔接

## 1. 现场问题（Symptom）：`llvm-mca` 能出报告了，离真正交付给芯片团队和上层 Triton 还有哪三公里？

做到第 7.2 节，你已经拥有一个功能完备、测试全绿的 LLVM RISCV Zvt 后端。但在真实的 AI 芯片公司里，真正决定工具链成败的是最后三公里：
1. **数字可信**：把 `RISCVSchedCoralZvt.td` 里的占位周期校准成与 RTL 吻合的真实微架构模型；
2. **代码可维护 / 可上游化**：避免在下次升级 LLVM 主线时陷入无尽的合并冲突；
3. **上下游契约清晰**：明确 LLVM 24 Coral SDK 向上交给 `triton-coral`（MLIR/Triton）的精确边界。

## 2. 调度模型 RTL / 仿真器周期校准闭环

切记：**不要拿端到端大模型去拍脑袋调 `Latency`**，而要用微基准（Microbenchmark）逐个端口隔离测量：

| 校准微基准 | 测试方法（在 RTL 仿真器 / 芯片上跑 100 次循环） | 对应回填字段 |
| --- | --- | --- |
| **独立延迟探针** | 构造 RAW 真依赖链（如 `vtmms mt0 → vtmv.v.t v8, 0 → vadd.vv v8, v8, v8`）测单次端到端拍数 | `WriteCoralTileMMA.Latency`、`WriteCoralTileMove.Latency` |
| **背靠背吞吐探针** | 连续发射 16 条互相独立的 `vtmms.tvv mt0..mt15`（无数据依赖），总周期 / 16 | `WriteCoralTileMMA.ReleaseAtCycles` |
| **端口冲突探针** | 交替发射 `vtle8` 与 `vtmms.tvv`：对比总周期是 `max(T_mem, T_mma)` 还是 `T_mem + T_mma` | 决定 `CoralUnitTileMem` 与 `CoralUnitTileMMA` 是独立还是共享 `ProcResource` |
| **顺序/解耦队列探针** | 在 `vtmms.tvv` 后紧跟 4 条独立 `addi`，看总周期是否增加 4 拍 | 决定 `MicroOpBufferSize`（`0` vs `>0`）与 `IssueWidth` |

校准后的每一个数字，都必须在 `RISCVSchedCoralZvt.td` 的注释里写明来源（例如 `// Calibrated against CoralNPU RTL commit abc1234, DTCM hit`），方便下一代芯片演进追踪。

## 3. LLVM 上游评审（Upstream Review）必过检查清单

如果你计划把 Zvt 扩展或 `coral-rv32` 推回 LLVM 上游社区，Reviewer 一定会盯住以下 10 条红线：

| 检查项 | 上游硬性标准 | 本书对应的落地状态 |
| --- | --- | --- |
| **1. 规格锚点** | 未批准扩展须用 `RISCVExperimentalExtension` 并注明 spec 版本（v0.3 `zvt-20260427`） | Ch01.2 已讨论差异，上游化前须切 Experimental |
| **2. Feature 最小依赖** | 整数子扩展不得强制拉入 `Zve32f` | Ch01.2 已拆分为 `Zvtbase -> Zve32x` |
| **3. 编解码对称** | MC 汇编正负例 + `RISCVDisassembler` 反汇编回读全覆盖 | Ch01.3 + `zvt-basic.s` 已闭环 |
| **4. 内存与副作用精确** | 不得出现 `vtmv_v_t` 这种 `memory(none)` 导致的 GVN 错编 | Ch01.4 已给出 `IntrHasSideEffects` / `IntrInaccessibleMemOnly` 方案 |
| **5. VSETVLI 硬编码消除** | 拆分 `vtfmm.alt` 的 FP8/FP16 Pseudo、补齐 `isZvtZero` 与纯 Zvt 触发，并对 `setAVLImm(4)` 给出参数化方案 | Ch05.1 已修复前 3 项（`zvt-alt-fmm.ll` + `zvt-vsetvli.mir` 全绿），仅余 `setAVLImm(4)` 待微架构参数化 |
| **6. MachineVerifier 零警告** | 所有 CodeGen/MIR 测试必须通过 `-verify-machineinstrs` | Ch04.1 + `gemm_int8_16x16.ll` 已验证 |
| **7. 调度模型规范** | 使用 LLVM 24 `ReleaseAtCycles`、`InstRW` 覆盖 MC + Pseudo、附 `llvm-mca` 测试 | Ch06.2 + `coral-zvt.s` 已落地 |
| **8. CPU 与 Driver 一致** | `-mcpu=coral-rv32`、`RISCVTargetParser`、`DefaultMarch` 与 `-mattr` 边界清晰 | Ch02.2 / Ch02.3 已打通 |
| **9. 全量零回归** | `check-llvm-mc-riscv`、`check-llvm-codegen-riscv`、`llvm-mca/RISCV` 全绿 | Ch07.1 已验证 618 + 318 全绿 |
| **10. 文档同步** | 更新 `LLVM ReleaseNotes.rst` 与 `RISCVUsage.rst` | 上游 PR 提交前补齐 |

## 4. 向上衔接：`llvm-coral-zvt` 与 `triton-coral` 的契约边界

这套 LLVM 后端教程与同目录下的 **`triton-coral` 教程**正好构成上下衔接的完整编译器栈：

```text
  ┌──────────────────────────────────────────────────────────────────┐
  │  上层：triton-coral (Triton AST -> TTIR -> TTS/Linalg -> RVV/Zvt) │
  │    • 负责：张量切块 (Tiling)、片上 DTCM 规划、Tile 编号 (mt0..15)  │
  │            分配、定长张量桥接为可伸缩向量、双缓冲软件流水             │
  └───────────────────────────────┬──────────────────────────────────┘
                                  │  契约界面：
                                  │  1. 锁定 LLVM 24 SDK (6cce5bca3b + Zvt)
                                  │  2. 目标开关：-mtriple=riscv32 -mcpu=coral-rv32
                                  │  3. IR 契约：@llvm.riscv.zvt.* (<vscale x N x T>)
                                  │  4. 铁律：Tile 生命周期不跨非内联调用；
                                  │          活跃 Zvt 区段内不混入普通 RVV
                                  ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  底层：llvm-coral-zvt (本教程：LLVM 24 RISCV + Zvt 后端)           │
  │    • 负责：Target/Driver、SelectionDAG 合法化与指令选择、           │
  │            RVV/GPR 寄存器分配、VSETVLI 状态跟踪与 Hazard 检查、     │
  │            MachineScheduler 调度、ELF 机器码发射与反汇编             │
  └───────────────────────────────┬──────────────────────────────────┘
                                  ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  硬件/仿真：CoralNPU RTL / 仿真器 (RV32IMF_Zve32x + Zvt 16x16)     │
  └──────────────────────────────────────────────────────────────────┘
```

当你同时打通这两套教程，你就真正走完了现代 AI 芯片软件栈从 **Python `@triton.jit` 算子** 到 **MLIR 多级降级**，再到 **LLVM 后端指令选择、调度模型、机器码发射与微架构甘特图分析** 的全栈闭环。

## 5. 全书收尾交付与工作区资产对照

本教程配套的全部改动已经按职责拆分为 3 份可独立 `git apply --check` 的原子补丁（见 [examples/patches/README.md](../../examples/patches/README.md)）：
1. `01-coral-zvt-backend-enhancements.patch`（15 files, +596/-13）：解耦 `Zvtbase -> Zve32x`、反汇编表、`vtmv.v.t` GVN 修复、`CORAL_RV32`（自动 `DefaultMarch`）、`CoralZvtModel`、`RISCVZvtHazardVerifier` + `ZvtRegionDAGMutation` 及 VSETVLI 精度修复；
2. `02-coral-zvt-clang-builtins.patch`（5 files, +411/-1）：23 个 Clang Zvt Builtins、严格 Sema 校验与 `<riscv_zvt.h>` 头文件；
3. `03-coral-zvt-lit-tests.patch`（14 files, +469）：12 项 LLVM + 2 项 Clang 回归测试。

在 `compiler-1` 真实工程工作区 `/home/compiler-1/work/coral/` 中，配套工具链与仿真/前端仓库布局如下，可供后续 RTL 周期校准与 `triton-coral` 联调直接衔接：
- `coralnpu-compiler/out/llvm-zvt/build`：本教程验证用 LLVM 24 构建目录（不动 `install/`，保持 `triton-coral` SDK pin 稳定）；
- `coralnpu-rtl-sim/`：CoralNPU RTL 仿真仓库（供未来硅前 cycle 采样反填 `RISCVSchedCoralZvt.td`）；
- `triton-coral/` 与 `verify-llvm-zvt.py`：上层 Triton 后端及既有 SDK 冒烟脚本。
