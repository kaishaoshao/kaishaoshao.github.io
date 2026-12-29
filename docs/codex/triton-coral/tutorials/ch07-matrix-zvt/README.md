# 第 7 章：单核矩阵语义与 Zvt 全指令生成（阶段 S8）

> **本章定位**：本章**只聚焦 Zvt 矩阵指令生成**——把 Triton 的 `tl.dot` / `linalg.matmul`（**全部 5 种 dtype：`i8 / u8 / f32 / f16 / bf16`**）降级为 CoralNPU Zvt 指令，并按第 6 章 **Route B** 思路覆盖锁定 `llvm-zvt` 支持的全部 **18 / 18 条 `Zve32f`-合法 Zvt 指令**（`origin/coral-tutorial-v1 @ a8ac24c6af`，`L07` **6/6 PASS**）。
>
> *(注：默认 `coral-rvv-sim` 未开 `-DZVT_ON`。无 Zvt 硬件时的 RVV `vfmacc.vf` 回退脚本位于 [examples/ch07/README.md](../../examples/ch07/README.md) 的「非 Zvt 代码」栏，仅在 [7.4 节](04-zvt-acceptance.md) 末尾备注。)*

---

## 一、20 条 `llvm.riscv.zvt.*` 全指令覆盖盘点

| 类别 | 指令 | 状态（`e1fa027bf3`） | 发射方式 |
| :--- | :--- | :---: | :--- |
| **配置与生命周期（6/6）** | `msetmtype`、`msettm`、`msettn`、`msettk`、`vtzero`、`vtdiscard` | **`[已验证]`** | Route B `llvm.riscv.zvt.*` + `coral_zvt.S` |
| **Tile 直连访存（6/6）** | `vtle8`、`vtle16`、`vtle32`、`vtse8`、`vtse16`、`vtse32` | **`[已验证]`** | Route B `llvm.riscv.zvt.*` |
| **Tile ↔ 向量（2/2）** | `vtmv.v.t`（读出）、**`vtmv.t.v`（预加载 `acc`）** | **`[已验证]`** | Route B `LLVM::InlineAsmOp` + `coral_zvt.S`（规避 `llvm-zvt` SelectionDAG 未支持 `vtmv` intrinsic） |
| **矩阵乘加变体（4/4）** | `vtmms.tvv` (`i8`)、`vtmmu.tvv` (`u8`)、`vtfmm.tvv` (`f32`)、`vtfmm.alt.tvv` (`f16/bf16`) | **`[已验证]`** | Route B `llvm.riscv.zvt.*` + `coral_zvt.S` |
| **RV64 / e64 专属（0/2）** | `vtle64`、`vtse64` | **RV32+Zve32f 不支持** | `llvm-zvt` 汇编器直接报 `unrecognized instruction mnemonic` |

> **实测验证汇总**：`CoralZvtIntrinsicsPass`（Route B）产出 `1460 B` obj 命中全部 **18/18** 条合法操作码；`coral_zvt.S` 链接出 `6324 B` 全 dtype ELF；`libtriton.so` 已打通 **5/5 dtype**（`i8/u8/f32/f16/bf16`）`linalg.matmul → coral.tile_mma → call @coral_zvt_accumulate_*`；宿主侧 K-major 打包 **5/5 dtype `diff=0`**。

---

## 二、本章 3 层现状对照

```mermaid
flowchart TD
    A["linalg.matmul (i8 / u8 / f32 / f16 / bf16)"] --> B["LinalgToCoralTilePass (别名校验 -> coral.tile_mma)"]
    B --> C["CoralTileToDeviceCallPass (@coral_zvt_accumulate_{i8,u8,f32,f16,bf16})"]
    B --> D["Route B: CoralZvtIntrinsicsPass (18/18 Zvt opcodes)"]
    C --> E["coral_zvt_host.c (K-major pack) + coral_zvt.S (含 vtmv.t.v 预加载)"]
    D --> F["llvm-zvt llc / ld.lld (RV32+Zvt ELF)"]
    E --> F
```

| 层次 | 状态 | 说明 |
| :--- | :---: | :--- |
| **全自动 Triton `tl.dot` → Zvt ELF** | `[已验证]` | `i8 / f32 / f16 / bf16` 直出 RV32+Zvt ELF；`linalg.matmul` **5/5 dtype**（含 `u8`）裸指针调用 |
| **18/18 条 Zve32f-合法 Zvt 指令** | `[已验证]` | Route B `CoralZvtIntrinsicsPass` + `coral_zvt.S` 双路通过 `llvm-objdump` |
| **在线 Zvt RTL 执行** | `[待工程落地]` | 唯一外部缺口：在线 RTL 仿真需带 `--vme`/`-DZVT_ON` 的 `smoke_die_vme`（默认 `coral-rvv-sim` 不解码 Zvt） |

---

---

## 三、Ch07 是否已经“完全实现” Zvt 生成？为什么这样设计？

**诚实回答：在「指令编码与 MLIR 降级」层已 100% 完成，但在「Triton 全自动一键端到端 + 在线 Zvt RTL」层还有明确边界，分 3 层看最清楚：**

| 层次 | 是否完全实现 | 现状与原因 |
| :--- | :---: | :--- |
| **1. 指令编码覆盖（18/18 合法指令）** | **已完成** | `CoralZvtIntrinsicsPass` + `coral_zvt.S` 覆盖 `llvm-zvt` 在 RV32+`Zve32f` 下全部 **18/18** 条合法指令（仅 `vtle64`/`vtse64` 为 RV64/e64 专属，汇编器不识别） |
| **2. Triton → Zvt 全自动接线** | **部分完成** | `linalg.matmul → coral.tile_mma → call @coral_zvt_accumulate_*` 已打通 **5/5 dtype**；但前端 `coral_min_dot_size` / `DotToLinalg.cpp` 仍只放行 signed `INT8 16×16×32`，且 `addCoralStandardLLVM` 尚未开启 `useBarePtrCallConv = true`；此外 `coral.tile_mma` 主线仍经 `coral_zvt_host.c` + `coral_zvt.S`，尚未跳过 C 包装直接内联 Route B IR |
| **3. 在线 Zvt RTL 硬件执行** | **待接仿真器** | 官方 `coralnpu` 分支 `feat/ncoral-dma-events-zvt` 内置 Zvt RTL（`smoke_die_vme`），但 `compiler-1` 默认 `coral-rvv-sim` 未开 `-DZVT_ON`、不解码 Zvt |

### 为什么要这样实现？（4 个工程原因）

1. **不能指望 LLVM 自动向量化吐出 Zvt**：LLVM 24 的通用循环向量化器无法把三重循环识别成二维外积 `vtmms.tvv`/`vtfmm.tvv`，必须用自定义 `coral.tile_mma` 锁住矩阵语义或直接发 `llvm.riscv.zvt.*`。
2. **双轨并行（Route B + `coral_zvt.S`）**：`coral_zvt.S` 严守官方 `zvt.c` 的硬件时序（`msetmtype → msettn` 紧邻，中间绝不能被插入 `vsetvli`）；`CoralZvtIntrinsicsPass` 则打通从 MLIR 直接发射全部 18/18 条合法指令（含 `msettm/msettk` 动态分块与 `vtle/vtse` 直连访存）的能力，为后续去掉 C 包装铺路。
3. **`vtmv.v.t` / `vtmv.t.v` 用 InlineAsm 绕开 LLVM 缺陷**：锁定 `llvm-zvt` 虽然在 `IntrinsicsRISCVZvt.td` 声明了这两个 intrinsic，但 SelectionDAG 漏写了匹配规则（实测报错 `Cannot select`）；用 `LLVM::InlineAsmOp` 可在不改 LLVM 源码的前提下精准发射硬件编码。
4. **默认关闭（`CORAL_ENABLE_ZVT=0`）**：默认 `coral-rvv-sim` 不解码 Zvt 且 Zvt 需要额外 `-march` 扩展，隔离在开关后能保证 Ch01–Ch06 常规 RVV 回归零破坏。

## 本章小节目录（纯 Zvt 主线：5 篇）

- [7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）](00-zvt-basics.md) `[已验证]`：标量/RVV/Zvt 对比、6 个名词、`2×2` K-major 手算、DTCM 预算与 FAQ。
- [7.1 节：`tl.dot` 契约与 `DotToLinalg` 转换](01-dot-contract.md) `[已验证]`：`CoralOptions` 前端能力字段、`coral_min_dot_size` 与完整 `DotToLinalg.cpp`。
- [7.2 节：`coral.tile_mma` 目标计算方言与别名安全检查](02-coral-dialect.md) `[已验证]`：完整 `Coral.td` / `Coral.h` / **5 dtype `Coral.cpp`** 与 `-fno-rtti` 约束。
- [7.3 节：全 dtype Zvt 降级、Route B 18 指令与汇编微内核](03-zvt-lowering.md) `[已验证]`：完整 `MatrixDescriptor.h` / `LowerCoralTile.{h,cpp}` / **`CoralZvtIntrinsicsPass.cpp`（18/18）** / `coral_zvt_host.c` / `coral_zvt.S`。
- [7.4 节：Zvt 端到端验收与收尾缺口](04-zvt-acceptance.md) `[已验证]`：`CORAL_ENABLE_ZVT=1` 串联、`test_zvt_codegen_e2e.py` **5/5 PASS** 输出、`check_coral_dialect.py` 与 P2 缺口。

## 导航

- 上一章：[第 6 章：Triton 向量化与标准 RVV 1.0 三路线指令生成](../ch06-vector-rvv/README.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md)
