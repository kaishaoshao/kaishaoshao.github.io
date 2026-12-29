# 第 7 章：单核矩阵语义与 Zvt 指令生成（阶段 S8）

> **本章定位**：本章**只聚焦一件事**——如何把 Triton 的 `tl.dot` / `linalg.matmul` 一步步编译为 **CoralNPU 真实的 Zvt 二维矩阵指令**（`msetmtype / msettn / vtzero / vtmms.tvv / vtfmm.tvv / vtmv.v.t / vtdiscard`）。
>
> *(注：默认单核仿真器 `coral-rvv-sim` 未开 `-DZVT_ON`、不解码 Zvt。无 Zvt 硬件时的 RVV `vfmacc.vf` 回退脚本位于 [examples/ch07/README.md](../../examples/ch07/README.md) 的「非 Zvt 代码」栏，仅在 [7.4 节](04-zvt-acceptance.md) 末尾简要备注，不干扰本章主线。)*

---

## 一、为什么不能靠 LLVM 自动生成 Zvt？

LLVM 24 的通用循环向量化器**不会**把普通三重循环变成 `vtmms.tvv` / `vtfmm.tvv` 外积矩阵指令。而且 CoralNPU 官方 `zvt.c` 对硬件状态时序要求极严：必须连续配置 `msetmtype → msettn`，**中间不能插 `vsetvli`**，且操作数必须先做 **K-major 打包**。

因此本章采用清晰的 **4 段式下降流水线（`CORAL_ENABLE_ZVT=1`，`compiler-1 @ a340cda660`）**：

```mermaid
flowchart TD
    A["Triton Python: tl.dot(a, b, acc)"] --> B["7.1 契约与转换: DotToLinalg.cpp
(linalg.matmul 16x32xi8 / 16x16xf16)"]
    B --> C["7.2 目标方言: Coral.td / Coral.cpp
(LinalgToCoralTilePass 别名校验 -> coral.tile_mma)"]
    C --> D["7.3 两阶段降级: LowerCoralTile.cpp
(func.call @coral_zvt_accumulate_i8)"]
    D --> E["7.3 打包与微内核: coral_zvt_host.c + coral_zvt.S
(K-major pack + 6 步 Zvt 状态机)"]
    E --> F["7.4 锁定 llvm-zvt 编译链接
(10,600 B RV32+Zvt ELF, 10 条操作码全对齐)"]
```

---

## 二、本章 3 层现状对照（诚实区分“已跑通”与“待收尾”）

| 层次 | 状态 | 说明 |
| :--- | :---: | :--- |
| **前端契约 + `coral.tile_mma` + Pass 串联** | `[已验证]` | `CORAL_ENABLE_ZVT=1` 已串入 `triton_coral.cc` 与 `backend/compiler.py`（`L07` **5/5 PASS**） |
| **真实 RV32+Zvt ELF 与 10 条机器码对齐** | `[已验证]` | `coral_zvt.S` + `llvm-zvt` 产出 **`10,600 B`** ELF，`CoralBackend` 端到端链接出 **`6,160 B`** ELF |
| **在线 Zvt RTL 执行与裸指针 ABI 收尾** | `[待工程落地]` | 仅剩 2 个 P2 缺口：① `addCoralStandardLLVM` 开启 `useBarePtrCallConv = true`；② 在线 Zvt 仿真需带 `--vme`/`-DZVT_ON` 的 `smoke_die_vme` |

---

## 本章小节目录（纯 Zvt 主线：5 篇线性结构）

- [7.0 节：从零理解 Zvt 矩阵扩展（最基础入门）](00-zvt-basics.md) `[已验证]`：标量/RVV/Zvt 对比、6 个必懂名词、2×2 K-major 打包手算、DTCM 预算与 6 大新手 FAQ。
- [7.1 节：`tl.dot` 契约与 `DotToLinalg` 转换](01-dot-contract.md) `[已验证]`：`CoralOptions` 前端能力字段、`coral_min_dot_size` 回调、Tile verifier 与完整 `DotToLinalg.cpp`。
- [7.2 节：`coral.tile_mma` 目标计算方言与别名安全检查](02-coral-dialect.md) `[已验证]`：为什么需要独立方言、根缓冲别名分析、完整 `Coral.td` / `Coral.h` / `Coral.cpp` 与 `-fno-rtti` CMake 约束。
- [7.3 节：两阶段 Zvt 降级、K-major 打包与汇编微内核](03-zvt-lowering.md) `[已验证]`：完整 `MatrixDescriptor.h` / `LowerCoralTile.{h,cpp}` / `coral_zvt_host.c` / `coral_zvt.S` 与 **6 步 Zvt 状态机逐行解析**。
- [7.4 节：Zvt 端到端验收与收尾缺口](04-zvt-acceptance.md) `[已验证]`：`CORAL_ENABLE_ZVT=1` 串联、`test_zvt_codegen_e2e.py` **5/5 PASS** 输出、`check_coral_dialect.py` 校验、2 个 P2 缺口与默认无 Zvt 模拟器备注。

> 代码文件索引（含纯 Zvt 主线、非 Zvt RVV 回退与早期原型分类）见 [examples/ch07/README.md](../../examples/ch07/README.md)。

## 导航

- 上一章：[第 6 章：Triton 向量化与标准 RVV 1.0 三路线指令生成](../ch06-vector-rvv/README.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回：[全书总目录](../../README.md)
