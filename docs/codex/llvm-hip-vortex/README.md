# LLVM HIP 支持 Vortex

更新日期为 2026-11-26（Asia/Shanghai）。

目标是在 **LLVM 23 的 `RISCV` 后端内**（`riscv64-unknown-elf` + `-mcpu=vortex` + `+xvortex`）构建一套能承载真实算子的原生 HIP 编译与运行时栈。全书按编译器子系统重整为 **四篇、9 章、28 节**，从 HIP/Vortex/LLVM 23 开发背景与硬件源码剖析起步，逐层深挖前端、MC/ISel、Kernel ABI、SIMT IR/SelectionDAG/MIR、LMEM/屏障/原子、Clang Offload Driver 与原生 `libhipvortex`，最后以八级能力阶梯压测套件与 SDK 移植验收。[全书目录](tutorial.md#全书目录)

> **当前真实状态**：公开命令 `clang++ -mcpu=vortex vecadd.hip -o vecadd` 与 `clang++ --offload-arch=vortex vecadd.hip -o vecadd` **目前均执行失败**（报 `invalid target ID 'vortex'`，device job 被路由成 `amdgcn-amd-amdhsa`）。L00～L03 的观察、MC 与单线程 `store42` 执行已有真实实验记录；L02 补齐项与 L04～L08 均为基于本机 LLVM 23.1.4 与 Vortex 源码核对的**拟实现设计代码**，尚未合入 `dev/vortex`。

## 九章一览

| 章 | 编译器子系统与立意 |
|---|---|
| [0 HIP、Vortex 目标机与 LLVM 23 开发背景](chapters/00-hardware-and-boot/README.md) | 对齐三块地基：HIP/Vortex 路线、`wctl_unit.cpp`/`vx_start.S`/`.vxbin` 硬件源码、LLVM 23 后端开发背景 |
| [1 Clang HIP 双端前端与 Host/Device IR 解剖](chapters/01-hip-frontend/README.md) | Sema 双向诊断、`CGCUDANV` Fatbin/`-fcuda-include-gpubinary` ABI、双端头文件 |
| [2 LLVM RISCV Target 扩展与 MC 编解码全链路](chapters/02-riscv-target-and-mc/README.md) | `-mcpu=vortex`/`xvortex`/`vortex-hip-kernel`、CUSTOM0/1 全指令 MC、四层流水线与 ISA 覆盖矩阵 |
| [3 Kernel ABI、自动 Wrapper Pass 与可执行镜像](chapters/03-kernel-abi-and-image/README.md) | 独立 ELF 闭环、完整 `RISCVVortexKEntryPass` 与参数描述符、`VXSYMTAB` 打包与 SDK 42/43 启动 |
| [4 SIMT 编译器核心（上）：Uniformity 与 CFG 规整](chapters/04-simt-ir-and-cfg/README.md) | CTA CSR + LLVM 23 `ValueUniformity`、`StructurizeCFG` 前后 IR 解剖、共享 IPDOM 逆序 `DivergencePass` |
| [5 SIMT 编译器核心（下）：SelectionDAG、MIR 与机器分支治理](chapters/05-simt-isel-and-mir/README.md) | `PseudoVXSplitBeq` (`@earlyclobber` & `PC+4`)、`token` RA 与非内联 `__device__`、浮点 `select` Zicond 与 `VerifySIMTPass` |
| [6 地址空间、LMEM 共享内存、屏障与原子](chapters/06-memory-and-sync/README.md) | `addrspace(3)` → `0xCDF` LMEM 降低、`vx_bar (0xCD0/0xCD2)` 三层语义与防重排、A 扩展原子双轨 |
| [7 Clang Offload Driver、Fatbin 嵌入与原生 libhipvortex Runtime](chapters/07-driver-and-runtime/README.md) | `OffloadArch::VORTEX` + `Driver.cpp` + `VortexHIPToolChain` + 完整 `libhipvortex` 核心 C++ 实现 |
| [8 八级能力阶梯压测、全链路取证与移植交付](chapters/08-verification-and-porting/README.md) | 用六组真实算子探针拷打编译器、SimX 度量与 O0/O2 回归、移植 SDK 程序与诚实交付矩阵 |

## 能力状态（八级阶梯）

只给“到哪一级”的判断；每条 ISA 指令/扩展的四层状态见 [L02.3 ISA 覆盖矩阵](chapters/02-riscv-target-and-mc/03-intrinsic-builtin-isel.md)，本节不重复。

| 级 | 能力 | 状态 | 依据 |
|---|---|---|---|
| 0 | 产物可加载 | **已验证** | 第 3 章的独立 ELF 与 SDK 启动都跑通过 |
| 1 | 单线程写内存 | **已验证** | 读回 42；期望 43 的负例退出 1 |
| 2 | 一维/二维 map | 未验证 | 第 4 章 CTA CSR 与坐标用例尚未执行 |
| 3 | 边界与任意控制流 | 未验证 | 第 4～5 章分歧与 MIR 治理尚未执行 |
| 4 | 块内协作 | 未验证 | 第 6 章 LMEM 与 `vx_bar` 尚未执行 |
| 5 | 数据复用 | 未验证 | 第 8 章 `T=4` 分块 SGEMM 尚未执行 |
| 6 | 竞争与依赖 | 未验证 | 第 6/8 章 A-enabled 原子与 scan 尚未执行 |
| 7 | 系统集成 | **未实现** | `clang++ -mcpu=vortex` / `--offload-arch=vortex` 当前失败 |

## 已核对的事实（保留原始日期与提交）

| 日期 | 事实 |
|---|---|
| 2026-11-18 | 参考 Clang 20.1.8 六项前端观察：合法退出 0、两个非法调用退出 1；device IR 见 `store i32 42`；launch AST 见 `CUDAKernelCallExpr` |
| 2026-11-18 | 四条自定义指令编码（`vx_tmc`/`vx_split`/`vx_join`/`vx_bar`）用参考 `llvm-mc` 核对 |
| 2026-11-19 | 源码 HEAD `c447d813`；Clang 23.1.4 可用，`--version` 内嵌基线 `7a941dfb`；四目标可查询 |
| 2026-11-19 | 标准夹具七项前端观察通过；`generic-rv64` 生成含 `store42` 的 ELF64 `ET_REL` |
| 2026-11-19 | 直接 ELF：期望 42 退出 0、期望 43 退出 1 |
| 2026-11-20 | 提交 `2cbb216a2`（CPU/xvortex）、`0d3d3fcd2`（TMC）、`d558c7fd0`（kernel marker）、`ebb09fb51`（SDK 示例） |
| 2026-11-20 | SDK 从独立目录重建后读回 42 |
| 2026-11-23 | `clang++ -### -mcpu=vortex` 退出 1，报 `invalid target ID 'vortex'` |
| 2026-11-23 | TMC 四类 MC 检查通过；42/43 双镜像 SHA-256 不同，O0/O2 均可读回 |

**仍属计划**：完整 LLVM 重编与 SimX smoke 未重跑；L02 补齐项与 L04～L08 无执行证据；`libhipvortex` 项目未创建。

## 查阅

| 资料 | 用途 |
|---|---|
| [构建准备](build.md) | LLVM、Vortex SDK 与 SimX 的构建与环境基线 |
| [全书目录](tutorial.md) | 四篇九章 28 节的阅读路径与排障表 |
| [维护约定](AGENTS.md) | 本主题的编辑规则 |

提交前用 `python3 examples/check_docs.py` 检查目录、链接、编号与导航。[返回 Codex 文档目录](../README.md)
