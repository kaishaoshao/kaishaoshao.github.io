# LLVM HIP 支持 Vortex

更新日期为 2026-11-26（Asia/Shanghai）。

目标是在 **LLVM 23 的 `RISCV` 后端内**（`riscv64-unknown-elf` + `-mcpu=vortex` + `+xvortex`）构建一套能承载真实算子的原生 HIP 编译与运行时栈。全书按编译器子系统组织为 **四篇、10 章、32 节**，并配套覆盖全阶段的 [`examples/`](examples/) 代码库（双端 HIP 头文件、各章 `lit` `.ll`/`.mir`/`.s` 模板、`libhipvortex` CMake 骨架、LLVM/SimX 联动排错脚本与 七组算子压测套）。[全书目录](tutorial.md#全书目录)

> **当前真实状态**：两条公开命令**均执行失败**——`clang++ -mcpu=vortex` 报 `invalid target ID 'vortex'`（device job 被路由成 `amdgcn-amd-amdhsa`），`clang++ --offload-arch=vortex` 报 `unsupported HIP gpu architecture: vortex`。已有真实实验记录的是：L00～L01 的观察、L02 的 CPU/MC（`2cbb216a2`、`0d3d3fcd2`、`d558c7fd0`）、以及 L03.1 的单线程 `store42` 执行；L02 的 ISel 补齐项、L03.2～L03.3 与 L04～L09 均为基于本机 LLVM 23.1.4 与 Vortex 源码核对的**拟实现设计代码与配套工程骨架**，尚未合入 `dev/vortex`。

## 十章一览

| 章 | 编译器子系统与立意 | 配套代码 |
|---|---|---|
| [0 HIP、Vortex 目标机与 LLVM 23 开发背景](chapters/00-hardware-and-boot/README.md) | 对齐三块地基：HIP/Vortex 路线、`wctl_unit.cpp`/`vx_start.S`/`.vxbin` 硬件源码、LLVM 23 后端背景 | — |
| [1 Clang HIP 双端前端与 Host/Device IR 解剖](chapters/01-hip-frontend/README.md) | Sema 双向诊断、`CGCUDANV` Fatbin/`-fcuda-include-gpubinary` ABI、双端头文件 | `examples/l01/`、`examples/include/` |
| [2 LLVM RISCV Target 扩展与 MC 编解码全链路](chapters/02-riscv-target-and-mc/README.md) | `-mcpu=vortex`/`xvortex`/`vortex-hip-kernel`、CUSTOM0/1 全指令 MC、四层流水线与 ISA 矩阵 | `examples/l02/` |
| [3 Kernel ABI、自动 Wrapper Pass 与可执行镜像](chapters/03-kernel-abi-and-image/README.md) | 独立 ELF 闭环、完整 `RISCVVortexKEntryPass` 与参数描述符、`VXSYMTAB` 打包与 SDK 42/43 启动 | `examples/l03/` |
| [4 SIMT 编译器核心（上）：Uniformity 与 CFG 规整](chapters/04-simt-ir-and-cfg/README.md) | CTA CSR + LLVM 23 `ValueUniformity`、`StructurizeCFG` 前后 IR 解剖、共享 IPDOM 逆序 `DivergencePass` | `examples/l04/` |
| [5 SIMT 编译器核心（下）：SelectionDAG、MIR 与机器分支治理](chapters/05-simt-isel-and-mir/README.md) | `PseudoVXSplitBeq` (`@earlyclobber` & `PC+4`)、`Post-RA` 捆绑 Pass、非内联 `__device__`、浮点 Zicond 与 `VerifySIMTPass` | `examples/l05/` |
| [6 地址空间、LMEM 共享内存、屏障、原子、Warp 原语与数学库](chapters/06-memory-and-sync/README.md) | `addrspace(3)` LMEM、`vx_bar (0xCD0/0xCD2)`、A 扩展原子与 LL/SC 活锁、`VX_VOTE`/`VX_SHFL` 与裸机 `libm`/TFU | `examples/l06/` |
| [7 Clang Offload Driver、Fatbin 嵌入与原生 libhipvortex Runtime](chapters/07-driver-and-runtime/README.md) | `OffloadArch::VORTEX` + `Driver.cpp` + `VortexHIPToolChain` + 完整 `libhipvortex` 核心 C++ 实现 | `examples/l07/` |
| [8 编译器排错、SimX Trace 联动与 Vortex 性能剖析](chapters/08-debugging-and-profiling/README.md) | `-print-changed`/`-opt-bisect-limit`/MIR 截断/`llvm-reduce`、SimX `DEBUG=3` Trace 反汇编联动、MPM 性能剖析与 5 项优化 | `examples/l08/` |
| [9 全阶梯算子验证、CI 回归门禁与真实 HIP 应用移植](chapters/09-verification-and-porting/README.md) | 七组算子探针与破坏性负例、四层 CI 回归门禁、Gap 扫描与第三方 HIP 移植交付 | `examples/l09/` |

## 能力状态（八级阶梯）

只给“到哪一级”的判断；每条 ISA 指令/扩展的四层状态见 [L02.3 ISA 覆盖矩阵](chapters/02-riscv-target-and-mc/03-intrinsic-builtin-isel.md)，本节不重复。

| 级 | 能力 | 状态 | 依据 |
|---|---|---|---|
| 0 | 产物可加载 | **已验证** | 第 3 章的独立 ELF 与 SDK 启动都跑通过 |
| 1 | 单线程写内存 | **已验证** | 读回 42；期望 43 的负例退出 1 |
| 2 | 一维/二维 map | 未验证 | 第 4 章 CTA CSR 与坐标用例尚未执行 |
| 3 | 边界与任意控制流 | 未验证 | 第 4～5 章分歧与 MIR 治理尚未执行 |
| 4 | 块内协作 | 未验证 | 第 6 章 LMEM 与 `vx_bar` 尚未执行 |
| 5 | 数据复用 | 未验证 | 第 9 章 `T=4` 分块 SGEMM 尚未执行 |
| 6 | 竞争、Warp 与数学库 | 未验证 | 第 6/9 章 A-enabled 原子、scan、vote/shfl 与 libm 尚未执行 |
| 7 | 系统集成与剖析交付 | **未实现** | `clang++ -mcpu=vortex` / `--offload-arch=vortex` 当前失败 |

## 今日可跑 vs 需先实现（按章）

“可跑”指用本机工具链今天就能完成；其余章节的夹具是**规格**，要按章实现后才能验收。

| 章 | 今天可跑 | 需先实现 | 关键判据 |
|---|---|---|---|
| 0 | 全程只读源码 | — | 能画产物链、算指令编码 |
| 1 | `examples/run_l01.py` 七项观察；设备侧语法探针（L01.3 §四） | — | 七项 PASS、`device.ll` 有缺口结论 |
| 2 | `vx_tmc` 单条 MC | 其余 `VX_*` 定义与反汇编、ISel | 全指令夹具整段通过（当前停在第 13 行） |
| 3 | L03.1 独立 ELF（42→0、43→1） | L03.2/L03.3 的 `RISCVVortexKEntryPass` | 符号表出现 `__vx_kentry_*`、SDK 读回 42 |
| 4 | 读 IR 与硬件语义 | `RISCVVortexDivergencePass` | 未实现时 `llc` 会“假成功” |
| 5 | 读 MIR 与伪指令设计 | 融合 Pass + `expandMI` | `VX_SPLIT` 与 `BEQ` 物理紧邻 |
| 6 | 读 LMEM/屏障源码 | LMEM 降低 Pass、A-enabled 重建 | A 配置下 `readelf -A` 可见 |
| 7 | runtime 骨架可编译链接 | Driver 4 处改动、`USE_VORTEX_SDK=ON` | `ldd` 解析到 `libvortex.so` |
| 8 | 排错/Trace 脚本 | 依赖前面产物 | `-opt-bisect-limit` 能定位到 Pass |
| 9 | `run_suite.py --dry-run`；八个探针 host/device 双编译 | 依赖 Driver | device 编译全绿；`--mode compile --allow-missing-driver` 输出 7 个 SKIP |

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

**仍属计划**：完整 LLVM 重编与 SimX smoke 未重跑；L02 补齐项与 L04～L09 无执行证据；`libhipvortex` 仅提供独立骨架尚未合入安装布局。

## 查阅

| 资料 | 用途 |
|---|---|
| [构建准备](build.md) | LLVM、Vortex SDK 与 SimX 的构建与环境基线 |
| [全书目录](tutorial.md) | 四篇十章 32 节的阅读路径与排障表 |
| [维护约定](AGENTS.md) | 本主题的编辑规则 |

提交前用 `python3 examples/check_docs.py` 检查目录、链接、编号、导航与配套代码语法。[返回 Codex 文档目录](../README.md)
