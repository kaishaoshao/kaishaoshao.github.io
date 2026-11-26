# 第 3 章 Kernel ABI、自动 Wrapper Pass 与可执行镜像

> 本章立意：**从 `.o` 到可加载、可启动的 `.vxbin`，核心是把跨地址空间的参数 ABI 与入口契约工程化**。先用手写 `_start`（`check_store42.S`）与手写 `kernel_wrapper.cpp` 跑通第 0～1 级能力阶梯（2026-11-19/20/23 已在 SimX 实测通过），再把手工 wrapper 彻底升级为自动化 LLVM ModulePass——`RISCVVortexKEntryPass`，连同二进制参数描述符表一并钉死，为第 7 章一键编译做好直接交付。

## 这一章解决什么问题

| 阶段 | 核心问题 | 实测 vs 拟实现 |
|---|---|---|
| 独立 ELF | 不经过 SDK，新 LLVM 生成的 `store42.o` 能否在 SimX 上跑通 42/43 双镜像？ | **已实测通过**（[`examples/l03/`](../../examples/l03/)） |
| 参数区与自动 Wrapper | 如何用 `RISCVVortexKEntryPass` 自动解包任意签名 kernel 并导出 `__vx_kentry_*` 与参数描述符？ | 手写 wrapper **已实测**；自动 Pass 为**拟实现代码** |
| 链接与多 Kernel 打包 | 如何通过 `link64.ld`、`vxbin.py` 生成带 `VXSYMTAB` 的 `.vxbin` 并用 SDK 启动？ | 单 kernel **已实测**；多 kernel 同机制扩展 |

## 这一章不解决什么

不做多线程坐标与分歧（第 4、5 章），不做原生 HIP runtime 与自动 Driver 编排（第 7 章）。本章启动端复用参考 SDK 的 `vx_start.S.2.o`、`link64.ld`、`libvortex2` 与手写 `host_store42.cpp`。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 2 章生成的 `store42.o` | 独立 ELF 期望 42 退出 0、期望 43 退出 1 的实测闭环 |
| 可运行的 `simx` 与 Vortex SDK（[build.md](../../build.md)） | 完整 `RISCVVortexKEntryPass.cpp` 与参数描述符二进制契约 |
| — | 经 SDK 启动读回 42/43 且 SHA-256 不同的双 `.vxbin` 证据 |

## 本章目录

- [L03.1 独立 ELF 执行、check_store42.S 解剖与故障定位](01-standalone-elf.md)
- [L03.2 参数区 ABI、自动 Wrapper Pass（RISCVVortexKEntryPass）与参数描述符](02-kentry-wrapper-and-abi.md)
- [L03.3 链接布局、多 Kernel VXSYMTAB 打包与 SDK 启动验证](03-link-vxbin-and-sdk.md)

## 开始前

本章所有可运行夹具均已自包含放在 [`examples/l03/`](../../examples/l03/)（`store42.hip`、`check_store42.S`、`kernel_wrapper.cpp`、`host_store42.cpp`、`build-00.sh`、`run-sim.sh`），可直接复制到临时目录复现。

## 完成这一章

- **通过条件** 独立 ELF 42/43 退出码为 0/1；SDK 启动 42/43 读回与 SHA-256 对照通过；理解并能照着写出 `RISCVVortexKEntryPass` 的 IR 变换前后对照与 `lit` 测试。
- **交付产物** 双 ELF 的 `readelf`/`objdump` 摘录、`kernel.vxbin` 打包报告与 42/43 重编日志、`RISCVVortexKEntryPass` 设计与 `lit` 用例。

---

[上一章](../02-riscv-target-and-mc/README.md) · [全书目录](../../tutorial.md) · [下一章](../04-simt-ir-and-cfg/README.md)
