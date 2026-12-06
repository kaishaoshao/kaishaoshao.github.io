# 第 7 章 Clang Offload Driver、Fatbin 嵌入与原生 libhipvortex Runtime

> 本章立意：**把前面六章所有手工命令（`-cc1`、`llc`、`ld`、`vxbin.py`、手写 host）彻底收口成一条普通用户命令**：
> `clang++ -mcpu=vortex vecadd.hip -o vecadd && ./vecadd`（以及标准等价写法 `--offload-arch=vortex`）。
> 本章给出两块完整工程代码：① Clang 23 的 `OffloadArch::VORTEX` + `Driver.cpp` + `VortexHIPToolChain`（巧用 Clang 内置的 `-fcuda-include-gpubinary` 实现零黑魔法嵌入）；② 薄封装在 `vortex2.h` 之上的原生 `libhipvortex` C++ 核心源码。

## 这一章解决什么问题

| 子系统 | 核心工程难题 | 本章交付 |
|---|---|---|
| Clang 23 Driver 路由 | 拦截 `--offload-arch=vortex` 与 `-mcpu=vortex`（并从 host 剥离），不再落入 `amdgcn-amd-amdhsa` | `OffloadArch` + `Driver.cpp` 三处精确补丁 + `VortexHIPToolChain` 骨架 + `lit` 驱动测试 |
| 镜像嵌入与 Fatbin | 如何把 `.vxbin` + `.vortex_kargs` 嵌进 host 可执行文件，做到空目录独立运行 | 直接喂给 host `-cc1 -fcuda-include-gpubinary`，由 `CGCUDANV` 自动生成 `.hip_fatbin` + `FatbinWrapper` |
| 原生 `libhipvortex` | 实现 `CGCUDANV` 发出的全部隐藏符号、`hipMalloc`/`Memcpy` 映射表、`void** args` 序列化与在途资源保活 | 可照着建项目的完整核心 C++ 实现源码 + 5 项内存/保活与串行 SimX 跨流负例 |

## 这一章不解决什么

不实现完整 ROCm/HIP 数百个接口，只覆盖真实算子与移植所需的最小闭环子集；拒绝 per-thread 默认流（`hipLaunchKernel_spt`）、不支持多翻译单元 RDC 设备链接与 managed memory。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 1 章的 `CGCUDANV` 7 个隐藏符号 ABI、第 3 章的 `KernelArgDesc` 参数描述符、第 6 章的 `static_lmem_bytes` 语义 | 完整 Clang 23 Driver 改动与 `-###` 全绿的 `hip-vortex-offload.hip` 测试 |
| 第 3 章的 `RISCVVortexKEntryPass` 与 `KernelArgDesc` | `libhipvortex` 核心 C++ 代码（内存映射、fatbin 注册、参数序列化、队列/事件保活） |
| — | `vecadd.hip` 空目录独立运行验收规范 |

## 本章目录

- [L07.1 Clang 23 Driver 路由：OffloadArch::VORTEX 与 VortexHIPToolChain](01-clang-driver-and-offload.md)
- [L07.2 原生 libhipvortex Runtime 完整核心实现：内存表、Fatbin 与参数序列化](02-native-hip-runtime-core.md)
- [L07.3 队列、Stream/Event 依赖、保活契约与一键编译目标验收](03-streams-events-and-lifetime.md)

## 开始前

> **当前真实状态**：两条命令**均失败**——`-mcpu=vortex` 报 `invalid target ID 'vortex'`，`--offload-arch=vortex` 报 `unsupported HIP gpu architecture: vortex`；`libhipvortex` 项目尚未创建。本章提供基于 Clang 23.1.4 与 `vortex2.h` 的完整拟实现代码，动手时建议**先实现并单测 `L07.2` 的 `libhipvortex`（用第 3 章已知的 `kernel.vxbin` 验收）**，再接通 `L07.1` 的 Driver 自动编排。

## 完成这一章

- **通过条件** `-###` 显示 host=x86_64（无 `-mcpu=vortex` 泄露）、device=`riscv64-unknown-elf` + `vortex` + `+xvortex`；只复制单个 `./vecadd` 到空目录并清掉 `VORTEX_DRIVER` / `LD_LIBRARY_PATH` 后打印 `PASS` 退出 0；越界拷贝、在途释放、跨流事件负例全过。
- **交付产物** Driver 补丁与 lit 测试、`libhipvortex` 核心库源码、空目录复现记录。

---

[上一章](../06-memory-and-sync/README.md) · [全书目录](../../tutorial.md) · [下一章](../08-debugging-and-profiling/README.md)
