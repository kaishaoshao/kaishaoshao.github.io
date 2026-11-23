# LLVM HIP 支持 Vortex

更新日期为 2026-11-23（Asia/Shanghai）。

目标是一份普通 `.hip` 源码，用本项目的 `clang++ -mcpu=vortex` 编译成一个 WSL 下直接启动的程序。程序的 `main` 在 CPU 上执行，kernel 由 runtime 提交给 SimX。第 9 章验收这条自动路径。[编译和运行方式](tutorial.md#public-cli)

教程分四篇、12 章、38 节。先观察 HIP 前端和扩展指令，再完成设备执行、自动启动与已有程序移植。共享内存、原子和异步按程序需要选学。[全书目录](tutorial.md) · [第 1 章](chapters/01-hip-frontend/README.md)

## 查阅资料

| 资料 | 用途 |
|---|---|
| [构建与 T00 工程基线](build.md) | 准备 LLVM、Vortex SDK 和 SimX，记录工具与配置 |
| [架构与指令集](architecture.md) | CPU、ISA、SIMT、Clang 接入和实现边界 |
| [编译器与 SimX 接口](compiler-sim-contract.md) | 设备镜像、启动入口、参数和对象生命周期 |
| [工程计划与证据](plan.md) | 实施顺序、已有实验、验收矩阵和目标源码 |
| [66 项工程任务](tasks.md)与[记录模板](tasks.md#evidence-template) | T00～T10 的依赖、通过条件和证据记录 |
| [L01 输入](examples/l01/)与[观察脚本](examples/run_l01.py) | 宏、AST、调用诊断和设备 IR 的实验 |

## 更新方式

文档里的 `/home/kaikai/vortex-word` 对应本机 WSL 环境。换机器时调整路径，重新记录版本。实验日志、IR 和报告放在 WSL 的 artifacts 目录。

课程正文在 `chapters/` 中按现有编号更新。提交前用 `python3 examples/check_docs.py` 检查目录、链接和任务数据。[维护约定](AGENTS.md) · [返回 Codex 文档目录](../README.md)
