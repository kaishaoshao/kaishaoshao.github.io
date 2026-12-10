# Codex 文档目录

文档按主题放在固定目录中。后续修改直接更新原文件，版本和修改记录通过 Git 历史查看。

| 主题 | 入口 |
| --- | --- |
| Triton 支持 Coral | [教程首页与总目录](triton-coral/README.md) · [环境搭建](triton-coral/setup.md) · [第 0 章前置知识](triton-coral/tutorials/ch00-triton-ir/README.md) |
| LLVM HIP 支持 Vortex | [教程目录](llvm-hip-vortex/tutorial.md) · [主题首页](llvm-hip-vortex/README.md) |
| LLVM Coral Zvt | [教程目录](llvm-coral-zvt/tutorial.md) · [主题首页](llvm-coral-zvt/README.md) |

Triton Coral 从已搭建的后端骨架开始。第一次使用先按[环境搭建与验收清单](triton-coral/setup.md)准备三个仓库与 LLVM 24 工具链，再打开[教程入口](triton-coral/README.md#第一次运行)跑第一条命令；前置知识地图见[第 0 章](triton-coral/tutorials/ch00-triton-ir/README.md)，接着按[标量单核闭环](triton-coral/tutorials/ch02-scalar-single-core/01-empty-kernel-pass.md)完成首个真实 AOT。各阶段都有代表用例、观察点和验收信号，完成度见教程首页顶部的快照。回看 CMake、nanobind 与 Python 注册时读[骨架课](triton-coral/tutorials/ch01-skeleton/01-toolchain-discovery.md)。

LLVM HIP/Vortex 按四篇、10 章、32 节展开，并配套覆盖全阶段的 `examples/` 源码与回归工具库，以 LLVM 23 `RISCV` 后端子系统为主轴：从 HIP/Vortex 与 LLVM 23 背景起步，解剖 Clang 双端前端与 `CGCUDANV` Fatbin ABI，接入 `-mcpu=vortex`/`xvortex` 与 MC/ISel，打通独立 ELF、`RISCVVortexKEntryPass` 与 SDK 闭环，深挖 SIMT IR/SelectionDAG/MIR、LMEM/屏障/原子/Warp 原语与裸机数学库、Clang Offload Driver 与原生 `libhipvortex` runtime，再配合 LLVM/SimX 联动排错、MPM 性能剖析、七组算子探针与第三方 HIP 移植收口。[全书目录](llvm-hip-vortex/tutorial.md) · [第 0 章背景](llvm-hip-vortex/chapters/00-hardware-and-boot/README.md)

LLVM Coral Zvt 按 8 章 25 节展开，并配套 `build.md`、一键验证脚本 `examples/verify_examples.sh` 与参考补丁 `examples/patches/`：从 `llvm-project-0001-add-zvt-support.patch` 与贯穿全书的 INT8 Tiled GEMM 微核起步，剖析 4 份 TableGen `.inc` 生成代码与 `vtmv.v.t` GVN 静默错编漏洞，落地 `-mcpu=coral-rv32` 与 Clang Driver/ELF 属性链路，深挖 Clang Builtins、SelectionDAG 可伸缩向量合法化与可分配 Tile 寄存器架构，手写跨基本块 `RISCVZvtHazardVerifier` Pass 与 `ScheduleDAGMutation`，构建覆盖 RV32IMF + Zve32x + Zvt 的 LLVM 24 调度模型与双缓冲甘特图协同实验，最终以全量 lit 回归与 `triton-coral` 契约收口。[全书目录](llvm-coral-zvt/tutorial.md) · [构建指南](llvm-coral-zvt/build.md) · [第 0 章](llvm-coral-zvt/chapters/00-background/README.md)

## 更新方式

1. 在已有主题目录修改文档，不新建按日期或版本号命名的副本。
2. Triton Coral 修改章节、目录或覆盖配置时，同步 `README.md`、`setup.md`、`tutorials/` 与 `examples/coverage_config.json`，并运行 `examples/test_suite.py` 自检；LLVM HIP/Vortex 同步其 `tutorial.md`、`README.md`、`build.md` 与 `chapters/`，并用 `examples/check_docs.py` 自检；LLVM Coral Zvt 同步其 `tutorial.md`、`README.md`、`build.md` 与 `chapters/`（逐节状态同时写入 `tutorial.md` 与章 README），并运行 `llvm-coral-zvt/examples/check_docs.py` 自检。
3. 各主题保留既有任务 ID、进度和验收证据；Triton Coral 单核覆盖配置以 `examples/coverage_config.json` 为准。
4. 检查相对链接及数据一致性，再提交到 Git。

具体协作规则见 [AGENTS.md](AGENTS.md)。
