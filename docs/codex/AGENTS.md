# Codex 文档维护约定

本文件适用于 `docs/codex/` 及其子目录。

## 按主题组织，原地更新

- 先阅读本目录的 `README.md`，定位已有主题。
- 同一主题持续更新现有文件。不要为每次修改新建带日期、`v2`、`v3`、`final` 等后缀的文档、任务表或备份目录。
- 使用 Git 提交和历史追踪变更。新增独立主题时才新增主题目录，并同步目录索引。

## Triton Coral 的固定文件

- `triton-coral/README.md`：唯一的全书总目录与运行入口，包含完成度快照、章节导航、第一次运行、阶段验收、设计理念和常见问题。
- `triton-coral/setup.md`：环境搭建与验收清单，记录工具链版本、固定提交、构建命令和常见故障。
- `triton-coral/tutorials/`：`ch00-triton-ir/` 前置知识与 `chNN-*/` 章节目录；每章一个 README，每节按“目标与约束 → 核心代码 → 原理说明 → 验证步骤”组织。
- `triton-coral/examples/`：可执行参考、ABI/协议实现、用例清单与文档校验器（`suite.py`、`stage_cases/`、`coverage_config.json`、`check_docs.py`、`test_suite.py`）。
- Triton Coral 不再维护 `plan.md`、`tutorial.md`、`plan.json`、`tasks.xlsx` 和 `examples/check_plan.py`：它们在 `4daf766` 已合并进 README 与 tutorials，不要重新引入或引用。

## LLVM Coral Zvt 的固定文件

- `llvm-coral-zvt/README.md`：主题首页，说明补丁基线、`-mcpu`/调度模型的边界、完成度快照与阅读路径。
- `llvm-coral-zvt/tutorial.md`：全书目录（含逐节状态标签）、每章产物、验收矩阵与最终命令。
- `llvm-coral-zvt/build.md`：构建、增量编译与全量回归命令；换机器只覆盖 `CORAL_ROOT`、`RISCV_TOOLCHAIN` 两个变量。
- `llvm-coral-zvt/chapters/`：第 0–7 章正文；每章一个 README（小节目录 + 前后章导航），节文件按 `NN-topic.md` 命名。
- `llvm-coral-zvt/examples/`：`check_docs.py` 自检、`verify_examples.sh` 一键验收、`zvt*.s` / `*.ll` / `*.mir` 输入样例与 `patches/` 参考补丁。

## 状态与证据

- 状态标签只使用四种：`[已验证]`、`[本地已验证]`、`[当前实施]`、`[待工程落地]`，含义见 `triton-coral/README.md` 与 `llvm-coral-zvt/tutorial.md` 顶部。
- 状态以总目录为准：`triton-coral/README.md` 的章节清单与 `llvm-coral-zvt/tutorial.md` 的全书目录。修改某节状态时，同步章 README 与总目录，避免漂移；小节正文不带状态标签。
- `[已验证]` 表示主线代码已按本节命令跑通并留下可复现产物；宿主编译、打包或 QEMU 验证也算，但正文必须写明未启动设备。
- `[本地已验证]` 表示只在本地工作区验证，尚未进入主线，或缺少可复现命令与产物。
- 阶段门禁（G2–G10）通过必须有设备或 RTL 证据，不能用宿主结果代替。
- 区分计划、静态检查、构建成功和真实执行通过。占位 ELF、手写固件结果、模型规划不得写成 Triton 生成代码已通过。
- 测试协议 2 按逻辑访存及数据版本检查依赖；ABI v3 的参考 codec 不代表固件已实现，真实六参数验收仍需设备证据。
- 当前路线中，首个 AOT 单核闭环不得新增 TTS、Linalg、RVV、DMA、多核调度或自定义方言作为必要前置。

## 写作约定

- 动手章节先列修改文件与插入点，再给代码、原理、增量编译命令和预期结果。
- 优先复用后端已有的 MLIR/LLVM 转换；新增源文件时说明它在正式构建中的职责。
- 每节的验证命令必须给出可观察的通过字符串，不能只写“应成功”。
- 能从源码生成的 IR 用 `examples/lit` 核对；非法 IR 和内部边界用 verifier fixture，ABI 与运行行为用断言核验。

## 修改与校验

- 修改正文后运行 `python3 -m unittest discover -s examples -p test_suite.py -q`。它包含链接与锚点检查、覆盖率配置一致性和主机自检。
- `llvm-coral-zvt` 改正文后运行 `cd docs/codex/llvm-coral-zvt && python3 examples/check_docs.py`；状态变更同时改 `tutorial.md` 与该章 README。
- 语法或用例变化时，同时核对 `examples/coverage_config.json` 与 `examples/suite.py` 的用例 ID；kernel 放在 `examples/kernels/`，各阶段数据、参考值和负例放在 `examples/stage_cases/`。
- 新增章节时同步总目录、章 README 的小节目录、上一章/下一章导航，以及 `examples/check_docs.py` 可解析的相对链接。
- 日期使用 `Asia/Shanghai`，并更新 `triton-coral/README.md` 顶部的“更新日期”。
- 修改前检查 Git 状态，仅提交本次相关变更；不夹带生成后的博客 HTML、带哈希的 CSS/JS、临时图片、缓存、调试日志或历史版本副本。
