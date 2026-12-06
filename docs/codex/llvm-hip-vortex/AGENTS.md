# LLVM HIP/Vortex 文档维护约定

适用范围：本目录及其子目录。

- 文档主线：LLVM 23 的 RISCV Target 内做 `vortex` CPU/subtarget 与 `xvortex` 扩展，接 SIMT/kernel ABI、Clang HIP Offload Driver 与独立 runtime，初版 RV64，以 SimX 验收。公开 CLI 设计为底层支持 `--offload-arch=vortex`，同时支持 `-mcpu=vortex` 作为单源 HIP 快捷入口（见 `tutorial.md` 的“最终使用方式”）；**这两条命令当前均失败**，文档必须写成目标而非现状。
- 目录只保留四类东西：`tutorial.md`（目录）、`README.md`（首页与已核对事实）、`build.md`（环境与构建）、`chapters/`（正文），外加 `examples/`（静态校验与可复现夹具）。不再设 `plan.md`/`tasks.md`/`design.md`/`architecture.md` 之类的旁支页面；设计决策写进对应章节，证据写进 README 的事实表。
- **编号只有一个体系：章号 = 目录号 = 阶段号（L00～L09）**。每个目录恰好一个 `README.md` 作章首页；小节一个文件，前缀 `NN-` 与章内序号一致；小课编号 `Lxx.y` 的 `xx` 必须等于章号，`y` 章内从 1 连续。
- 小节 H1 必须逐字等于全书目录条目；页脚为“上一节 / 本章目录 / 下一节”且指向真实邻居（最后一章章首页为“上一章 / 全书目录”）；`examples/check_docs.py` 会强制这些约束，并同时拦截退役文档引用、重复小节标题与越界 `Lxx.y` 引用。
- **一章一类能力，不是一个例子。** 章首页写清：本章立意、解决什么、不解决什么、输入与产物、通过条件。禁止把一章写成“某个算子跑通了”。
- 能力阶梯八级固定：产物可加载 → 单线程写内存 → 一维 map → 边界控制流 → 块内协作 → 数据复用 → 竞争与依赖 → 系统集成。任何“完成了”的声称要指出第几级、证据是什么。
- **“支持一条指令”必须按四层结算**：设备能执行、SDK 有包装、汇编器认识、编译器能生成。`.insn` 能发编码不算任何一层。覆盖矩阵使用统一状态：`支持`（四层全通）/ `部分`（注明缺哪层）/ `未做`（范围内待实现），明确划出范围外的条目另标 `不支持`（不写“基本支持”）。
- 每节要有原理、取舍与反例，不写成步骤清单或任务卡；涉及编译器实现的章节要写清 LLVM/Clang 修改文件、Pass 插入点与 IR/MIR 变换契约；验收项写成可判定的条件而不是“检查一下”。
- 区分参考 LLVM 20/chipStar 路径、新 LLVM 23 生成的设备代码、复用的设备库；区分 CPU 识别、MC/IR、镜像合法与 SimX 执行正确。
- 记录 host/device 目标隔离、mcpu/march/feature/ABI、实际硬件配置、O0/O2 与结果依据；不以 SimX 时间推断真实硬件性能。
- 日期用 Asia/Shanghai；历史环境验证保留原日期，不能改写成当天重新验证。
- 用户希望学习实现，文档更新不自动授权实现编译器/runtime。示意命令与拟新增接口要标明尚未实现，计划不能写成测试通过。
- 明示参考 `common.mk` 的 `rv64imafd` 含 A、而默认 `VX_config.toml` 关闭 A/C；不要把“demo 跑通”写成“A 已验证”。
- 探针与夹具必须 host/device 双侧可编：宿主头、`HIP_CHECK`、`main` 用 `#ifndef __HIP_DEVICE_COMPILE__` 隔开，device 侧配 `examples/include/vortex-device-cxx`；`examples/l09/run_suite.py --allow-missing-driver` 在 Driver 未接通时输出 SKIP 而非 FAIL。
- `examples/l01` 的夹具与 `run_l01.py` 仅验证前端观察；`examples/l03` 的夹具用于第 3 章的独立 ELF 与 SDK 启动复现；`check_docs.py` 仅做静态文档与语法检查，不执行编译器构建或 GPU。
- 单一事实源：环境与版本归 `build.md`，能力阶梯归第 0 章，ISA 覆盖归第 2 章（`L02.3`），证据归 `README.md` 的“已核对的事实”，源码级实现设计与教学归 `chapters/`。
