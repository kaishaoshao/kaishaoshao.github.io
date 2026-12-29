# `examples/ch09/` 代码索引

第 9 章专属基准在本目录，4 个工业级 MLIR 优化 Pass 与代价模型为避免破坏 `check_optimizations.py` 与 `verify_all_standalone.py`，仍保留在 `examples/ch08/`，本表做统一 1:1 导航：

| 教程文件 | `triton-coral/third_party/coral/` 真实位置 | 对应小节 | 作用 |
| :--- | :--- | :---: | :--- |
| [rvv_vec_acc_bench.c](rvv_vec_acc_bench.c) | 仅教程仓基准（已跑 `coral-rvv-sim` RTL） | [9.2 节](../../tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) | `N=1024, VLEN=128` `m1 → m2 → m4` 归约基准（`4410 → 963 → 583` cycles） |
| [check_ch09_rvv.py](check_ch09_rvv.py) | 仅教程仓 LLVM 24 汇编校验脚本 | [9.2 节](../../tutorials/ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) | 锁定 LLVM 24 编译 `rvv_vec_acc_bench.c` 并校验动态指令数与 `vredsum` 次数 |
| [../ch08/passes/CoralLoopPtrCarryPass.cpp](../ch08/passes/CoralLoopPtrCarryPass.cpp) | `lib/Transforms/CoralOpt/CoralLoopPtrCarryPass.cpp` | [9.1 节](../../tutorials/ch09-industrial-opt-patterns/01-production-pipeline-and-loop-opt.md) | FlagTree 风格循环指针规范化与中端避坑 Pass |
| [../ch08/passes/CoralAscendOptPasses.cpp](../ch08/passes/CoralAscendOptPasses.cpp) | `lib/Transforms/CoralOpt/CoralAscendOptPasses.cpp` | [9.3 节](../../tutorials/ch09-industrial-opt-patterns/03-npu-dtcm-blockify-multibuffer.md) | `SinkI1Producers` / `AutoBlockify` / `AllocMultiCache` 三个工业 Pass |
| [../ch08/passes/CoralOptPasses.h](../ch08/passes/CoralOptPasses.h) | `include/Transforms/CoralOpt/CoralOptPasses.h` | [8.5 节](../../tutorials/ch08-single-core-coverage/05-single-core-optimizations.md) / [9.3 节](../../tutorials/ch09-industrial-opt-patterns/03-npu-dtcm-blockify-multibuffer.md) | 全书 12 个 `CoralOpt` Pass 统一声明与注册头文件 |
| [../ch08/coral_costmodel.py](../ch08/coral_costmodel.py) | 仅教程仓静态模型原型 | [9.4 节](../../tutorials/ch09-industrial-opt-patterns/04-roofline-costmodel-and-escape-hatch.md) | 32 KiB DTCM / Roofline 自动调优剪枝模型（10→2 配置） |
