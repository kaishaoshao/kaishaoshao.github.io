# `examples/ch10/` 代码索引（实验篇 · 阶段 S7）

本章属于**自定义多级存储硬件实验篇（HBF / 3D DRAM / 共享 SRAM 显式 DMA）**，相关 MLIR 方言与发射器**尚未合入 `compiler-1` 主线 `triton-coral`**，按两类清晰区分：

## 一、`coral_mem` 方言与控制面设计件（实验目标路径）

| 文件 | 若合入 `triton-coral` 的建议路径 | 对应小节 | 作用 |
| :--- | :--- | :---: | :--- |
| [CoralMem.td](CoralMem.td) / [CoralMem.h](CoralMem.h) / [CoralMem.cpp](CoralMem.cpp) | `include/Dialect/CoralMem/` & `lib/Dialect/CoralMem/` | [10.1 节](../../tutorials/ch10-single-core-memory/01-region-resource-model.md) | `coral_mem` 方言（`copy` / `wait` / 区域权限与 owner 校验） |
| [boot_checks.h](boot_checks.h) | `backend/runtime/boot_checks.h`（实验扩展） | [10.1 节](../../tutorials/ch10-single-core-memory/01-region-resource-model.md) | 存储区域窗口与越界/重叠启动期预检头文件 |
| [controller.c](controller.c) | 实验控制器固件参考 | [10.3 节](../../tutorials/ch10-single-core-memory/03-dma-ordering-visibility.md) | 单核串行 `copy → launch → wait → writeback` C 控制器参考 |
| [EmitTieredDmaPlan.cpp](EmitTieredDmaPlan.cpp) | `lib/Conversion/TieredDma/EmitTieredDmaPlan.cpp`（建议） | [10.3 节](../../tutorials/ch10-single-core-memory/03-dma-ordering-visibility.md) | 逻辑 tile 计划 → `coral_mem` + `coral_rt` 控制面 IR 发射器 |

## 二、宿主 DMA 模型与模拟夹具（仅教程仓，已通过 `verify_all_standalone.py --host-only`）

| 文件 | 对应小节 | 说明 |
| :--- | :---: | :--- |
| [plan.py](plan.py) | [10.2 节](../../tutorials/ch10-single-core-memory/02-tile-dma-range.md) | 由 mask/stride 生成满足对齐约束的 DMA 搬运段（68 项任务） |
| [model.py](model.py) | [10.4 节](../../tutorials/ch10-single-core-memory/04-single-core-tiered.md) | 宿主对照执行器（含错误注入与 `NC_DMA_ERROR` / `NC_STALE` 检查） |
| [check_dma_model.py](check_dma_model.py) | 本章门禁 | 已纳入 `verify_all_standalone.py --host-only`（**PASS**） |
| [images.py](images.py) / [run.py](run.py) | [10.4 节](../../tutorials/ch10-single-core-memory/04-single-core-tiered.md) | 实验多镜像与 Coral ELF 打包模拟夹具 |
