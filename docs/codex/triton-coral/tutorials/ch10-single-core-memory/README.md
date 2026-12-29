# 第 10 章：单核多级存储与显式 DMA（coral_mem）（实验篇 · 阶段 S7）

为 HBF、3D DRAM、共享 SRAM 与核私有 DTCM 建立区域权限和容量模型，从 mask/stride 推导合法 DMA 段，在 core0 验证完整搬入、计算、写回与故障恢复。

> **本章定位（实验性质）**：从本章起进入**自定义多级存储硬件实验篇（第 10–12 章）**——官方单核 CoralNPU（第 1–9 章）已完整收口；本章 `coral_mem` 方言与发射器**尚未合入 `compiler-1` 主线 `triton-coral`**。
>
> **可运行性**：宿主 DMA 模型与 `verify_all_standalone.py --host-only`（`ch10-dma-model`）已实跑通过（68 任务、2D 跨步、部分故障 `NC_DMA_ERROR` / `NC_STALE`）；TableGen 与 C++ 文件通过 `examples/ch11/check_dialects.py` 编译校验；G7 设备验收需要真实 DMA RTL/硬件。
>
> **代码索引**：11 个文件分类与实验目标路径见 **[examples/ch10/README.md](../../examples/ch10/README.md)**。

## 4 步有序分层数据流

```text
HBF (只读) ──[coral_mem.copy]──▶ 3D DRAM ──[coral_mem.copy, owner=0]──▶ core0 DTCM
                                                                          │
                                                                    [coral_rt.launch]
                                                                          ▼
3D DRAM ◀──[coral_rt.wait]── [coral_mem.copy, owner=0] ◀────────────── core0 计算
```

一键宿主验证：

```bash
python3 -B docs/codex/triton-coral/examples/ch10/check_dma_model.py
```

## 本章小节目录

- [10.1 节：定义存储区域、权限、owner 及容量](01-region-resource-model.md) `[宿主模型已验证 / 设备待落地]`：建模 HBF 只读、3D DRAM、共享 SRAM 与 DTCM 地址窗口及 `coral_mem` 方言。
- [10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](02-tile-dma-range.md) `[宿主模型已验证 / 设备待落地]`：将逻辑有效区间转换为满足对齐与边界约束的物理 DMA 拷贝段（`plan.py`）。
- [10.3 节：把 copy、launch、wait 和回写串成有序计划](03-dma-ordering-visibility.md) `[宿主模型已验证 / 设备待落地]`：用 `controller.c` 与 `EmitTieredDmaPlan.cpp` 串联搬入、核启动与结果写回。
- [10.4 节：先让一核完整搬入、计算并写回](04-single-core-tiered.md) `[宿主模型已验证 / 设备待落地]`：宿主执行器 `model.py` 与 G7 单核分层闭环验收。

## 导航

- 上一章（官方单核收官）：[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)
- 下一章：[第 11 章：共享 SRAM 上的多核调度（coral_rt）](../ch11-multicore-rt/README.md)
- 返回：[全书总目录](../../README.md)
