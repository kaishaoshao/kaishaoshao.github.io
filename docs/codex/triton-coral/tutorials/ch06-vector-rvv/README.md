# 第 6 章：向量归约、前缀扫描与 RVV 指令生成（阶段 S5）

围绕目标物理 VLEN 与动态 VL 建立向量化语义，实现 sum/max、并列 argmax 与整数前缀扫描，并将设备 RVV 指令证据纳入验收。

> **可运行性**：`examples/ch06/` 的 22 项 RVV 检查可直接运行；在 `VLEN=128` 下可直接用 `check_rvv_codegen.py` + Coral 单核 RTL（`coral-rvv-sim` 本身即支持 RVV 1.0 VLEN=128）验证，无需额外安装 QEMU 7.2。
>
> **本章定位**：设计规范 + 独立 C/RVV 参考原型：`examples/ch06/` 提供直接用 Clang 编译的 RVV 1.0 参考内核与 `RVVVectorizePipeline.cpp`，可在 Coral 单核 RTL（VLEN=128）或可选多 VLEN 仿真下验证；正式 MLIR→RVV lowering 随后端主线接入。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`start.S`（开启 `mstatus.VS`）、`compiler.py`（追加 `_zve32x_zvl128b`）与 `CoralReduceToRvvPass.cpp`（见 6.1–6.2）；
> - **仅供对照/独立验证的 `examples/ch06/`**：`collectives.c`（独立 C/RVV 归约与扫描叶函数参考）与 `check_rvv_codegen.py`（RVV 1.0 反汇编验证）。

## 本章小节目录

- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](01-vlen-vectorization.md) `[待工程落地]`：区分逻辑 `BLOCK`、物理 `VLEN`、`vl` 与逐 lane 掩码，验证 Vector IR lowering。
- [6.2 节：实现 sum/max、并列 argmax 与整数扫描](02-reduce-scan.md) `[待工程落地]`：实现连续一维 i32 归约、最左并列 argmax 与分段前缀扫描。
- [6.3 节：把设备指令证据纳入向量阶段的累计验收](03-rvv-instructions.md) `[待工程落地]`：在 128/256-bit VLEN 下核对反汇编与输出，并通过 G5 指令轨迹门禁。

## 导航

- 上一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
