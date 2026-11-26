# 《Triton Coral 后端开发实战：从编译器骨架到硬件执行》

更新日期：2026-11-26（Asia/Shanghai）。

这套教程从 Triton 插件骨架出发，为开源 RISC-V Coral NPU 实现编译后端和运行时。先让生成的 RV32 ELF 在 core0 上执行，再逐步接入 RVV、Zvt、多级存储和多核调度。各项指令能力以所选 RTL 和 SDK 配置为准。

全书采用**“大课（章节）包含小课（小节）”**的书籍化结构，包含 **第 0 章前置知识（6 节）** 与 **11 章、49 节实施课**（其中 `plan.json` / `tasks.xlsx` 跟踪 44 项核心任务与 46 个检查点，第 8 章另扩展 8.3–8.5 三节官方工作负载实战）。

---

现在先完成 [第 1、2 章](tutorials/README.md#本轮开发入口)，用 Triton 源码生成 ELF，在 core0 上执行并读回。在本地开发环境先核对 [1.3](tutorials/ch01-skeleton/03-frontend-options.md)，再做 [2.1](tutorials/ch02-scalar-single-core/01-empty-kernel-pass.md)。[实测基线](plan.md#实测基线) 记录各仓库的已有结果。

阅读编译器资料可从 [方言选型与学习路线](#方言选型与学习路线) 按章节进入。

> **阶段编号与工程定位说明**：
> - 目录中的状态标签（`[已验证]` / `[本地已验证]` / `[当前实施]` / `[待工程落地]`）表示 `triton-coral` 后端工程主线的落地进度。
> - 为优先完成单核全量语义验收，第 7–10 章调整了推进顺序，同时保留与 `plan.json` / `run_stage.py --stage` 一致的原阶段号：`第 7 章 = S8`、`第 8 章 = S9`、`第 9 章 = S7`、`第 10 章 = S6`、`第 11 章 = S10`。
> - `examples/ch04`–`ch09` 中的独立参考脚本用于提前验证 ABI、数值、指令与 DMA 计划，不能替代正式主线 MLIR 流水线与设备门禁。

## 全书目录导航

先从 core0 的 AOT、标准 JIT 和逻辑 Grid 做起。第 7 章完成单核矩阵，第 8 章用覆盖表验收整条单核语法路径。随后依次验证单核多级存储、共享 SRAM 多核及多核分层。

### [第 0 章：前置知识全景与学习路线](tutorials/ch00-triton-ir/README.md)（导读与基础）
- [0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](tutorials/ch00-triton-ir/01-triton-ir-basics.md)：分清 constexpr 与运行时参数、逻辑 Grid、mask/other，掌握 TTIR 与 Pass 转储调试。
- [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](tutorials/ch00-triton-ir/02-mlir-tablegen-and-passes.md)：掌握 Dialect/Op/Region、Passes.td、Dialect Conversion、`nanobind` 与插件发现链。
- [0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](tutorials/ch00-triton-ir/03-structured-ir-linalg-bufferization.md)：理解 `tts` 指针状态、`scf.for` `iter_args`、`linalg.generic`、One-Shot Bufferize 与 RV32 `index-bitwidth=32`。
- [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](tutorials/ch00-triton-ir/04-riscv-rv32-abi-elf.md)：掌握 RV32IMF/ILP32 调用约定、`_start`/浮点状态、ABI v2/v3 帧、`fence`、`FILL` 字节序与 ELF 装载。
- [0.5 节：RVV 1.0 向量扩展、Zvt 矩阵扩展与数值语义基础](tutorials/ch00-triton-ir/05-rvv-zvt-and-numerics.md)：掌握 VLA `VLEN`/`vl`、RVV 归约与扫描、Zvt 状态切换避坑、FP32/FP16 位模式与 Philox RNG。
- [0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](tutorials/ch00-triton-ir/06-coral-memory-dma-multicore.md)：理解 PicoRV32 双视角地址窗、四级存储权限、显式 DMA 依赖链、有界队列与跨核双缓冲重叠。

### [第 1 章：验证 Triton 后端发现与 C++ 插件骨架](tutorials/ch01-skeleton/README.md)（阶段 S0）
- [1.1 节：确认工具链、后端发现与 C++ 扩展](tutorials/ch01-skeleton/01-toolchain-discovery.md) `[已验证]`：按八步复现后端骨架，包含完整源码、CMake 与 Python 注册链、缓存实测和排错。
- [1.2 节：约定 RV32 v2 参数与地址约定](tutorials/ch01-skeleton/02-abi-contract.md) `[已验证]`：沿实际固件调用核对 v2 参数帧，用 RV32 对象和宿主打包器逐字节对照。
- [1.3 节：补齐 CoralOptions 正式选项与 TTIR 生成](tutorials/ch01-skeleton/03-frontend-options.md) `[本地已验证]`：让拷贝和加法通过正式 CoralOptions，并拒绝未知目标。

### [第 2 章：标量语法降级与单核 AOT 执行闭环](tutorials/ch02-scalar-single-core/README.md)（阶段 S1）
- [2.1 节：空 Kernel LLVM 降级 Pass 与流水线接入](tutorials/ch02-scalar-single-core/01-empty-kernel-pass.md) `[当前实施]`：在 make_llir 转换函数签名、指针和空返回，导出 RV32 LLVM IR。
- [2.2 节：标量访存：无掩码 i32 load/store 转换](tutorials/ch02-scalar-single-core/02-scalar-load-store.md) `[待工程落地]`：将无掩码 i32 拷贝降为 LLVM 访存。
- [2.3 节：标量算术：constexpr 常量与整数加法](tutorials/ch02-scalar-single-core/03-scalar-arithmetic.md) `[待工程落地]`：接入 constexpr 常量和 i32 加法，沿用第一批的 LLVM IR 导出。
- [2.4 节：运行时入口包装与 ABI v2 绑定](tutorials/ch02-scalar-single-core/04-runtime-wrapper.md) `[待工程落地]`：让入口按 v2 解析参数、调用 kernel 并发布完成。
- [2.5 节：生成可检查的静态 RV32 ELF](tutorials/ch02-scalar-single-core/05-static-elf.md) `[待工程落地]`：用锁定 SDK 静态链接 `_start`、`entry.c` 与 kernel，生成可检查的 RV32 ELF。
- [2.6 节：从加载段打包 AOT 镜像与装载清单](tutorials/ch02-scalar-single-core/06-aot-packager.md) `[待工程落地]`：解析 ELF LOAD 段并打包为设备可装载的 AOT 镜像与清单。
- [2.7 节：启动 core0 并关联每次加载与完成](tutorials/ch02-scalar-single-core/07-core0-execution.md) `[待工程落地]`：由控制端装载镜像、写入参数帧、启动 core0 并核对完成字与读回。
- [2.8 节：完成第一份真实单核闭环报告](tutorials/ch02-scalar-single-core/08-scalar-report.md) `[待工程落地]`：汇总 O0/O2 五项 S1 AOT 用例的完整追溯证据与闭环报告。

### [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](tutorials/ch03-block-mask/README.md)（阶段 S2）
- [3.0 节：在 core0 接通运行时参数与逻辑坐标](tutorials/ch03-block-mask/00-abi-v2-program-context.md) `[待工程落地]`：按形参顺序生成 v2 入口并追加隐藏 context 参数读取逻辑坐标。
- [3.1 节：将规则 block、算术与选择降低成有界循环](tutorials/ch03-block-mask/01-vector-add-loop.md) `[待工程落地]`：将一维规则 block 运算与选择转换为 `scf.for` 循环。
- [3.2 节：只访问有效 lane，并正确实现显式 other](tutorials/ch03-block-mask/02-mask-guard.md) `[待工程落地]`：用 `scf.if` 保护访存，确保屏蔽 lane 不触发越界读并正确返回 `other`。
- [3.3 节：让 core0 顺序执行一至三维逻辑 Grid](tutorials/ch03-block-mask/03-sequential-multi-program.md) `[待工程落地]`：在控制端循环更新 `program_id` 并顺序驱动一至三维逻辑 Grid。
- [3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界](tutorials/ch03-block-mask/04-block-boundary.md) `[待工程落地]`：回归空长度、尾块、精确原地别名与非法边界，完成 G2 分层验证。

### [第 4 章：JIT 运行时与动态特化](tutorials/ch04-jit-runtime/README.md)（阶段 S3）
- [4.1 节：接通 Coral driver 与 launcher 的真实分派](tutorials/ch04-jit-runtime/01-driver-dispatch.md) `[待工程落地]`：实现 `CoralUtils` 与 `CoralLauncher`，打通 Triton JIT 调用链。
- [4.2 节：实现 buffer 生命周期和 v3 六运行参数](tutorials/ch04-jit-runtime/02-buffer-lifecycle-v3-abi.md) `[待工程落地]`：引入 `DeviceBuffer` 分配与 128 字节 ABI v3（8 指针 + 12 标量）。
- [4.3 节：实现可复现的 JIT 特化和缓存](tutorials/ch04-jit-runtime/03-jit-cache.md) `[待工程落地]`：补齐 `CoralOptions` 与后端哈希键，验证进程内和磁盘缓存命中行为。
- [4.4 节：用标准 JIT 验收单核基础能力](tutorials/ch04-jit-runtime/04-jit-acceptance.md) `[待工程落地]`：先跑 QEMU 参考测试，再通过协议 2 适配器完成 G3 设备门禁。

### [第 5 章：二维结构化访存与循环（TTS / Linalg）](tutorials/ch05-structured-tts/README.md)（阶段 S4）
- [5.1 节：移植 Triton Ascend 的最小 tts 子集](tutorials/ch05-structured-tts/01-tts-subset.md) `[待工程落地]`：固定上游提交并移植最小 `tts` 方言声明与加载接口。
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](tutorials/ch05-structured-tts/02-stride-layout.md) `[待工程落地]`：从 TTIR 提取二维矩阵的基址、动态偏移、步长与有效视图。
- [5.3 节：让循环状态与运行时分支保持源语义](tutorials/ch05-structured-tts/03-loop-dynamic-branch.md) `[待工程落地]`：用 SCF `iter_args` 与动态分支保持跨迭代累加与地址步进语义。
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](tutorials/ch05-structured-tts/04-linalg-tensor.md) `[待工程落地]`：用 `linalg.generic` 的索引映射表达列广播与静态转置。
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](tutorials/ch05-structured-tts/05-bufferization-llvm.md) `[待工程落地]`：完成 One-Shot Bufferize、DTCM scratch 预算检查与 RV32 LLVM 降级。
- [5.6 节：把早期 kernel 收敛到结构化主线](tutorials/ch05-structured-tts/06-converge-structured.md) `[待工程落地]`：把标量/一维与二维用例统一到结构化流水线并通过 G4 门禁。

### [第 6 章：向量归约、前缀扫描与 RVV 指令生成](tutorials/ch06-vector-rvv/README.md)（阶段 S5）
- [6.1 节：按目标 VLEN 和动态 VL 分段向量化](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) `[待工程落地]`：区分逻辑 `BLOCK`、物理 `VLEN`、`vl` 与逐 lane 掩码，验证 Vector IR lowering。
- [6.2 节：实现 sum/max、并列 argmax 与整数扫描](tutorials/ch06-vector-rvv/02-reduce-scan.md) `[待工程落地]`：实现连续一维 i32 归约、最左并列 argmax 与分段前缀扫描。
- [6.3 节：把设备指令证据纳入向量阶段的累计验收](tutorials/ch06-vector-rvv/03-rvv-instructions.md) `[待工程落地]`：在 128/256-bit VLEN 下核对反汇编与输出，并通过 G5 指令轨迹门禁。

### [第 7 章：单核矩阵语义与 Zvt](tutorials/ch07-matrix-zvt/README.md)（阶段 S8）
- [7.1 节：提供 Coral 真实 dot 形状和类型契约](tutorials/ch07-matrix-zvt/01-dot-contract.md) `[待工程落地]`：接入 `min_dot_size` 与 tile verifier，约束 INT8 矩阵下界。
- [7.2 节：为合法矩阵建立可验证的 tile 表示](tutorials/ch07-matrix-zvt/02-tile-representation.md) `[待工程落地]`：定义 `coral.tile_mma` 拟议 IR、数据打包与尾块零填充规则。
- [7.3 节：按固定 SDK 生成可执行的 Zvt 指令](tutorials/ch07-matrix-zvt/03-zvt-instruction-gen.md) `[待工程落地]`：对接锁定 LLVM Zvt 补丁与设备微内核，生成可执行的 Zvt ELF。
- [7.4 节：验收 core0 矩阵、尾块与指令状态](tutorials/ch07-matrix-zvt/04-single-core-matrix.md) `[待工程落地]`：验证对齐块、尾块与同会话 RVV→Zvt→RVV 状态切换。

### [第 8 章：补齐单核语法与累计验收](tutorials/ch08-single-core-coverage/README.md)（阶段 S9）
- [8.1 节：逐项补齐单核类型和算子](tutorials/ch08-single-core-coverage/01-type-op-extension.md) `[待工程落地]`：覆盖浮点特殊值、gather/scatter、sort、scan、histogram、descriptor 与原子操作。
- [8.2 节：完成单核语法与指令的累计验收](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md) `[待工程落地]`：盘点固定 Triton 版本 API 与官方 `python/tutorials`，逐项核销 G9 覆盖表。
- [8.3 节：在 Coral 计算核运行官方 FP32 Vector Add](tutorials/ch08-single-core-coverage/03-official-fp32-vector-add.md) `[待工程落地]`：以最小垂直切片跑通上游 FP32 `01-vector-add.py`，建立标量 FP32 基线。
- [8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](tutorials/ch08-single-core-coverage/04-softmax-dropout-layernorm.md) `[待工程落地]`：构建可移植 FP32 设备数学、Philox 随机数与归一化叶函数参考。
- [8.5 节：补齐 FP16 点积与官方矩阵工作负载](tutorials/ch08-single-core-coverage/05-fp16-dot-and-attention.md) `[待工程落地]`：扩展前端 FP16 dot 选项并建立 FP16 软件基线与矩阵/Attention 扩展路线。

### [第 9 章：单核多级存储与显式 DMA（coral_mem）](tutorials/ch09-single-core-memory/README.md)（阶段 S7）
- [9.1 节：定义存储区域、权限、owner 及容量](tutorials/ch09-single-core-memory/01-region-resource-model.md) `[待工程落地]`：建模 HBF 只读、3D DRAM、共享 SRAM 与 DTCM 地址窗口及预检规则。
- [9.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段](tutorials/ch09-single-core-memory/02-tile-dma-range.md) `[待工程落地]`：将逻辑有效区间转换为满足对齐与边界约束的物理 DMA 拷贝段。
- [9.3 节：把 copy、launch、wait 和回写串成有序计划](tutorials/ch09-single-core-memory/03-dma-ordering-visibility.md) `[待工程落地]`：用 `coral_mem` 与事件依赖串联搬入、核启动与结果写回。
- [9.4 节：先让一核完整搬入、计算并写回](tutorials/ch09-single-core-memory/04-single-core-tiered.md) `[待工程落地]`：生成 Triton 派生 ELF 与 PicoRV32 控制器镜像，验收 G7 单核分层闭环。

### [第 10 章：共享 SRAM 上的多核调度（coral_rt）](tutorials/ch10-multicore-rt/README.md)（阶段 S6）
- [10.1 节：参数化核数及有效核掩码](tutorials/ch10-multicore-rt/01-core-mask.md) `[待工程落地]`：按 TargetSpec 参数化可用核数并校验 core_mask（1、3、15）。
- [10.2 节：定义可验证的 coral_rt 启动与依赖计划](tutorials/ch10-multicore-rt/02-coral-rt-dialect.md) `[待工程落地]`：设计 `coral_rt.launch/wait/join` 控制计划与合法性 verifier。
- [10.3 节：接通有界队列、核内隔离及回收](tutorials/ch10-multicore-rt/03-bounded-queue-isolation.md) `[待工程落地]`：对接控制核有界队列、generation token、核内参数隔离与 FIFO 回收。
- [10.4 节：验证多核调度保持 Triton program 语义](tutorials/ch10-multicore-rt/04-multicore-semantics.md) `[待工程落地]`：对比 1/2/4 核与 core0 的三维 Grid 和矩阵结果，完成 G6 门禁验收。

### [第 11 章：多核分层与执行优化](tutorials/ch11-multicore-memory/README.md)（阶段 S10）
- [11.1 节：验证多核分层执行与恢复](tutorials/ch11-multicore-memory/01-multicore-recovery.md) `[待工程落地]`：验证四核分层向量与矩阵正确性，以及部分 DMA 故障后的停止与恢复。
- [11.2 节：建立可解释的单缓冲性能基线](tutorials/ch11-multicore-memory/02-profiling-baseline.md) `[待工程落地]`：用设备 `mcycle`/`minstret` 拆分装载、搬运、计算与写回耗时基线。
- [11.3 节：证明跨核搬运和计算有实际重叠](tutorials/ch11-multicore-memory/03-double-buffering-overlap.md) `[待工程落地]`：在单通道 DMA 与同核互斥约束下建立双缓冲，并以时间轴证据验证重叠与收益。

---
## 第 6 到 9 章参考测试

从教程仓库根目录运行。示例用锁定的 LLVM 24 SDK 和 Triton venv。第 7/9 章要求芯片仓库中有 `f9ab975c`。第 6 章需要支持 RVV 1.0 的 QEMU，第 8 章可以用普通 `qemu-riscv32`。

```bash
cd "${CORAL_DOCS:-$PWD}"
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
py="$workspace/triton-coral/.venv/bin/python"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
examples="$PWD/docs/codex/triton-coral/examples"
out=$(mktemp -d /tmp/coral-chapters-XXXXXX)
qemu_rvv=qemu-riscv32
```

如果 WSL 当前使用 QEMU 6.2，可把已验证的 QEMU 7.2 静态版本放进临时目录，或直接把 `qemu_rvv` 指向已有的 RVV 1.0 可执行文件。 [已验证版本的发布页](https://github.com/multiarch/qemu-user-static/releases/tag/v7.2.0-1)

```bash
qemu_rvv="$out/qemu-riscv32-static"
curl -fL https://github.com/multiarch/qemu-user-static/releases/download/v7.2.0-1/qemu-riscv32-static \
  -o "$qemu_rvv"
chmod +x "$qemu_rvv"
```

```bash
"$py" -B "$examples/ch06/run.py" --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
"$py" -B "$examples/ch07/run.py" --sdk "$sdk" --coralnpu "$workspace/coralnpu" --out "$out"
"$py" -B "$examples/ch08/run.py" --sdk "$sdk" --out "$out"
"$py" -B "$examples/ch09/run.py" --sdk "$sdk" --coralnpu "$workspace/coralnpu" --out "$out"
```

| 章节 | 预期与证据 | 对应设备验收 |
| --- | --- | --- |
| ch06 | 22 项通过。同一份 RVV 参考 ELF 在两种 VLEN 的 QEMU 上执行，保存反汇编与 TTIR。 | G5 检查正式 lowering 和真机/RTL 指令轨迹。 |
| ch07 | 2 组矩阵通过宿主打包、尾块与数值核对。生成含实际 Zvt opcode 的 ELF，静态栈合计须小于等于 4096 B。 | G8 检查真实 Zvt 数值及同会话 RVV/Zvt/RVV 切换。 |
| ch08 | 19 项通过。QEMU 数值参考涵盖 FP32、索引、排序和新增形状、扫描、直方图、descriptor、CAS 及非法输入。 | G9 需要正式编译器、AOT/JIT 与全量覆盖表。 |
| ch09 | 模型通过 68 个任务和负例，生成真实 Triton 输入的 `block-add.elf` 以及 PicoRV32 启动镜像。 | G7 验证单核物理 DMA、回写及故障恢复。 |

每个脚本打印临时产物目录和测试结论。`summary.json` 标记本次验证环境。生成 ELF 后可以核对目标指令；确认一个语法项可用，还要用同一份编译产物完成设备执行和独立数值对照。

检查官方教程兼容性时，先使用 [ch08 的逐文件覆盖表与测试](tutorials/ch08-single-core-coverage/02-single-core-acceptance.md#5-用官方-pythontutorials-交叉检查)。它分别记录源码能否生成 TTIR、CPU 参考结果和正式 Coral 编译的缺口。

## 第 9 章结束后的交付边界

这条路线先完成单核语法，再验证单核多级存储，最后加入物理多核。第 6–9 章的参考程序可以验证代表算子的 IR、数值和 DMA 计划。G9 和 G7 都使用正式 Coral 流水线及适配器。 [完整兼容范围](plan.md#triton-兼容目标与芯片支持边界)

| 阶段 | 要做的事 | 验收 |
| --- | --- | --- |
| 第 8 章，G9 | 接通正式编译、ELF 装载、ABI、设备 buffer 和标准 JIT。在 core0 补齐固定版本的可移植类型、形状、访存、矩阵、原子与核内同步。 | 逐 API 对齐上游回归。标准 Triton 源码经过正式流水线执行，留下 IR、ELF、设备轨迹和读回证据。 |
| 第 9 章，G7 | 在 core0 验证 HBF、3D DRAM 与 DTCM 之间的搬运。复用 G9 已验证的 kernel。 | 核对 DMA 生产者可见完成、数据版本、尾部、边界与失败恢复。 |
| 第 10–11 章，G6/G10 | 将已验证的逻辑 Grid 和 kernel 扩展到物理多核，再做多核分层和重叠。 | 核对 1/2/4 核结果、隔离、跨核事件与恢复。若启用跨核原子或协作进展，分别验证对应的竞争和作用域。 |

应用框架接入与发布可在主线完成后展开。固定工具链和目标配置，分别验收安装、缓存、框架接口与性能基线。

## 核心设计与分层理念

### 1. 硬件目标与约束
Coral NPU 是一款面向边缘 AI 计算的高效能 RISC-V 协处理器：
- **核心架构**：RV32IMF_Zve32x，单核 Warp Size = 1（无 GPU 隐式 SIMT Warp 掩码）。
- **专用扩展**：Coral Zvt 矩阵乘加速部件（支持 16×16 等矩阵分块计算）。
- **分层内存**：
  - **ITCM（指令紧耦合内存）**：8 KiB（基址 `0x00000000`）。考虑取指预取边界，链接脚本通过 `FILL(0x13000000)` 与 `. = ALIGN(256);` 用小端 RV32 `nop`（指令编码 `0x00000013`，LLD/GNU ld 的 `FILL` 按大端字节序解释为 `0x13000000`）将 `.text` 对齐到 256 字节边界（若具体 RTL 要求末条指令后**强制保留** 256 字节安全垫，需先 `. += 256;` 再对齐）。
  - **DTCM（数据紧耦合内存）**：32 KiB（基址 `0x00010000`）。`0x00010000~0x000100FF` 为 256 字节参数预留区，`0x00010100` 起为数据区，顶部 `0x00018000` 为 16 字节对齐的栈顶。
  - **共享 SRAM / 3D DRAM / HBF**：更大容量的外部或片上存储，通过显式 DMA 搬运。

#### 同一套 RISC-V ISA 下，Coral 单核与通用 CPU 的差别

ISA 规定软件可见的指令语义。假设 CPU 与 Coral 支持完全相同的扩展及语义，包括比较时涉及的定制指令，并采用相容的初始状态、ABI 和访存映射，那么同一段 kernel 指令应得到同一结果。同样的 ISA 仍允许不同的执行宽度、流水线、带宽和能耗。同一 ELF 能否直接加载还取决于入口、链接布局、运行模式和启动约定。 [RISC-V ISA 与执行环境](https://docs.riscv.org/reference/isa/v20250508/unpriv/intro.html)

| 看哪一层 | 通用 RISC-V CPU 的常见做法 | 此教程的 Coral 单核 |
| --- | --- | --- |
| 计算 | 资源为通用指令流和多种任务平衡，可实现相同标量、向量或定制指令。 | 标量执行地址、控制和小运算，RVV 执行向量计算，Zvt 执行所选配置支持的矩阵指令。 |
| 存储 | 应用常经地址转换和缓存访问内存，也可使用片上暂存和 DMA。 | kernel 链接到 ITCM/DTCM；本项目的运行时显式管理工作区、共享内存和分层 DMA。 |
| 启动 | 常由进程/线程及 OS ABI 运行。 | [2.4](tutorials/ch02-scalar-single-core/04-runtime-wrapper.md) 用裸机入口和版本化参数帧。多核 SoC 模型的 PicoRV32 执行控制固件，Triton kernel 在 Coral 计算核执行。 |

Google 公开的 Coral 架构包含标量、向量和矩阵组件。多核控制及分层存储按本项目的模型和分支配置验证。 [Coral NPU 数据手册](https://developers.google.com/coral/guides/hardware/datasheet)

编译器第一个目标是同一计算核上的正确性。`fadd.s` 可以在两种兼容实现上给出相同结果，指令测试只能证明标量 FP32 这条路径。Triton 的逻辑 `BLOCK` 由 kernel 定义，RVV 实际每轮 `vl` 由目标硬件和长度决定，Zvt tile 还要单独核对 dtype、布局和状态。QEMU 验证标准 RV32 指令及实验 ABI；真实 Coral 用例核对 ITCM 装载、状态、向量/矩阵指令执行和搬运完成。

### 2. TTS 的归属与 Coral 方言的使用位置

`tts` 是 **Triton Ascend** 在 Triton 转换侧定义的 `TritonStructured`。ch05 用它说明结构化指针状态怎样交给 SCF，计算仍用 Linalg/Tensor 表达。AscendNPU-IR 的架构文档将 HFusion、HIVM、HACC、Annotation 和 Scope 列为自研方言。 [TTS 源码定义](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/include/Dialect/TritonStructured/IR/TritonStructuredDialect.td) · [AscendNPU-IR 架构](https://github.com/Ascend/AscendNPU-IR/blob/master/docs/source/zh_cn/introduction/architecture.md)

| 方言 | 首次出现 | 拟议 IR 表达的内容 |
| --- | --- | --- |
| `tts`（移植） | [5.1 结构化指针状态](tutorials/ch05-structured-tts/01-tts-subset.md) | 在 Triton 转换中暂存跨迭代的指针状态，以 `tts` 独立注册。 |
| `coral` | [7.2 单核矩阵 tile](tutorials/ch07-matrix-zvt/02-tile-representation.md) | 核内 `tile_mma` 的形状、类型、累加与 Zvt lowering 所需状态。 |
| `coral_mem` | [9.3 单核分层搬运](tutorials/ch09-single-core-memory/03-dma-ordering-visibility.md) | HBF/3D DRAM/DTCM 区域、buffer 归属与 `copy_async`。 |
| `coral_rt` | [10.2 控制核启动计划](tutorials/ch10-multicore-rt/02-coral-rt-dialect.md) | `launch`、Grid、物理核掩码、依赖事件与完成状态。 |

ch07 的 IR 随设备 kernel 降为 LLVM。ch09/ch10 的 IR 降到控制固件的任务队列。搬运和启动共用同一种事件，沿「搬入可见 → kernel 执行完成 → 回写可见」安排依赖。当前示例按三个 Coral 自研方言讲清接口，`tts` 单列为移植方言。若采用两个方言的实现，可把搬运操作并入 `coral_rt`，存储区域用属性表达。 [现有队列接口](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queue.h)

### 方言选型与学习路线

先完成 ch01–ch04 的标量 AOT、Block/Mask 和 JIT。之后跟着具体的语义缺口引入 IR。`tt` 是 Triton 前端方言，`tts` 来自 Triton Ascend，`linalg`、`tensor`、`scf`、`bufferization`、`memref`、`vector`、`math` 和 `tosa` 都可在上游 MLIR 方言索引查到。Coral 的三个拟议方言在上表单列。 [上游 MLIR 方言索引](https://mlir.llvm.org/docs/Dialects/)

| 在哪一课读 | 重点资料 | 读完能在 Coral 做什么 |
| --- | --- | --- |
| [ch05 二维计算与循环](tutorials/ch05-structured-tts/01-tts-subset.md) | TTS 指针状态、SCF `iter_args`、Linalg `indexing_maps`、One-Shot Bufferize | 跟踪行 stride、列广播和循环 offset，检查 tensor 降到 memref 后出现的分配、拷贝与别名。 |
| [ch06 Vector 到 RVV](tutorials/ch06-vector-rvv/01-vlen-vectorization.md) | `vector.create_mask`、掩码访存和 LLVM RISC-V lowering | 区分 Triton `BLOCK`、目标 `VLEN`、本轮 `vl` 和逐 lane mask。验证尾部和非连续 mask。 |
| [ch07 Zvt lowering](tutorials/ch07-matrix-zvt/02-tile-representation.md) | 选读 HIVMAVE 的掩码访存及其降到 `hivm_regbaseintrins` 的回归 | 学习在目标专用 IR 中保留布局、效果和类型约束，再用 verifier 与指令证据分别验证。 |
| [ch08 单核数值扩展](tutorials/ch08-single-core-coverage/01-type-op-extension.md#手写-rvv-数学函数) | MLIR `math`、RISC-V ABI、可选设备数学例程 | 保留 `math.exp` 等数学语义，选择合法设备实现，单独检查误差、特殊值和最终链接。 |
| [可选：量化扩展](tutorials/ch08-single-core-coverage/01-type-op-extension.md#可选阅读-tosa-量化重缩放) | TOSA `rescale` 及 `tosa-to-linalg` | 写清 INT32 累加结果到 INT8 的量化契约。将来接收 TOSA 模型 IR 时，可从模型侧共用 Linalg。 |

查看 AscendNPU-IR 时，按要实现的语义挑资料。下表是 Coral 可以采用的表达方式。 [AscendNPU-IR 架构](https://github.com/Ascend/AscendNPU-IR/blob/master/docs/source/zh_cn/introduction/architecture.md)

| Ascend 设计 | Coral 先采用的表达 |
| --- | --- |
| HFusion 保留算子级语义 | 用 Linalg 的索引映射、归约维和计算 Region 支持 tile、融合与优化。 |
| HIVM 表达目标计算、搬运与同步 | 通用向量计算用 Vector，Zvt 约束由 `coral` 表达，跨存储搬运和控制侧依赖在 ch09/ch10 接入。 |
| HACC 区分异构入口与参数约定 | 先用入口属性和版本化 ABI/镜像清单，ch10 再为物理启动引入 `coral_rt`。 |
| Annotation 传递附加信息 | 用属性保存静态布局或目标能力，用 SSA 值传递运行时长度、偏移和事件。 |
| Scope 组织局部执行上下文 | 用现有 Region 和 SSA 表达局部范围。若后续需要验证 Zvt 状态或本地资源归属，再评估专门的 Region op。 |

当前编译主线保留两条降级路径。设备计算经标准 MLIR 和需要的 `coral` 操作降到 LLVM/RV32 ELF，控制侧将搬运和启动计划降到统一任务队列。TOSA 和 HIVMAVE 是学习参考，ch01–ch08 的既定验收照常推进。

### 3. 双层测试体系：开发内循环与阶段验收
- **第一层（日常开发内循环 Inner Loop）**：使用简明 Python `assert` 测试 options/pipeline，使用 `llvm-lit` + `FileCheck` 验证 MLIR pass 的 IR 降级与未合法化负例报错。
- **第二层（阶段端到端验收 Outer Loop）**：整个大课打通后，使用 `run_stage.py` + 适配器验证控制 CPU 装载、core0 启动、内存一致性屏障与硬件写回结果。

### 4. 常见问题与环境避坑指南
1. **Python 导入报 `NameError: name 'true' is not defined`**：在 `CoralOptions` 中必须写 `sanitize_overflow: bool = False`（首字母大写）。
2. **Triton 误回退到 NVIDIA 后端并寻找 `cuda.h`**：设置环境变量 `TRITON_BACKENDS_IN_TREE=1` 和 `TRITON_DEFAULT_BACKEND=coral`，确保符号链接存在。
3. **C++ Pass 头文件与源文件目录规范**：统一使用模块化子目录 `include/TritonCoralToLLVM/` 与 `lib/TritonCoralToLLVM/`。
