# `examples/ch08/` 代码索引（方案 A：扁平保留 + 1:1 映射表）

为了不破坏 `check_optimizations.py`、`check_coral_libm.py`、跨章引用与历史链接，本目录保持扁平（含 `passes/` 子目录），按如下四类严格区分 **单核主线运行时/数学库**、**`CoralOpt` 10 个 Pass 源文件**、**Live RTL 测试与基准脚本** 以及 **宿主/QEMU 参考与原型**：

## 一、单核运行时、数学库、ABI v4 与适配层（对应 `triton-coral/third_party/coral/`）

| `examples/ch08/` 文件 | `triton-coral/third_party/coral/` 真实位置 | 对应小节 | 作用 |
| :--- | :--- | :---: | :--- |
| [coral_libm.c](coral_libm.c) | `backend/runtime/coral_libm.c` | [8.1 节](../../tutorials/ch08-single-core-coverage/01-type-op-extension.md) | 零依赖 `RV32IMF` 单精度数学库（`expf`/`logf`/`sinf`/`cosf`/`asinf`/`erff`/`fmodf`/`nextafterf` 等） |
| [softfp_builtins.c](softfp_builtins.c) | `backend/runtime/softfp_builtins.c` | [8.1 节](../../tutorials/ch08-single-core-coverage/01-type-op-extension.md) | `compiler-rt` 风格 soft-fp 运行时符号（`__fixunssfdi` / `__floatundisf` 等） |
| [freestanding_mem.c](freestanding_mem.c) | `backend/runtime/freestanding_mem.c` | [8.1 节](../../tutorials/ch08-single-core-coverage/01-type-op-extension.md) | 裸机 `memset` / `memcpy` 实现（供 `05-layer-norm` 等算子链接） |
| [libdevice.py](libdevice.py) | `backend/libdevice.py` | [8.1 节](../../tutorials/ch08-single-core-coverage/01-type-op-extension.md) | `triton.language.extra.libdevice` → `coral_libm.c` 前端映射 |
| [ExternElementwiseLowering.cpp](ExternElementwiseLowering.cpp) | `lib/Conversion/TritonCoralToLLVM/TritonCoralToLLVM.cpp`（合入参考） | [8.1 节](../../tutorials/ch08-single-core-coverage/01-type-op-extension.md) | `tt.extern_elementwise` / `math.*` → `libcoral_math` 调用降级 |
| [abi_v4_table.h](abi_v4_table.h) | 教程仓协议扩展（待并入 `backend/runtime/`） | [8.2a 节](../../tutorials/ch08-single-core-coverage/02a-abi-v4-and-flaggems.md) | 56 B `NcKernelArgsV4` 变长参数表头（突破 v3 的 8 指针 / 12 标量上限） |
| [flaggems_adapter.py](flaggems_adapter.py) | 教程仓适配参考 | [8.2a 节](../../tutorials/ch08-single-core-coverage/02a-abi-v4-and-flaggems.md) | 32 KiB DTCM 感知 `clamp_block_size()` 与 ABI v2/v3/v4 自动选择 |
| [PortableWorkloadCalls.h](PortableWorkloadCalls.h) / [PortableWorkloadCalls.cpp](PortableWorkloadCalls.cpp) / [PortableWorkloadLeaves.c](PortableWorkloadLeaves.c) | 教程仓参考叶函数与降级组件 | [8.3 节](../../tutorials/ch08-single-core-coverage/03-softmax-dropout-layernorm.md) | Softmax / Dropout / LayerNorm 可移植 FP32 设备叶函数与 LLVM 调用降级 |
| [HalfMatmul.c](HalfMatmul.c) | 教程仓参考叶函数（Zvt 主线见 Ch07） | [8.4 节](../../tutorials/ch08-single-core-coverage/04-fp16-dot-and-attention.md) | FP16 输入、FP32 累加的软件点积参考叶函数 |

## 二、单核 MLIR 优化 Pass（对应 `third_party/coral/lib/Transforms/CoralOpt/`）

| `examples/ch08/passes/` 文件 | `triton-coral/third_party/coral/` 真实位置 | 对应小节 | 优化职责 |
| :--- | :--- | :---: | :--- |
| [CoralOptPasses.h](passes/CoralOptPasses.h) | `include/Transforms/CoralOpt/CoralOptPasses.h` | [8.5 节](../../tutorials/ch08-single-core-coverage/05-single-core-optimizations.md) | 全部 12 个 `CoralOpt` Pass（Ch08 8 个 + Ch09 4 个）统一声明与注册 |
| [CoralElementwiseFusion.cpp](passes/CoralElementwiseFusion.cpp) | `lib/Transforms/CoralOpt/CoralElementwiseFusion.cpp` | [8.5a 节](../../tutorials/ch08-single-core-coverage/05a-opt-fusion-tiling-memory.md) | **Opt1** 逐元素融合 + Transpose 折叠 |
| [CoralDTCMTilingPass.cpp](passes/CoralDTCMTilingPass.cpp) | `lib/Transforms/CoralOpt/CoralDTCMTilingPass.cpp` | [8.5a 节](../../tutorials/ch08-single-core-coverage/05a-opt-fusion-tiling-memory.md) | **Opt2** 32 KiB DTCM 约束自动 Tiling |
| [CoralStaticMemoryPlanner.cpp](passes/CoralStaticMemoryPlanner.cpp) | `lib/Transforms/CoralOpt/CoralStaticMemoryPlanner.cpp` | [8.5a 节](../../tutorials/ch08-single-core-coverage/05a-opt-fusion-tiling-memory.md) | **Opt3** 存活区间静态 DTCM Arena 复用（去 `malloc`） |
| [CoralZvtPackingPass.cpp](passes/CoralZvtPackingPass.cpp) | `lib/Transforms/CoralOpt/CoralZvtPackingPass.cpp` | [8.5b 节](../../tutorials/ch08-single-core-coverage/05b-opt-layout-pipelining-interchange.md) | **Opt4** Zvt `linalg.pack` + LICM 外提权重打包 |
| [CoralSoftwarePipeliningPass.cpp](passes/CoralSoftwarePipeliningPass.cpp) | `lib/Transforms/CoralOpt/CoralSoftwarePipeliningPass.cpp` | [8.5b 节](../../tutorials/ch08-single-core-coverage/05b-opt-layout-pipelining-interchange.md) | **Opt5** 2 级循环软件流水（隐藏 Load-to-Use 延迟） |
| [CoralLoopInterchangePass.cpp](passes/CoralLoopInterchangePass.cpp) | `lib/Transforms/CoralOpt/CoralLoopInterchangePass.cpp` | [8.5b 节](../../tutorials/ch08-single-core-coverage/05b-opt-layout-pipelining-interchange.md) | **Opt6** 访存驱动循环交换（`vlse32.v → vle32.v`） |
| [CoralKernelEntryPass.cpp](passes/CoralKernelEntryPass.cpp) | `lib/Transforms/CoralOpt/CoralKernelEntryPass.cpp` | [8.5c 节](../../tutorials/ch08-single-core-coverage/05c-opt-entry-and-qdq.md) | **Opt7** 零 `entry.c` 的 IR 级入口包装与内联 |
| [CoralQdqFusionPass.cpp](passes/CoralQdqFusionPass.cpp) | `lib/Transforms/CoralOpt/CoralQdqFusionPass.cpp` | [8.5c 节](../../tutorials/ch08-single-core-coverage/05c-opt-entry-and-qdq.md) | **Opt8** INT8 QDQ 量化融合进原生矩阵核 |
| [CoralAscendOptPasses.cpp](passes/CoralAscendOptPasses.cpp) | `lib/Transforms/CoralOpt/CoralAscendOptPasses.cpp` | [第 9 章](../../tutorials/ch09-industrial-opt-patterns/README.md) | Ch09 工业模式扩展（`SinkI1Producers` / `AutoBlockify` / `AllocMultiCache`） |
| [CoralLoopPtrCarryPass.cpp](passes/CoralLoopPtrCarryPass.cpp) | `lib/Transforms/CoralOpt/CoralLoopPtrCarryPass.cpp` | [第 9 章](../../tutorials/ch09-industrial-opt-patterns/README.md) | Ch09 FlagTree 循环指针规范化 |

## 三、Live Verilator RTL 验收与前后基准脚本（对应 `unittest/L08/`）

| `examples/ch08/` 文件 | `triton-coral/third_party/coral/` 真实位置 | 说明 |
| :--- | :--- | :--- |
| [bench_opt_passes_rtl.py](bench_opt_passes_rtl.py) | `unittest/L08/bench_opt_passes_rtl.py` | **Opt1–Opt8 成对 Live RTL 基准**（支持自动探测 sibling `llvm-zvt` 与 `coral-rvv-sim`） |
| [test_coral_opt_and_dialects_e2e.py](test_coral_opt_and_dialects_e2e.py) | `unittest/L08/test_coral_opt_and_dialects_e2e.py` | `CORAL_ENABLE_OPT=1 + CORAL_ENABLE_RVV=1` + `tts/coral` 方言 **6/6 PASS** |
| [test_structured_pipeline_rtl.py](test_structured_pipeline_rtl.py) | `unittest/L08/test_structured_pipeline_rtl.py` | `direct` vs `structured` 真实 `@triton.jit` Live RTL 对比（**2.14×–2.39×**） |
| [run_one_flaggems.py](run_one_flaggems.py) | `unittest/L08/run_one_flaggems.py` | 上游 FlagGems 单算子快速 CLI（真实 `torch.Tensor`，`--all` **9/9 PASS**） |
| [test_upstream_flaggems_rtl.py](test_upstream_flaggems_rtl.py) | `unittest/L08/test_upstream_flaggems_rtl.py` | 10 个真实上游 `FlagOpen/FlagGems` 算子 Live RTL 实测 |
| [test_flaggems_accuracy_and_structured_rtl.py](test_flaggems_accuracy_and_structured_rtl.py) | `unittest/L08/test_flaggems_accuracy_and_structured_rtl.py` | FlagGems 数值精度 + `structured` 对比验收 |
| [test_official_and_flaggems_rtl.py](test_official_and_flaggems_rtl.py) | `unittest/L08/test_official_and_flaggems_rtl.py` | 官方教程 + FlagGems 综合 Live RTL 回归 |
| [run_operator_census_rtl.py](run_operator_census_rtl.py) | `unittest/L08/run_operator_census_rtl.py` | 39 算子自动普查（**34/39 PASS**） |
| [run_flaggems_full_census.py](run_flaggems_full_census.py) | `unittest/L08/run_flaggems_full_census.py` | 231 个上游 FlagGems 逐元素算子全量自动化普查 |

## 四、本地 SDK / 宿主 / QEMU 校验与原型脚本（仅教程仓）

| 文件 | 说明 |
| :--- | :--- |
| [check_optimizations.py](check_optimizations.py) | 锁定 LLVM 24 零警告编译 10 个 Pass + 8 组 IR/RV32 前后对比 + `FileCheck` 门禁 |
| [check_coral_libm.py](check_coral_libm.py) | `coral_libm.c` / `libdevice.py` 宿主与 RV32 数值精度校验 |
| [check_workload_leaves.py](check_workload_leaves.py) | Softmax / Dropout / LayerNorm / FP16 点积参考叶函数校验 |
| [extended.c](extended.c) / [run.py](run.py) | 19 项单核扩展语义 RV32/QEMU 数值参考夹具 |
| [core0_gallery.py](core0_gallery.py) | `core0` 官方算子子集画廊（`04-dropout` 等 4/4 验证） |
| [coral_costmodel.py](coral_costmodel.py) | 第 9 章配套静态 Roofline 代价模型原型 |
| [torch_coral_backend.py](torch_coral_backend.py) | `torch.compile(backend=make_coral_backend(policy))` 单/多核解耦原型 |
| [Structured1DBlockLowering.cpp](Structured1DBlockLowering.cpp) | 早期结构化 1D block lowering 单文件参考原型（主线已拆分至 `lib/Conversion/` 与 `lib/Transforms/Vectorize/`） |
