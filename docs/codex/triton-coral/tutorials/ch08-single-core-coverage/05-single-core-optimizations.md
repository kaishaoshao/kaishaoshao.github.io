# 8.5 节：单核编译器进阶优化总览与 IR 级入口内联

## 1. 这节课做什么

在第 1–8.4 节完整跑通单核 Triton 语法、RVV 向量、Zvt 矩阵与 ABI v2/v3/v4 之后、进入最后 3 章（第 10–12 章片外 DMA 与物理多核）之前，本节作为**单核编译器优化总收口**，针对 CoralNPU 边缘硬件最痛的四道红线（**32 KiB DTCM 容量、8 KiB ITCM 体积、128-bit RVV 访存效率、Zvt `16×16×4` K-major 布局**），落地 **8 个完整可编译的 LLVM 24 MLIR C++ Pass**（覆盖算子融合、DTCM Tiling、静态内存复用、Zvt Layout Packing、循环软件流水、RVV 单位步长循环交换、IR 级入口内联与 INT8 QDQ 量化融合，均位于 `examples/ch08/passes/` 并已合入 `third_party/coral/lib/Transforms/CoralOpt/`），并同时给出 **LLVM 24 `mlir-opt`/`llc` 静态对照** 与 **`coral-rvv-sim` Verilator RTL 真实成对周期对照**。

```text
第 5 章结构化 Linalg (Tensor 级)
  ├─ 1. CoralElementwiseFusion.cpp      算子融合（逐元素融合 + Matmul Epilogue Tile-and-Fuse + Transpose 折叠）
  ├─ 2. CoralDTCMTilingPass.cpp         面向 32 KiB DTCM 约束的自动 Tiling（对齐 Zvt 16x16x32 / RVV VLMAX）
  ├─ 4. CoralZvtPackingPass.cpp         Zvt 显式 linalg.pack / unpack 重排 + LICM 外提权重打包
  ├─ 6. CoralLoopInterchangePass.cpp    访存驱动循环交换（消除跨步 vlse32.v，打通 RVV 单位步长 vle32.v）
  ├─ 8. CoralQdqFusionPass.cpp          INT8 QDQ 量化融合（dequant+matmul+quant → 原生 INT8 矩阵核）
  ▼
OneShotBufferize (第 5.5 节)
  ├─ 3. CoralStaticMemoryPlanner.cpp    基于存活区间的 First-Fit 静态 DTCM Arena 内存复用（消除 malloc）
  ├─ 5. CoralSoftwarePipeliningPass.cpp 2 级循环软件流水（Prologue / Steady-State / Epilogue 隐藏访存延迟）
  ▼
第 6/7 章 Vector/RVV + Zvt -> LLVM Dialect
  ├─ 7. CoralKernelEntryPass.cpp        零 entry.c 的 IR 级入口包装与内联（消灭 call 栈帧，压缩 8 KiB ITCM）
  ▼
静态 RV32 ELF
```

### 八项优化实测收益总览（锁定 LLVM 24 SDK + RV32IMF_Zve32x 实测）

| 优化模块 | C++ Pass 文件 | 典型测试算子 | 优化前 | 优化后 | 实测收益 |
| --- | --- | --- | --- | --- | --- |
| **1. 算子融合** | [CoralElementwiseFusion.cpp](../../examples/ch08/passes/CoralElementwiseFusion.cpp) | Softmax 核心链（`sub→exp→mul`，256×f32） | 3 个 `alloc`（3,072 B）、3 个 `generic`、87 条 RV32 指令 | 1 个 `alloc`（1,024 B）、1 个 `generic`、66 条 RV32 指令 | **DTCM −66.7%**，**指令数 −24.1%** |
| **2. DTCM 自动 Tiling** | [CoralDTCMTilingPass.cpp](../../examples/ch08/passes/CoralDTCMTilingPass.cpp) | INT8 Matmul（`128×128×64`） | 单块工作集 81,920 B（远超 27.7 KiB DTCM） | 自动切为 `16×16×32` Zvt 块，工作集 2,048 B（3 层 `scf.for`） | **工作集 −97.5%**（从溢出变为轻松装入） |
| **3. 静态内存复用** | [CoralStaticMemoryPlanner.cpp](../../examples/ch08/passes/CoralStaticMemoryPlanner.cpp) | 4 阶段中间缓冲（各 4 KiB，流水存活） | 4 次 `malloc`、保守线性叠加 16,384 B、90 条 RV32 指令 | **0 次 `malloc`**、单一静态 Arena 8,192 B、63 条 RV32 指令 | **DTCM 峰值 −50.0%**，**指令数 −30.0%**，彻底去堆分配 |
| **4A. Transpose 折叠** | [CoralElementwiseFusion.cpp](../../examples/ch08/passes/CoralElementwiseFusion.cpp) | `transpose + add`（`32×32×f32`） | 2 个 `alloc`（8,192 B）、103 条 RV32 指令 | 1 个 `alloc`（4,096 B）、80 条 RV32 指令 | **DTCM −50.0%**，**指令数 −22.3%** |
| **4B. Zvt Packing + LICM** | [CoralZvtPackingPass.cpp](../../examples/ch08/passes/CoralZvtPackingPass.cpp) | `64×64×64` INT8 Matmul（M 维 4 步） | 权重 `B` 在 `scf.for` 内重复打包 **4 次** | `linalg.pack %B` 自动外提到 `scf.for` 外，仅打包 **1 次** | **权重重排次数 −75.0%** |
| **5. 循环软件流水** | [CoralSoftwarePipeliningPass.cpp](../../examples/ch08/passes/CoralSoftwarePipeliningPass.cpp) | 64×f32 访存-计算循环（`flw→fmul→fadd→fsw`） | 稳态循环内 `flw` 紧贴 `fmul.s`（0 指令间隔，暴露全延迟） | 拆为 Prologue/Kernel/Epilogue，稳态先算上一拍再发射下拍 `flw` | **彻底解开 Load-to-Use RAW 停顿**（代码 +6 条，受 ITCM 权衡控制） |
| **6. RVV 循环交换** | [CoralLoopInterchangePass.cpp](../../examples/ch08/passes/CoralLoopInterchangePass.cpp) | 列主序遍历 `32×32×i32`（stride=128B） | **2 条跨步 `vlse32.v`**、0 条 `vle32.v`、70 条 RV32V 指令 | **0 条 `vlse32.v`**、**2 条连续 `vle32.v`**、60 条 RV32V 指令 | **100% 消除跨步向量访存**，**指令数 −14.3%** |
| **7. IR 级入口内联** | [CoralKernelEntryPass.cpp](../../examples/ch08/passes/CoralKernelEntryPass.cpp) | `vec_add` 裸机入口（`entry.o + kernel.o` vs 单模块） | `144 B` `.text`、37 条指令、1 次 `call`、多 1 次 `clang` 进程 | **`100 B` `.text`**、**26 条指令**、**0 次 `call`**、零 `entry.c` | **原始 `.text` −30.6%**，**指令数 −29.7%**，零外部 `entry.c` |
| **8. INT8 QDQ 量化融合** | [CoralQdqFusionPass.cpp](../../examples/ch08/passes/CoralQdqFusionPass.cpp) | 量化 Linear（`dequant(i8)→FP32 matmul`） | 输入膨胀为 FP32（4,096 B/tile），无法命中 Zvt 硬件 | 重写为原生 INT8→INT32 `matmul`（1,024 B/tile）+ 合并缩放 Epilogue | **输入 DTCM −75.0%**，直接解锁 Zvt INT8 硬件加速 |

> **如何一键复现上表全部数据**：见本节 [第 12 节验证脚本](#12-一键编译验证与前后数据复现)。

---

### 八项优化 Live Verilator RTL（`coral-rvv-sim`）成对前后性能实测

下表由 [bench_opt_passes_rtl.py](../../examples/ch08/bench_opt_passes_rtl.py)（同步于 `compiler-1` `tutorial-verify @ 579f898286`，2026-12-29 实测）编译成对裸机 RV32IMF_Zve32f ELF（完全相同的 `-O2 -march=rv32imf_zicsr_zve32f_zvl128b -ffunction-sections --gc-sections`），在真实 `coral-rvv-sim` Verilator RTL 上逐项运行并校验数值等价后记录：

| 优化 Pass | 测试算子（DTCM `0x14000` 池） | 周期 `core_cycles`（前 → 后） | 加速比 | 指令 `retired_insns`（前 → 后） | `.text` / 关键工作集 | 关键硬件/IR 签名 |
| --- | --- | --- | --- | --- | --- | --- |
| **Opt1 Fusion** | `mul+add+relu`（`N=256` f32） | `2088 → 1216` | **1.72×** | `1176 → 546`（**−53.6%**） | `512→512 B` / tmp `.bss` **`2048→0 B`** | 3→1 buffer，`err=0.0e+00` |
| **Opt2 DTCM Tiling** | `16×16×16` flat vs `8×8×8` tile copy | `4753 → 14077` | **0.34×**（见下方注） | `2217 → 4399`（+98.4%） | `768→2048 B` / tile WS **`3072→768 B`（−75.0%）** | 单周期 SRAM 下显式 copy 有代价 |
| **Opt3 Static Mem Reuse** | 4 阶段流水（`N=256` f32） | `2989 → 2325` | **1.29×** | `1725 → 1383`（**−19.8%**） | `768→512 B` / `.bss` **`4100→2048 B`（−50.0%）** | `alloc/free` 调用 `8 → 0` |
| **Opt4 Zvt Pack LICM** | `pack_b` 外提（`4×→1×`, `16×16`） | `38220 → 36466` | **1.05×**（省 **1,754** 周期） | `11999 → 11418`（−4.8%） | `1536→1536 B` / `.bss` `1024→1024 B` | `pack_b` 调用 `4 → 1` |
| **Opt5 SW Pipelining** | 标量 2 级流水（`N=256` f32） | `2606 → 1584` | **1.65×** | `1556 → 1559`（+0.2%） | `256→256 B` / `.bss` `0→0 B` | 指令数不变，纯隐藏 load-to-use 延迟 |
| **Opt6 Loop Interchange** | `32×32` 列主 → 行主（RVV） | `3780 → 2330` | **1.62×** | `1671 → 1726`（+3.3%） | **`512→256 B`（−50.0%）** | **`vlse32.v 1→0`, `vle32.v 0→1`** |
| **Opt7 KernelEntry Inline** | 极小核内联（`N=16` f32） | `116 → 102` | **1.14×** | `63 → 53`（**−15.9%**） | `256→256 B` / `.bss` `0→0 B` | **`kernel_entry` 内部 `calls 1 → 0`** |
| **Opt8 QDQ Fusion** | `dequant+affine+quant`（`N=256` i8） | `2464 → 439` | **5.61×** | `1305 → 179`（**−86.3%**） | `512→512 B` / tmp f32 **`2048→0 B`** | `int8` 逐位一致（`diff=0`） |

> **关键硬件实测结论（关于 Opt2 DTCM Tiling）**：当工作集**本来就放得进单周期 32 KiB DTCM** 时（如 `16×16×16` 仅 3 KiB），强行拆成 `8×8×8` 并做显式 `tileA/tileB/tileC` 拷贝反而让周期变慢（`4753 → 14077`，**0.34×**），因为 CoralNPU DTCM 是单周期 SRAM 而非多级 cache。Opt2 的真正价值是**可行性兜底**：对于 `64×64`/`128×128×64`（80 KiB > 24 KiB 可用预算）这类放不下的数据，必须先 Tiling 才能编译运行；能放下的小块则应跳过显式搬运拷贝。

#### 跨章节 Live `coral-rvv-sim` RTL 加速汇总

| 章节 / 场景 | 优化前 → 优化后 | 周期 `core_cycles` | 加速比 | 体积 / 备注 |
| --- | --- | --- | --- | --- |
| **Ch06 `01-vector-add`**（`B=128, N=100`） | 标量 `fadd.s` → RVV `vfadd.vv` | `4769 → 819` | **5.82×** | ELF `5636 → 5380 B`（`−256 B`） |
| **Ch07 `03-matmul`**（`16×16×16`, `-Oz`） | 标量 `m,n,k` → RVV `vfmacc.vf`（`CORAL_ENABLE_RVV=1`） | `114051 → 57462` | **1.98×** | `insns 72366→42398`（**−41.4%**），`max_err=0.00e+00` |
| **Ch09 `rvv_vec_acc_bench.c`**（`N=1024`） | `m1` → `m2` → `m4` 多向量累加器 | `4410 → 963 → 583` | **4.58× / 7.56×** | `insns 3102→1186→610`（**−80.3%**） |
| **Ch08 `-ffunction-sections`** | 全量链接 → 按需裁剪（`asin.py` 等） | — | — | ELF 缩减约 **3.4 KiB**（`9788 → 6432 B`） |

#### 中端结构化管线（`CORAL_PIPELINE=structured`）Live RTL 实测与 SliceFusion 优化

在 `compiler-1`（`tutorial-verify @ 579f898286`）中，[TritonToStructuredPass.cpp](../../examples/ch05/TritonToStructuredPass.cpp) + [StandardPipeline.cpp](../../examples/ch05/StandardPipeline.cpp)（新增 `CoralMidEndSliceFusionPass` 与 `LowerMemRefCopyToLoopsPass`）+ `libTritonCoralOpt.a` 已全部编入 `libtriton.so` 并通过 [test_coral_opt_and_dialects_e2e.py](../../examples/ch08/test_coral_opt_and_dialects_e2e.py)（**6/6 PASS**）与 [test_structured_pipeline_rtl.py](../../examples/ch08/test_structured_pipeline_rtl.py) 真实 `@triton.jit` 对比实测：

| 真实 `@triton.jit` 算子 | `direct`（手写 RVV） | `structured`（未开 SliceFusion） | **`structured`（开 SliceFusion）** | **vs `direct`** | **vs 未优化 `structured`** |
| --- | --- | --- | --- | --- | --- |
| **`vec_add_s`**（`N=37, BLOCK=64`） | `448` cyc / `315` ins / `5536 B` | `614` cyc / `455` ins / `6304 B` | **`209` cyc / `119` ins / `5792 B`** | **`2.14×`（−62.2% ins）** | **`2.94×`（−512 B）** |
| **`vec_add_s`**（`N=100, BLOCK=128`） | `819` cyc / `587` ins / `5536 B` | `1130` cyc / `855` ins / `6304 B` | **`365` cyc / `215` ins / `5792 B`** | **`2.24×`（−63.4% ins）** | **`3.10×`（−512 B）** |
| **`fused_chain_s`**（`N=100, BLOCK=128`） | `1476` cyc / `852` ins / `5796 B` | `1741` cyc / `1215` ins / `6564 B` | **`618` cyc / `294` ins / `5796 B`** | **`2.39×`（−65.5% ins）** | **`2.82×`（−768 B）** |

> 全部误差 `err=0.0e+00`；`fused_chain_s` 在真实 `TTIR → tts → linalg.generic` 上验证 **`linalg.generic 4 → 1`** 自动融合。`CoralMidEndSliceFusionPass` 将带掩码的 `linalg.fill` + `insert_slice` + `linalg.generic` + `extract_slice` 重写为直接作用在目标 `memref.subview` 上的 buffer-semantics `linalg.generic`，彻底消除临时 `alloca`、`malloc`、`linalg.fill`、`memref.copy` 和无效尾块计算，再由 `LowerMemRefCopyToLoopsPass` + LLVM 24 自动向量化出高效 RVV 循环。

## 分节目录（按优化主题拆分，每篇约 400–650 行）

| 分节 | 覆盖 Pass（全量无删减 C++ 源码） | 核心收益 |
| --- | --- | --- |
| [8.5a 节：算子融合、DTCM 自动 Tiling 与静态内存复用](05a-opt-fusion-tiling-memory.md) | Pass 1 `CoralElementwiseFusion.cpp` · Pass 2 `CoralDTCMTilingPass.cpp` · Pass 3 `CoralStaticMemoryPlanner.cpp` | 融合 alloc 3→1、工作集 80 KiB→2 KiB（−97.5%）、DTCM 峰值 −50% |
| [8.5b 节：Layout/Packing 外提、软件流水与 RVV 循环交换](05b-opt-layout-pipelining-interchange.md) | Pass 4 `CoralZvtPackingPass.cpp` · Pass 5 `CoralSoftwarePipeliningPass.cpp` · Pass 6 `CoralLoopInterchangePass.cpp` | Transpose DTCM −50%、Zvt `pack` 外提 4×→1×、`vlse32.v` 2→0 |
| [8.5c 节：零 `entry.c` IR 级入口包装与 INT8 QDQ 融合](05c-opt-entry-and-qdq.md) | Pass 7 `CoralKernelEntryPass.cpp` · Pass 8 `CoralQdqFusionPass.cpp` | `.text` 144 B→100 B（−30.6%）、QDQ 输入 DTCM −75% |

## 10. 进阶生态接入：PyTorch `torch.compile` 后端原型与 `FileCheck` lit 回归

### A. `torch.compile(backend=make_coral_backend(policy))`（单核/多核完全解耦）
[examples/ch08/torch_coral_backend.py](../../examples/ch08/torch_coral_backend.py) 演示了如何把 PyTorch FX 图接入 CoralNPU，同时**完全解耦单核与多核**：
- 上层 PyTorch 模型与 `@triton.jit` 算子**一行都不改**；
- 仅切换 `CoralExecutionPolicy(num_cores=1, core_mask=1, tiered_dma=False)` 与 `CoralExecutionPolicy(num_cores=4, core_mask=15, tiered_dma=True)`，即可自动调整 Grid 切分粒度（保证多核下 `grid >= num_cores`）、切换张量存储区域（`sram` vs `dram`）并融合 QDQ Linear；
- 无 PyTorch 环境也可直接跑通内置自检（验证 1 核与 4 核 `max_diff == 0.0`）：

```bash
python3 -B docs/codex/triton-coral/examples/ch08/torch_coral_backend.py
```

### B. 真实 LLVM 24 `FileCheck` 回归集
[examples/lit/coral-optimizations.mlir](../../examples/lit/coral-optimizations.mlir) 用 `--split-input-file` 锁定了 Softmax 融合（`FUSE`）、Transpose 折叠（`FUSE`）和 Zvt `linalg.pack` 外提（`LICM`）的 `FileCheck` 断言，已集成到下方一键验证脚本中自动执行。

---

## 11. 在你的 `triton-coral` 仓库中挂接全部优化 Pass

当你在 `triton-coral` 中完成了第 5–7 章结构化/RVV/Zvt 主线后，可以按以下步骤把 `examples/ch08/passes/` 里的 8 个优化 Pass 与 `libdevice.py` 一次性并入工程：

1. **拷贝源码**：将 `examples/ch08/passes/CoralOptPasses.h` 放到 `third_party/coral/include/Transforms/CoralOpt/`，将其余 10 个 `.cpp` 放到 `third_party/coral/lib/Transforms/CoralOpt/`；把 `examples/ch08/libdevice.py`、`flaggems_adapter.py`、`torch_coral_backend.py` 复制到 `third_party/coral/backend/`，把 `examples/ch08/coral_libm.c` 与 `abi_v4_table.h` 复制到 `third_party/coral/backend/runtime/`。
2. **CMake 注册**：在 `third_party/coral/lib/Transforms/CoralOpt/CMakeLists.txt` 加入本章的 8 个 `.cpp` 文件（若同步接入第 9 章 4 个工业 Pass，则共 10 个 `.cpp` 文件），并确认链接 `MLIRTensorTilingInterfaceImpl`、`MLIRBufferizationAllExtensions`、`MLIRMathToLibm`、`MLIRAffineToStandard`。
3. **`triton_coral.cc` 暴露 Pass 开关**：依次注册 `add_qdq_fusion`、`add_elementwise_fusion`、`add_dtcm_tiling`、`add_zvt_packing`、`add_loop_interchange`、`add_static_memory_planner`、`add_software_pipelining`、`add_kernel_entry`，并在 `CoralBackend.get_module_map()` 返回 `{"triton.language.extra.libdevice": libdevice}`。
4. **链接 `libcoral_math.a`**：在 `compiler.py::make_elf()` 中用 `-ffunction-sections -fdata-sections -fno-builtin` 编译 `coral_libm.c`，并通过 `ld.lld --gc-sections` 静态裁剪未调用的数学函数，保证 ITCM 始终低于 8 KiB。

## 12. 一键编译验证与前后数据复现

在教程仓库根目录运行 [examples/ch08/check_optimizations.py](../../examples/ch08/check_optimizations.py)，它会一次性完成：
1. 用锁定 LLVM 24 `clang++ -std=c++20 -Wall -Wextra -Werror` 编译校验 `examples/ch08/passes/` 下全部 **10 个 C++ Pass 源文件（共 12 个 Pass，含本章 8 个 + 第 9 章 4 个）**；
2. 用 `mlir-opt` + `mlir-translate` + `opt` + `llc` + `llvm-size`（`riscv32`）逐一跑通上述 **8 组优化前/后实验与 `FileCheck` 回归**并断言全部收益成立：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py   --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install"
```

预期输出：

```text
PASS C++ passes (-Wall -Wextra -Werror): CoralAscendOptPasses.cpp, CoralDTCMTilingPass.cpp, CoralElementwiseFusion.cpp, CoralKernelEntryPass.cpp, CoralLoopInterchangePass.cpp, CoralLoopPtrCarryPass.cpp, CoralQdqFusionPass.cpp, CoralSoftwarePipeliningPass.cpp, CoralStaticMemoryPlanner.cpp, CoralZvtPackingPass.cpp
PASS Opt1 Fusion: allocs 3->1, DTCM 3072B->1024B, generics 3->1, RV32 insns 87->66
PASS Opt2 DTCM Tiling: working set 81920B->2048B (-97.5%), loops=3
PASS Opt3 Static Memory Reuse: DTCM 16384B->8192B (-50.0%), malloc calls 4->0, RV32 insns 90->63
PASS Opt4 Layout/Packing: transpose DTCM 8192B->4096B (allocs 2->1, RV32 insns 103->80), Zvt linalg.pack LICM hoisted (4x->1x)
PASS Opt5 Software Pipelining: steady-state starts with compute (fmul.s	fa5, fa0, fa5) before next prefetch (insns 10->16 incl. prologue/epilogue)
PASS Opt6 Loop Interchange: vlse32.v 2->0, vle32.v 0->2, RV32V insns 70->60
PASS Opt7 IR KernelEntry Inlining: .text 144B->100B, insns 37->26, calls 1->0
PASS Opt8 QDQ Fusion + FileCheck lit: input DTCM 4096B->1024B (-75.0%), FileCheck(FUSE + LICM)=PASS
```

### 复现真实 `coral-rvv-sim` Verilator RTL 成对周期对照

在已部署 `llvm-zvt/install` 与 `coral-sim/bin/coral-rvv-sim` 的验证机上，直接运行（`579f898286` 已支持自动探测 sibling 目录，无需手动导出环境变量）：

```bash
.venv/bin/python3 -B third_party/coral/unittest/L08/bench_opt_passes_rtl.py
.venv/bin/python3 -B third_party/coral/unittest/L08/test_coral_opt_and_dialects_e2e.py
.venv/bin/python3 -B third_party/coral/unittest/L08/test_structured_pipeline_rtl.py
```

> **挂接建议**：等你的主线后端跑通第 5 章（[5.6 节](../ch05-structured-tts/06-converge-structured.md)）与第 7 章（[7.2 节](../ch07-matrix-zvt/02-coral-dialect.md)）后，即可按需把 `examples/ch08/passes/` 中的全部 10 个 C++ Pass 源文件（共 12 个 Pass，含 `CoralOptPasses.h`）直接并入 `third_party/coral/lib/Transforms/CoralOpt/`，后续进入片外分层存储与物理多核阶段时，可结合 [12.2 节](../ch12-multicore-memory/02-profiling-baseline.md) 的设备 `mcycle`/`minstret` 计数器做硬件周期级对照。

下一章作为**官方单核 CoralNPU 的生产级优化收官章**，横向对标 FlagTree（SpacemiT）与 Triton-Ascend，以全量无删减代码补齐中端避坑、RVV 向量累加/LMUL（−80.8%）、Zvt `mmt4d`、DTCM 压峰与静态 Roofline 代价模型：**[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)**。

### 完整头文件 `CoralOptPasses.h`

对应 [examples/ch08/passes/CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h)（全部 12 个 `CoralOpt` Pass 统一创建与注册声明）：

```cpp
#ifndef CORAL_OPT_PASSES_H
#define CORAL_OPT_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include <cstdint>
#include <memory>
#include <string>

namespace mlir::coral {

// 全部 12 个 CoralNPU MLIR 编译优化 Pass 构造接口：
//   - Ch05–Ch08 主线单核优化（8 个）：QDQ / Fusion / DTCM Tiling / Zvt Packing /
//     Loop Interchange / Static Memory Planner / Software Pipelining / KernelEntry
//   - Ch09 工业 NPU 实战模式扩展（4 个）：FlagTree Canonicalize / SinkI1Producers /
//     AutoBlockify / AllocMultiCache
std::unique_ptr<Pass> createCoralQdqFusionPass();
std::unique_ptr<Pass> createCoralLoopPtrCarryPass();
std::unique_ptr<Pass> createCoralSinkI1ProducersPass();
std::unique_ptr<Pass> createCoralAutoBlockifyPass(int64_t numCores = 4);
std::unique_ptr<Pass> createCoralAllocMultiCachePass(int64_t numSlots = 2);
std::unique_ptr<Pass> createCoralElementwiseFusionPass(int64_t tileM = 16, int64_t tileN = 16);
std::unique_ptr<Pass> createCoralDTCMTilingPass(int64_t dtcmBudgetBytes = 24 * 1024,
                                                int64_t rvvVlenBits = 128,
                                                bool doubleBuffered = false);
std::unique_ptr<Pass> createCoralZvtPackingPass(int64_t innerM = 16,
                                                int64_t innerN = 16,
                                                int64_t innerK = 4);
std::unique_ptr<Pass> createCoralLoopInterchangePass();
std::unique_ptr<Pass> createCoralStaticMemoryPlannerPass(int64_t dtcmBudgetBytes = 24 * 1024);
std::unique_ptr<Pass> createCoralSoftwarePipeliningPass();
std::unique_ptr<Pass> createCoralKernelEntryPass(std::string targetKernelName = "",
                                                 bool withContext = true);

// 注册全部 12 个优化 Pass 到 triton-opt / mlir-opt CLI（--coral-* 命令行开关）。
inline void registerCoralOptPasses() {
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralQdqFusionPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralLoopPtrCarryPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralSinkI1ProducersPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralAutoBlockifyPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralAllocMultiCachePass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralElementwiseFusionPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralDTCMTilingPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralZvtPackingPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralLoopInterchangePass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralStaticMemoryPlannerPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralSoftwarePipeliningPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralKernelEntryPass(); });
}

} // namespace mlir::coral

#endif // CORAL_OPT_PASSES_H
```

---

## 导航

- 上一节：[8.4 节：补齐 FP16 点积与官方矩阵工作负载](04-fp16-dot-and-attention.md)
- 下一节：[8.5a 节：算子融合、DTCM 自动 Tiling 与静态内存复用（Pass 1–3）](05a-opt-fusion-tiling-memory.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
