# 8.2 节：单核累计验收、ABI v4 变长参数与 FlagGems 算子适配

## 1. 入口与出口

`S9-04` 依赖已完成的单核矩阵 `S8-04` 和类型/算子扩展 `S9-03`。本章使用 core0、共享 SRAM 和核内暂存。先签核 G9，再做第 10 章的单核 DMA，随后进入物理多核。

## 2. 列出固定版本的单核覆盖项

先用 [single_core_inventory.py](../../examples/single_core_inventory.py) 从当前构建读取 `triton.language` 的公开 API。脚本核对导入位置和语言源码所属的 Git 提交，把每个名字写入清单。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/single_core_inventory.py" \
  --repo "$CORAL_REPO" --output "$CORAL_TEST_OUT/single-core-api.json"
```

`registered` 说明已有用例 ID，`pending` 提醒继续登记。实际通过状态以设备报告为准。映射保存在 `examples/coverage_config.json` 的 `single_core_api_cases`，由 `examples/check_docs.py` 验证它们属于 G9 的覆盖表。每次增加算子，补上运行模式、合法 dtype/layout、资源边界和设备证据。先用小 kernel 定位问题，再挑出固定版本 `python/test/unit/language/test_core.py`、`test_tensor_descriptor.py` 和 `python/test/unit/runtime/test_launch.py` 中可移植的用例，用 Coral 运行它们。遇到测试依赖 CUDA buffer 或设备能力查询时，适配测试的设备和数据搬运入口，保留 kernel、输入及断言。

| 情况 | G9 如何验收 |
| --- | --- |
| 可移植且可在 core0 实现 | 用硬件指令或语义等价的设备软件路径实现，按相同数值、地址与副作用规则验证。缺实现或缺设备证据都保留在待补清单。 |
| 接口绑定其他厂商，或实例超出已明确的设备契约 | 记录触发条件、目标约束和诊断用例。普通 descriptor 可用 core0 访存验收，CUDA 专用汇编按 Coral 目标诊断。 |
| 需要真实跨核并发 | 在多核阶段验证跨核作用域、共享争用与进展。单 program 原子和核内同步仍在 G9 验收。 |

## 3. 按组合核销

逐行核对 [单核语法与指令覆盖表](#单核语法与指令覆盖表)。每个承诺组合记录 API、dtype、形状/布局、目标配置、AOT/JIT、原生或软件路径及对应证据。针对越界、坏 ABI、非法形状和不支持组合，保留明确的诊断和启动状态。类目表中的待补项需要相应证据才能核销。

同时核对数值及状态：整数边界用精确值，浮点用操作规定的误差或位模式；mask 用访存轨迹；RVV/Zvt 用指令与执行区间。记录编译选项、ELF、装载和回读。每个真实证据与当前生成的 kernel 对应。

在实现或扩展这些组合后，把对应验收用例登记到覆盖表，然后移除 `examples/coverage_config.json` 中该条 `single_core_pending`。如果任一待补项仍存在，即使当前全部回归通过，G9 仍显示 `INCOMPLETE`。


当前交付可以分别跑 [7.4](../ch07-matrix-zvt/04-single-core-matrix.md) 的编译检查和 [8.3](03-softmax-dropout-layernorm.md#3-编译与测试) 的宿主参考。下面的 G9 命令需要真实执行适配器。适配器应复用 [2.6 节](../ch02-scalar-single-core/06-single-core-execution.md) 的执行读回闭环与 [4.1 节](../ch04-jit-runtime/01-driver-dispatch.md) 的 `runtime_elf.py` 装载与 JIT dispatch。

### 单核语法与指令覆盖表

从 S2 开始逐组合登记实际支持情况，在 G9 收口。对每项记录标准 Triton API、dtype、形状/布局、目标配置、AOT/JIT、原生指令或软件 lowering，以及试验位置。当前表是首批用例索引。G9 还要求逐项核对固定前端的公开 API。合法且可用 core0 保持语义的组合需要实现并执行，超出设备契约的组合需记录具体原因和诊断。固定 SDK、RTL 和目标特征，按承诺组合核销。ISA 中独立的启动/CSR 行为用固件或指令测试，Triton 暴露的操作以源码及实际执行验收。

| 语法或功能 | 类型与合法组合 | 设备及执行模式 | 实现路径 | 首批标准用例 | 验收边界与待补检查 |
| --- | --- | --- | --- | --- | --- |
| 签名、Grid 与启动 | v2 的 ptr+i32；v3 的三指针/六标量；一至三维 Grid | core0 \| AOT / JIT | 共享签名与坐标；RV32 入口 | S2.abi-grid-tail、S2.grid.3d、S3.abi-v3.jit、S3.abi-v3-order、S3.abi-v3-order.jit | 检查 runtime 参数、constexpr、缓存、零工作和 ABI 超量诊断。 |
| 张量访存和布局 | i32 基础；连续及非紧密 stride；原地、mask/other | core0 \| AOT / JIT | TTIR→SCF / TTS / Linalg→LLVM | S2.other、S2.inplace、S2.mask.n0.b16、S4.stride-broadcast.jit | 全假 mask 检查实际访问；补对齐、地址溢出与合法别名边界。 |
| 形状与控制流 | 广播、reshape/transpose；constexpr；动态 for/while/if | core0 \| AOT / JIT | Tensor / Linalg / SCF | S4.transpose.jit、S4.while.0、S9.shape.join-cat、S9.shape.join-cat.jit | 检查循环携带、零迭代、形状变换、JIT helper 和坏形状诊断。 |
| 整数与位运算 | 已约定的有符号/无符号位宽；逐项登记宽整数、转换和移位 | core0 \| AOT / JIT | RV32IMF / RVV 或软件展开 | S1.wrap、S2.constexpr.1 | 补各承诺位宽的符号、截断、回绕和移位边界；宽整数与设备指针宽度独立。 |
| 浮点、转换与数学 | FP32 基础运算、BF16 load/widen；其他格式与数学函数逐项登记 | core0 \| AOT / JIT | RV32F 或设备端软件 lowering | S9.fp32、S9.bf16.jit、S9.fp32-ieee-add、S9.fp32-ieee-add.jit | FP32 的 ±0、±Inf、NaN 与最小次正规数已有按位用例。各承诺数学函数、舍入及 FMA/归约精度仍需专门证明。 |
| 向量归约、扫描与排序 | i32；BLOCK 超 VLEN、尾块、并列和极值 | core0 \| AOT / JIT | Vector→RVV；排序选择算法 | S5.reduce_sum.n1000、S5.argmax.n5、S5.scan.jit、S9.sort、S9.sort.jit、S9.scan-max.forward、S9.scan-max.forward.jit、S9.scan-max.reverse、S9.scan-max.reverse.jit、S9.scan-max.bad-axis、S9.histogram.masked、S9.histogram.masked.jit | 精确核对整数与并列规则；声明 RVV 的用例绑定执行区间内的指令轨迹。 |
| 间接访存与张量 gather | i32 指针间接读写；二维 tl.gather axis=0/1 与不支持 axis 诊断 | core0 \| AOT / JIT | 设备端索引与访存 | S9.gather、S9.scatter.jit、S9.tensor-gather.axis0、S9.tensor-gather.axis0.jit、S9.tensor-gather.axis1、S9.tensor-gather.axis1.jit、S9.tensor-gather.bad-axis | 张量 gather 检查索引所在轴和结果形状。间接地址还要补重复索引、无效 lane 与越界。 |
| 矩阵与指令状态 | INT8→INT32，16×16×32 / 17×19×35；FP16、BF16、dot_scaled 分别登记 | core0 \| AOT / JIT \| Zvt | tt.dot→Linalg / tile→Zvt | S8.dot.16x16x32.mask1、S8.dot.17x19x35.mask1.jit、S8.state-reload.jit | 核对 M/N/K 边界、布局、scratch 和同会话 RVV/Zvt；拒绝未经验证的签名与精度。 |
| 单 program 原子 | i32 add，返回旧值并更新；逐项登记原子操作和内存序 | core0 \| AOT / JIT | 声明并验证设备原子路径 | S9.atomic-add、S9.atomic-add.jit、S9.atomic-cas.hit、S9.atomic-cas.hit.jit、S9.atomic-cas.miss、S9.atomic-cas.miss.jit | 单 program 原子、内存序和核内同步在 core0 验收。跨核竞争和进展在多核验收。 |
| descriptor 与目标专用接口 | shape/stride/padding；内联汇编和特定目标 API 各自列项 | core0 \| 前端 / 设备 | 合法访存、软件端实现或诊断 | S9.descriptor.zero-padding、S9.descriptor.zero-padding.jit、S9.descriptor.bad-stride | 可移植 descriptor 用 core0 访存验收。目标专用接口分别登记约束和诊断。 |
| 装载、资源与恢复 | ITCM/DTCM 栈、参数和 scratch；地址及会话界限 | core0 \| 主机断言 / RTL | 静态链接、加载器与控制固件 | S1.reload、S1.bad-abi、S8.reject-v2 | 补无 DMA 的容量、trap、超时及重用用例；记录源码到指令与回读的证据链。 |

六项 S9 基础扩展样例在 G5 后可以单独运行。已验收模式可通过 `--capabilities` 提前纳入累计回归，从 G9 起 AOT/JIT 基础样例自动纳入。`--list` 和 `--emit-only` 用来核对用例集合及请求。完整 `--stage S9 --cumulative` 附带 `g9.json`，逐行列出本次尚缺的用例和 `examples/coverage_config.json` 中的 `single_core_pending`。需要判断能否进入多核时加 `--require-g9`。只有本轮所需用例通过、且登记的待补项已逐项对应新证据并清空，才返回 G9 通过。普通累计运行仍可用于逐步开发。

## 4. 执行累计用例

[8.1 的 RV32 参考回归](01-type-op-extension.md#运行扩展算子的参考源码) 先定位具体类型和算子的问题。达到 G9 需要运行下列正式累计回归，`g9.json` 记录所有已关闭和仍缺证据的语义项。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S9 --cumulative --list
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S9 --cumulative --require-g9 \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g9-single-core"
```

用实际运行打印的 `Evidence:` 路径作为参数，把下面保存为 `/tmp/coral-check-g9.py`。它逐项列出仍需补的设备用例和能力，再用退出码表达门禁状态。

```python
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
for item in report["coverage"]:
    if item["status"] != "pass":
        print(item["coverage"], item["missing_cases"], item["pending"])
raise SystemExit(report["status"] != "pass")
```

```bash
python3 /tmp/coral-check-g9.py "$report_dir/g9.json"
```

`report_dir` 设为该次运行的 `Evidence:` 目录。确认选择结果包含单核矩阵、RVV/Zvt 同会话和扩展语法的 AOT/JIT。新覆盖项有代表测试和对应证据后，再关闭它的待补记录。`--list` 只检查用例集合。完整执行会保存 `g9.json`。逐行检查 `missing_cases` 和 `pending`。`--require-g9` 在任一项未关闭时返回非零。通过后进入 [ch10 core0 多级存储](../ch10-single-core-memory/01-region-resource-model.md)。

实现练习见 [6.4 官方 Vector Add（标量/RVV）](../ch06-vector-rvv/04-official-vector-add-rvv.md)、[8.3 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md) 和 [8.3 FP16 点积与 Attention](04-fp16-dot-and-attention.md)。完成各自的构建、数值和设备断言后回到本节验收。

## 5. 用官方 python/tutorials 交叉检查

对本地 `3077efcb0d` 的 `python/tutorials` 清点得到 11 篇标准 Triton 教程和 14 篇 Gluon 教程，`gluon/conftest.py` 是测试配置。G9 验收固定版本中可移植的单核语义。G7 在此基础上验收 core0 的多级存储和 DMA。一篇教程可以包含多个不同契约的路径，每条路径分别登记。

| 官方教程 | 可作为 Coral 用例的部分 | 正式接入仍要解决的问题 |
| --- | --- | --- |
| 01 Vector Add | FP32 加法、空 Grid、跨 block 尾部、保护区 | 已由第 2.4–3.1 主线原生覆盖，[6.4 节](../ch06-vector-rvv/04-official-vector-add-rvv.md)（`--mode scalar` 学完第 4 章即可提前跑，`--mode rvv` 在第 6 章验收）直接核对 BLOCK 64/128 的真实 ELF 与数值结果。 |
| 02 Fused Softmax | 长度 1、非 2 的幂、带 padding 的行、多个逻辑 program 处理不同的行 | `expf` 已在 [8.1 节](01-type-op-extension.md) 收口到 `libcoral_math.a`，[8.3 节](03-softmax-dropout-layernorm.md) 提供行归约与验证闭环；宿主的 SM/warp/寄存器估算由本节 `flaggems_adapter.py` 替换为 Coral DTCM 配置。 |
| 03 Matrix Multiplication | FP16 输入、FP32 累加、FP16 输出、融合激活及 M/N/K 尾块 | INT8 Zvt 不能替代 FP16 签核；[8.5 节](04-fp16-dot-and-attention.md) 已给出 `HalfMatmul.c` FP16 软件路径并接入 `coral.tile_mma`，待补设备端全量 RTL 回归与 FP8 契约登记。 |
| 04 Low-memory Dropout | 显式 mask、Philox seeded dropout、不同 block 划分下同 seed 的一致性 | 需要 FP32 除法、比较/select、32 位乘积的高位和随机数转换；核对同一 seed/offset 的输出。 |
| 05 Layer Norm | 前向 mean/rstd/输出、列尾部和常量输入；后向分段归约 | 9 指针超 v3 上限问题已在本节 [ABI v4 变长参数表](#6-对接-flagtree--flaggems-算子库) 解决（或拆分为两阶段无锁规约）；仍需补齐跨核原子 CAS/exchange 与两个反向 kernel 的真实设备回归。 |
| 06 Fused Attention | 先用 FP16、普通指针创建 descriptor、关闭 warp specialization、核对在线 softmax；可独立测反向预处理 | 扩展 FP16 dot、descriptor 的 stride/padding 和 DTCM 分块，分别测 causal、非 causal 与完整反向。FP8 输出及专用 warp 路径单独登记。 |
| 07 Extern Functions | 用 Coral 数学库实现 `asin`，验证符号解析、定义域和误差 | 按 [8.1 节](01-type-op-extension.md) 接入 `libdevice.py`（`asin -> asinf`）+ `ExternElementwiseLowering` + `libcoral_math.a`（`--gc-sections`）。 |
| 08 Grouped GEMM | 普通指针表分支，支持不同问题尺寸与 leading dimension | 把指针表内容转换成合法设备地址，验证端序、位宽与范围；FP16 dot 和 TMA 各自验证。 |
| 09 Persistent Matmul | 保留指针版循环和 tile 分派，用逻辑 worker 数代替 GPU SM 计数 | 核对 tile 不重不漏，另处理 autotune、descriptor。TMA、CLC、2-CTA 有各自硬件契约。 |
| 10 Block Scaled Matmul | 独立建立 FP4/FP8 解包、E8M0 scale 广播和 `dot_scaled` 数值参考 | 需单独实现格式、舍入、资源上界。CDNA4 MFMA、NVIDIA MMA/TMA 和 cuBLAS 基准各需要目标适配。 |
| 11 Programmatic Dependent Launch | `USE_GDC=False` 的同一向量 kernel | `USE_GDC=True` 依赖 CUDA grid dependency 及提前启动。串行提交可以验证相同最终结果，提前启动及进展语义要单独定义与验收。 |

Gluon 01–02 可作为未来显式 layout 的可移植入口，需先接 Gluon 前端与 lane/register 布局转换。03–14 分别涉及 NVIDIA `cp.async`、TMA/mbarrier、WGMMA、TCGen05/TMEM、warp specialization、CLC、im2col 或多 CTA。报告按文件列出目标依赖。Coral 的 DMA、RVV、Zvt 可以承载相应算法，复刻厂商指令接口和多 CTA 同步属于独立工作。

### 官方算子的编译盘点与执行证据

在 [下面的官方源码检查命令](#运行新增的官方源码测试) 传入 `--probe-all-coral`，逐个检查清单里的正式后端编译。报告的 `coral_compile` 会记录 `compile-failed`、`invalid-elf` 或 `elf-only`。每个 ELF 对应一个精确的 dtype、shape 和路径。实际 QEMU 回读的子集按 [8.3 的单核测试](03-softmax-dropout-layernorm.md#先接通官方显式-mask-dropout) 另行核对。设备验收继续使用上面的 G9 命令。

### 运行新增的官方源码测试

从教程仓库根目录执行。脚本只加载原文件中的 kernel 和显式列出的 JIT helper；原始 kernel 的源码和行号保留。这样可以在 WSL 走编译前端，无需运行教程顶层的 Torch 分配、autotune 和 benchmark。

```bash
cd "${CORAL_DOCS:-$PWD}"
repo="${CORAL_WORKSPACE:-$HOME/work/coral}/triton-coral"
py="$repo/.venv/bin/python"
examples="$PWD/docs/codex/triton-coral/examples"
"$py" -B "$examples/tutorial_gallery.py" --repo "$repo" \
  --output /tmp/coral-gallery --probe-all-coral
```

打开 `gallery.json`，报告记录每个教程的 SHA256、19 组验证成功的 TTIR 特化及实际使用的前端。矩阵/注意力部分使用离线 CUDA 前端，scaled dot 使用离线 HIP 前端。GDC 开关各生成一份 IR，关闭时应无 `tt.grid_dependency_*`，开启时应保留 wait 和 launch。`--probe-all-coral` 用实际 Coral 后端尝试编译全部 19 项。对输出的 ELF 保留对应组合，对编译失败保留诊断。QEMU 回读和 Coral 设备回读另存证据。

安装 NumPy 后可运行 26 项 CPU 数值测试。它使用原 kernel 和同进程的独立数值参考。用独立计算做断言，覆盖 softmax 行和为一、尾部 padding、dropout seed/分段一致性、LayerNorm 统计量、FP16 矩阵的 K 尾块以及 attention 反向预处理。

```bash
"$py" -B "$examples/gallery_reference.py" --repo "$repo" \
  --output /tmp/coral-gallery/numerical.json
```

这些报告用于构建后续正式验收用例。推进时按 `FP32 add → softmax/dropout → LayerNorm fwd → FP16 dot → attention/grouped/persistent` 的依赖顺序补实现，对同一源 kernel 保存真实设备的 LLVM IR、ELF、AOT/JIT 读回和地址范围。对 backward 原子和厂商专用分支单独添加诊断及设备检验。第 10 章还要验证同一已验收 kernel 在不同位置的搬运和回写。

## 6. 对接 FlagTree / FlagGems 算子库

对接算子库时，先固定算子库版本与算子清单。按算子、dtype、形状布局和前向或反向登记，运行设备回归后再用实际通过数计算覆盖率。

### A. 三项软件侧适配补齐（均已验证）

1. **ABI v4 变长参数表（突破 v3 的 8 指针 / 12 标量上限）**：
   - 完整头文件见 [examples/ch08/abi_v4_table.h](../../examples/ch08/abi_v4_table.h)（已通过 RV32 `clang -Wall -Wextra -Werror` 9 指针入口编译验证）。
   - `NcKernelArgsV4`（56 字节定长头）保持 `program_id[0..2]`（字节偏移 8）、`grid[0..2]`（字节偏移 20）和 `done`（字节偏移 44）与 v2/v3 完全一致，使 Ch03 的 `ContextFieldLowering` **零修改直接复用**；同时以 `bindings_ptr` / `scalars_ptr` 指向连续参数表，彻底解除 9 指针 LayerNorm backward 等算子的形参个数限制。
2. **DTCM 感知的调优配置与 ABI 自动选择（[examples/ch08/flaggems_adapter.py](../../examples/ch08/flaggems_adapter.py)）**：
   - FlagGems 默认 autotune 表面向大显存 GPU（如 `BLOCK_SIZE=4096`、`num_warps=4/8`），直接跑在 32 KiB DTCM 上会溢出。
   - `flaggems_adapter.py` 提供 `CoralTargetConfig`、`clamp_block_size()`（按 32 KiB DTCM 可用预算自动裁剪为最大合法 2 的幂并固定 `num_warps=1`）和 `select_abi_version()`（自动在 v2 → v3 → v4 间切换）。
3. **PyTorch / FlagTree 后端分发层**：
   - 复用 [4.1 节](../ch04-jit-runtime/01-driver-dispatch.md) 的 `CoralDriver` 与 `CoralBackend`，将 `get_active_torch_device()` 与设备张量封装接到 FlagTree 的插件注册规范，即可把上层 FlagGems Python 算子直接分发到 Coral 编译与执行链路。

```bash
# 运行 FlagGems 适配器自检（验证 ABI v2/v3/v4 自动选择与 32 KiB DTCM 块裁剪）
python3 -B docs/codex/triton-coral/examples/ch08/flaggems_adapter.py
```

### B. 固定硬件边界下的纯软件应对策略汇总

| 固定硬件边界 | 编译器与运行时侧纯软件应对方式 |
| --- | --- |
| **ITCM 8 KiB** | `make_elf()` 对 `libcoral_math.a` 开启 `-ffunction-sections` + `ld.lld --gc-sections`，仅链接本次 kernel 实际调用的函数，并控制循环展开；若仍吃紧，可按 [8.5 节](05-single-core-optimizations.md#8-优化七零-entryc-的-ir-级裸机入口包装与内联coralkernelentrypasscpp) 启用 IR 级 `CoralKernelEntryPass`（或按 [12.2 节](../ch12-multicore-memory/02-profiling-baseline.md#6-进阶优化入口层内联与-ir-级包装thinlto-与-coralkernelentrypass) 开启 ThinLTO）。 |
| **DTCM 32 KiB** | 用 `clamp_block_size()` 缩小单块尺寸，大张量交由 [第 10 章 `coral_mem`](../ch10-single-core-memory/03-dma-ordering-visibility.md) 显式 DMA 切块进出 DTCM。 |
| **无原生 FP16/超越指令** | 超越函数经 `ConvertMathToLibmPass` + `libdevice.py` 收口到 [8.1 节 `libcoral_math.a`](01-type-op-extension.md)；FP16 点积经 [7.2 节 `coral.tile_mma`](../ch07-matrix-zvt/02-tile-representation.md) 路由到 `HalfMatmul.c` 软件基线。 |
| **9+ 指针形参算子** | `select_abi_version()` 自动切入 `NcKernelArgsV4` 变长参数表；锁式反向若目标不支持跨核原子则拆分为两阶段无锁规约。 |

### C. 8 KiB ITCM 实测 `.text` 体积预算表（锁定 LLVM 24 RV32IMF）

很多开发者担心 8 KiB ITCM 装不下数学库和融合算子。下面是用锁定 LLVM 24 工具链（`--target=riscv32-unknown-elf -march=rv32imf_zicsr -mabi=ilp32 -mno-relax`，含 `start.S`、`link.ld` 的 256B 对齐以及 [coral_libm.c](../../examples/ch08/coral_libm.c) + [PortableWorkloadLeaves.c](../../examples/ch08/PortableWorkloadLeaves.c)）实测 `llvm-size` 得到的 `.text` 字节数对照：

| 代表算子 | `-O2` + `--gc-sections`（推荐） | `-O2` 不带 `--gc-sections` | `-Os` 不带 `--gc-sections` | 占 8 KiB ITCM 比例（推荐配置） |
| --- | :---: | :---: | :---: | :---: |
| `scalar_add` | **256 B** | 5120 B（62.5%） | 3584 B | **3.1%** |
| `fp32_vector_add` | **256 B** | 5120 B（62.5%） | 3584 B | **3.1%** |
| `layernorm`（2-pass + `sqrtf`） | **512 B** | 5376 B（65.6%） | 3840 B | **6.3%** |
| `fused_softmax`（调 `expf`） | **768 B** | 5376 B（65.6%） | 3584 B | **9.4%** |
| `gelu`（调 `erff`） | **768 B** | 5120 B（62.5%） | 3584 B | **9.4%** |
| `fp16_matmul`（调 `coral_dot_f16_f32`） | **768 B** | 5120 B（62.5%） | 3584 B | **9.4%** |

> **关键结论**：
> 1. **必须开启 `-ffunction-sections` + 静态库归档 + `ld.lld --gc-sections`**：如果不裁剪，整包链接 `coral_libm.o` + `PortableWorkloadLeaves.o` 就会直接吃掉 **5.1–5.4 KiB（>65% ITCM）**，稍加循环展开就会报 `section '.text' will not fit in region 'ITCM'`。
> 2. **开启裁剪后空间极其充裕**：单个融合算子（含 `expf`/`erff`/`sqrtf` 或 FP16 点积叶函数）仅占 **512–768 B（<10% ITCM）**；若超复杂算子仍逼近 8 KiB，可依次启用 `-Os`、`-fno-unroll-loops`，以及 [12.2 节](../ch12-multicore-memory/02-profiling-baseline.md#6-进阶优化入口层内联与-ir-级包装thinlto-与-coralkernelentrypass) 的 ThinLTO / `CoralKernelEntryPass`。

下一节在 FP32 路线接入 Softmax、Dropout 与 LayerNorm：[8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md)。

## 完整的 ABI v4 设备头文件

在设备 runtime 中加入这份头文件。设备入口只在版本、大小和记录类型通过检查后读取变长参数表。第 4 章的 v2/v3 路径保留各自的入口与验证用例。

```c
#ifndef CORAL_ABI_V4_TABLE_H
#define CORAL_ABI_V4_TABLE_H

#include <stddef.h>
#include <stdint.h>

/* ABI v4（可扩展参数表协议）：
 * 解决 FlagGems / 官方教程中超过 v3 容量上限（8 指针 + 12 标量）的多参数算子
 * （例如 05-layer-norm.py 锁式反向需要 9 个指针形参）。
 *
 * 布局兼容约定：
 * - word 0..7 (byte 0..31)：与 ABI v2/v3 完全一致！
 *     abi (0), size (4), program_id[0..2] (8..16), grid[0..2] (20..28)
 *   因此 Ch03 的 ContextFieldLowering（offset word 2 / word 5）零修改直接复用！
 * - bindings_ptr / scalars_ptr 指向紧随其后（例如 DTCM 0x10040 起）或共享 SRAM 中的
 *   连续 uint32_t 数组，支持任意数量的指针与标量形参。
 */
#define NC_KERNEL_ABI_V4 4u

typedef struct {
  uint32_t abi;           /* 固定为 NC_KERNEL_ABI_V4 (4) */
  uint32_t size;          /* 固定为 sizeof(NcKernelArgsV4) == 56 */
  uint32_t program_id[3]; /* byte 8..16（与 v2/v3 偏移完全一致） */
  uint32_t grid[3];       /* byte 20..28（与 v2/v3 偏移完全一致） */
  uint32_t core_id;       /* byte 32 */
  uint32_t binding_count; /* byte 36：实际指针参数个数（无 8 上限） */
  uint32_t scalar_count;  /* byte 40：实际 32 位标量参数个数（无 12 上限） */
  uint32_t done;          /* byte 44：完成槽设备地址（与 v3 偏移一致） */
  uint32_t bindings_ptr;  /* byte 48：uint32_t[binding_count] 设备地址 */
  uint32_t scalars_ptr;   /* byte 52：uint32_t[scalar_count] 设备地址 */
} NcKernelArgsV4;

_Static_assert(sizeof(NcKernelArgsV4) == 56, "unexpected v4 header size");
_Static_assert(offsetof(NcKernelArgsV4, program_id) == 8, "v4 program_id offset drift");
_Static_assert(offsetof(NcKernelArgsV4, grid) == 20, "v4 grid offset drift");
_Static_assert(offsetof(NcKernelArgsV4, done) == 44, "v4 done offset drift");

/* 辅助读取函数：供 entry_codegen.py 在 ABI v4 下生成的 kernel_entry() 使用。 */
static inline uint32_t coral_v4_binding(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->bindings_ptr;
  return table[index];
}

static inline uint32_t coral_v4_scalar(const NcKernelArgsV4 *args, uint32_t index) {
  const uint32_t *table = (const uint32_t *)(uintptr_t)args->scalars_ptr;
  return table[index];
}

#endif /* CORAL_ABI_V4_TABLE_H */
```

---

## 导航

- 上一节：[8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子](01-type-op-extension.md)
- 下一节：[8.3 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](03-softmax-dropout-layernorm.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
