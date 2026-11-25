# 8.2 节：完成单核语法与指令的累计验收

## 1. 入口与出口

`S9-04` 依赖已完成的单核矩阵 `S8-04` 和类型/算子扩展 `S9-03`。本章使用 core0、共享 SRAM 和核内暂存。先签核 G9，再做第 9 章的单核 DMA，随后进入物理多核。

## 2. 列出固定版本的单核覆盖项

先用 [single_core_inventory.py](../../examples/single_core_inventory.py) 从当前构建读取 `triton.language` 的公开 API。脚本核对导入位置和语言源码所属的 Git 提交，把每个名字写入清单。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/single_core_inventory.py" \
  --repo "$CORAL_REPO" --output "$CORAL_TEST_OUT/single-core-api.json"
```

`registered` 说明已有用例 ID，`pending` 提醒继续登记。实际通过状态以设备报告为准。映射保存在 `plan.json` 的 `single_core_api_cases`，由 `check_plan.py` 验证它们属于 G9 的覆盖表。每次增加算子，补上运行模式、合法 dtype/layout、资源边界和设备证据。先用小 kernel 定位问题，再挑出固定版本 `python/test/unit/language/test_core.py`、`test_tensor_descriptor.py` 和 `python/test/unit/runtime/test_launch.py` 中可移植的用例，用 Coral 运行它们。遇到测试依赖 CUDA buffer 或设备能力查询时，适配测试的设备和数据搬运入口，保留 kernel、输入及断言。

| 情况 | G9 如何验收 |
| --- | --- |
| 可移植且可在 core0 实现 | 用硬件指令或语义等价的设备软件路径实现，按相同数值、地址与副作用规则验证。缺实现或缺设备证据都保留在待补清单。 |
| 接口绑定其他厂商，或实例超出已明确的设备契约 | 记录触发条件、目标约束和诊断用例。普通 descriptor 可用 core0 访存验收，CUDA 专用汇编按 Coral 目标诊断。 |
| 需要真实跨核并发 | 在多核阶段验证跨核作用域、共享争用与进展。单 program 原子和核内同步仍在 G9 验收。 |

## 3. 按组合核销

逐行核对 [单核覆盖表](../../plan.md#单核语法与指令覆盖表)。每个承诺组合记录 API、dtype、形状/布局、目标配置、AOT/JIT、原生或软件路径及对应证据。针对越界、坏 ABI、非法形状和不支持组合，保留明确的诊断和启动状态。类目表中的待补项需要相应证据才能核销。

同时核对数值及状态：整数边界用精确值，浮点用操作规定的误差或位模式；mask 用访存轨迹；RVV/Zvt 用指令与执行区间。记录编译选项、ELF、装载和回读。每个真实证据与当前生成的 kernel 对应。

在实现或扩展这些组合后，把对应验收用例登记到覆盖表，然后移除 `plan.json` 中该条 `single_core_pending`。如果任一待补项仍存在，即使当前全部回归通过，G9 仍显示 `INCOMPLETE`。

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

`report_dir` 设为该次运行的 `Evidence:` 目录。确认选择结果包含单核矩阵、RVV/Zvt 同会话和扩展语法的 AOT/JIT。新覆盖项有代表测试和对应证据后，再关闭它的待补记录。`--list` 只检查用例集合。完整执行会保存 `g9.json`。逐行检查 `missing_cases` 和 `pending`。`--require-g9` 在任一项未关闭时返回非零。通过后进入 [ch09 core0 多级存储](../ch09-single-core-memory/01-region-resource-model.md)。

实现练习见 [8.3 FP32 Vector Add](03-official-fp32-vector-add.md)、[8.4 向量数学与随机数](04-softmax-dropout-layernorm.md) 和 [8.5 FP16 点积与 Attention](05-fp16-dot-and-attention.md)。完成各自的构建、数值和设备断言后回到本节验收。

## 5. 用官方 python/tutorials 交叉检查

对本地 `3077efcb0d` 的 `python/tutorials` 清点得到 11 篇标准 Triton 教程和 14 篇 Gluon 教程，`gluon/conftest.py` 是测试配置。G9 验收固定版本中可移植的单核语义。G7 在此基础上验收 core0 的多级存储和 DMA。一篇教程可以包含多个不同契约的路径，每条路径分别登记。

| 官方教程 | 可作为 Coral 用例的部分 | 正式接入仍要解决的问题 |
| --- | --- | --- |
| 01 Vector Add | FP32 加法、空 Grid、跨 block 尾部、保护区 | 现有空 kernel pass 拒绝 `!tt.ptr<f32>`。先接 FP32 buffer、mask 和 `arith.addf`。 |
| 02 Fused Softmax | 长度 1、非 2 的幂、带 padding 的行、多个逻辑 program 处理不同的行 | FP32 max/sum、`exp` 和除法、运行时循环及 scratch。宿主的 SM/warp/寄存器估算要换成 Coral 配置。 |
| 03 Matrix Multiplication | FP16 输入、FP32 累加、FP16 输出、融合激活及 M/N/K 尾块 | 当前 INT8 Zvt 参考不能签核 FP16 dot。需实现对应硬件或设备软件路径，另外验证 FP8 路径。 |
| 04 Low-memory Dropout | 显式 mask、Philox seeded dropout、不同 block 划分下同 seed 的一致性 | 需要 FP32 除法、比较/select、32 位乘积的高位和随机数转换；核对同一 seed/offset 的输出。 |
| 05 Layer Norm | 前向 mean/rstd/输出、列尾部和常量输入；后向分段归约 | 锁式反向有 9 个指针，当前 v3 上限为 8，还需要原子 CAS/exchange、核内 barrier、锁进展。应明确选择扩展 ABI 或等价拆分，并测试两个反向 kernel。 |
| 06 Fused Attention | 先用 FP16、普通指针创建 descriptor、关闭 warp specialization、核对在线 softmax；可独立测反向预处理 | 扩展 FP16 dot、descriptor 的 stride/padding 和 DTCM 分块，分别测 causal、非 causal 与完整反向。FP8 输出及专用 warp 路径单独登记。 |
| 07 Extern Functions | 用 Coral 数学库实现 `asin`，验证符号解析、定义域和误差 | 原教程使用 CUDA/ROCm device library。Coral 要为 RV32 提供符号映射及目标库。 |
| 08 Grouped GEMM | 普通指针表分支，支持不同问题尺寸与 leading dimension | 把指针表内容转换成合法设备地址，验证端序、位宽与范围；FP16 dot 和 TMA 各自验证。 |
| 09 Persistent Matmul | 保留指针版循环和 tile 分派，用逻辑 worker 数代替 GPU SM 计数 | 核对 tile 不重不漏，另处理 autotune、descriptor。TMA、CLC、2-CTA 有各自硬件契约。 |
| 10 Block Scaled Matmul | 独立建立 FP4/FP8 解包、E8M0 scale 广播和 `dot_scaled` 数值参考 | 需单独实现格式、舍入、资源上界。CDNA4 MFMA、NVIDIA MMA/TMA 和 cuBLAS 基准各需要目标适配。 |
| 11 Programmatic Dependent Launch | `USE_GDC=False` 的同一向量 kernel | `USE_GDC=True` 依赖 CUDA grid dependency 及提前启动。串行提交可以验证相同最终结果，提前启动及进展语义要单独定义与验收。 |

Gluon 01–02 可作为未来显式 layout 的可移植入口，需先接 Gluon 前端与 lane/register 布局转换。03–14 分别涉及 NVIDIA `cp.async`、TMA/mbarrier、WGMMA、TCGen05/TMEM、warp specialization、CLC、im2col 或多 CTA。报告按文件列出目标依赖。Coral 的 DMA、RVV、Zvt 可以承载相应算法，复刻厂商指令接口和多 CTA 同步属于独立工作。

### 运行新增的官方源码测试

从教程仓库根目录执行。脚本只加载原文件中的 kernel 和显式列出的 JIT helper；原始 kernel 的源码和行号保留。这样可以在 WSL 走编译前端，无需运行教程顶层的 Torch 分配、autotune 和 benchmark。

```bash
cd /home/kaikai/private/kaishaoshao.github.io
repo=/home/kaikai/work/coral/triton-coral
py="$repo/.venv/bin/python"
examples="$PWD/docs/codex/triton-coral/examples"
"$py" -B "$examples/tutorial_gallery.py" --repo "$repo" \
  --output /tmp/coral-gallery --probe-coral
```

打开 `gallery.json`，报告记录每个教程的 SHA256、19 组验证成功的 TTIR 特化及实际使用的前端。矩阵/注意力部分使用离线 CUDA 前端，scaled dot 使用离线 HIP 前端。GDC 开关各生成一份 IR，关闭时应无 `tt.grid_dependency_*`，开启时应保留 wait 和 launch。`--probe-coral` 另外用当前实际 Coral 后端编译 FP32 add、FP16 dot 和 LayerNorm 锁式反向。当前 FP32 add 在 LLVM lowering 失败，后两者分别缺 `allowed_dot_input_precisions` 和 `backend_name`。设备可执行性以 ELF 和设备回读继续核验。

安装 NumPy 后可运行 26 项 CPU 数值测试。它使用原 kernel 和同进程的独立数值参考。用独立计算做断言，覆盖 softmax 行和为一、尾部 padding、dropout seed/分段一致性、LayerNorm 统计量、FP16 矩阵的 K 尾块以及 attention 反向预处理。

```bash
"$py" -B "$examples/gallery_reference.py" --repo "$repo" \
  --output /tmp/coral-gallery/numerical.json
```

这些报告用于构建后续正式验收用例。推进时按 `FP32 add → softmax/dropout → LayerNorm fwd → FP16 dot → attention/grouped/persistent` 的依赖顺序补实现，对同一源 kernel 保存真实设备的 LLVM IR、ELF、AOT/JIT 读回和地址范围。对 backward 原子和厂商专用分支单独添加诊断及设备检验。第 9 章还要验证同一已验收 kernel 在不同位置的搬运和回写。
