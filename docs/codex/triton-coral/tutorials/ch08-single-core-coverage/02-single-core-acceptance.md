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
