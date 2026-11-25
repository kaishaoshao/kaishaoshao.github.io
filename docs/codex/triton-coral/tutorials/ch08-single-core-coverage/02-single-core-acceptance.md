# 8.2 节：完成单核语法与指令的累计验收

## 1. 入口与出口

`S9-04` 依赖已完成的单核矩阵 `S8-04` 和类型/算子扩展 `S9-03`。签核 G9 后才进入物理多核。本章使用 core0、共享 SRAM 和核内暂存。

## 2. 按组合核销

逐行核对 [单核覆盖表](../../plan.md#单核语法与指令覆盖表)。每个承诺组合记录 API、dtype、形状/布局、目标配置、AOT/JIT、原生或软件路径及对应证据。针对越界、坏 ABI、非法形状和不支持组合，保留明确的诊断和启动状态。类目表中的待补项需要相应证据才能核销。

同时核对数值及状态：整数边界用精确值，浮点用操作规定的误差或位模式；mask 用访存轨迹；RVV/Zvt 用指令与执行区间。记录编译选项、ELF、装载和回读。每个真实证据与当前生成的 kernel 对应。

在实现或扩展这些组合后，把对应验收用例登记到覆盖表，然后移除 `plan.json` 中该条 `single_core_pending`。如果任一待补项仍存在，即使当前全部回归通过，G9 仍显示 `INCOMPLETE`。

## 3. 执行累计用例

[8.1 的 RV32 参考回归](01-type-op-extension.md#运行扩展算子的参考源码) 先定位具体类型和算子的问题。达到 G9 需要运行下列正式累计回归，`g9.json` 记录所有已关闭和仍缺证据的语义项。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S9 --cumulative --list
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S9 --cumulative --require-g9 \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g9-single-core"
```

确认选择结果包含单核矩阵、RVV/Zvt 同会话和六项扩展语法的 AOT/JIT。`--list` 只检查用例集合。完整执行会保存 `g9.json`。逐行检查 `missing_cases` 和 `pending`。`--require-g9` 在任一项未关闭时返回非零。通过后进入 [ch09 core0 多级存储](../ch09-single-core-memory/01-region-resource-model.md)。
