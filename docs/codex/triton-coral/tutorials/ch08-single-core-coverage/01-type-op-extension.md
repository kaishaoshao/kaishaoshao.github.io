# 8.1 节：逐项补齐单核类型和算子

`S9-03` 可以在 G5 后独立开展。以 [单核覆盖表](../../plan.md#单核语法与指令覆盖表) 为进度清单，每次挑一个合法组合，定义精度和边界，生成 TTIR，增加 lowering 和独立参考，然后分别跑 AOT 与标准 JIT。

| 组 | 已有入门用例 | 课上需要补齐的边界 |
| --- | --- | --- |
| 整数、浮点与转换 | `S1.wrap`、`S9.fp32`、`S9.bf16` | 符号、位宽、窄化、舍入、特殊值和数学函数误差。BF16 入门用例覆盖读取后扩宽。 |
| 间接访问和排序 | `S9.gather`、`S9.scatter`、`S9.sort` | 越界、有效 lane、重复索引、并列规则及 scratch。 |
| 原子与目标接口 | `S9.atomic-add` | 读旧值和更新、支持的操作与作用域、越界和不支持接口诊断。跨核竞争留到 ch10。 |

原生路径保留实际指令证据；软件 lowering 在设备执行，检查运行库符号、资源和结果。额外精度格式或 descriptor 逐组合登记。对已知不支持的目标专用组合写诊断负例。

区分两条源码路径。`S9.gather` / `S9.scatter` 检查基于索引的全局地址访问。`S9.tensor-gather.axis0` / `S9.tensor-gather.axis1` 检查载入张量后的 `tl.gather`，对应 `tt.gather`。错误 axis 要在启动前诊断。以后按实际接口给 descriptor gather/scatter 独立加用例。

`S9.fp32-ieee-add` 用严格浮点配置测试 `x + (-0.0)`。AOT 和 JIT 都应保留零、无穷和次正规数的精确位模式。NaN 比较类别，允许 payload 变化。适配器依据 `encoding=ieee_bits` 把无符号整数搬到对应浮点缓冲，并按原位宽回读。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S9 --case S9.fp32-ieee-add \
  --case S9.tensor-gather.axis0 --case S9.tensor-gather.axis1 --output "$CORAL_TEST_OUT/s9-types-ir"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S9 --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s9-types"
```

已有用例只覆盖各行入门语义，其他承诺项需实际补上正、负及边界测试。继续 [8.2](02-single-core-acceptance.md) 核销覆盖表。
