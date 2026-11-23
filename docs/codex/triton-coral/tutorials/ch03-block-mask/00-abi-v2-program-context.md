# 3.0 节：在 core0 接通运行时参数与逻辑坐标

## 1. 目标

`S2-00` 从 2.4 的固定二指针入口推进到 `block_add(X, Y, N, DELTA, BLOCK)`。`N` 是运行时 i32。`BLOCK` 和 `DELTA` 参与编译特化。同一签名映射支持一到三个指针与最多四个 i32 槽位。随后三指针 `vector_add` 和单输出指针的 2D/3D Grid 样例都沿用它。

## 2. 实现顺序

| 改动位置 | 这一课的交付 |
| --- | --- |
| `third_party/coral/backend/compiler.py` 与编译元数据 | 从真实 kernel 签名记录按索引排列的运行 ABI 参数，检查指针与 i32 标量槽位。`constexpr` 仅参与特化。 |
| `backend/runtime/entry.c` 与 `TritonCoralToLLVM` | 把第 2 章的固定二指针检查改为本课的签名检查。为实际签名生成或选择一致的入口，实参按原顺序还原。逻辑坐标和 Grid 长度从 ABI 上下文读取。 |
| 2.7 的控制固件与帧编码 | 同一份 ELF 在 core0 上顺序接收新帧。保持 buffer 指针，更新 `program_id[]`，每次对照 `done` 与提交序号。 |

在 `N = 17`、`BLOCK = 16` 的用例中，`bindings[0:2]` 放 X、Y 地址，`scalars[0]` 放 17，`grid = [2,1,1]`。两帧的 `core_id` 都是 0，`program_id` 依次为 `[0,0,0]`、`[1,0,0]`。各轴坐标及长度从 [1.2 的 ABI 定义](../ch01-skeleton/02-abi-contract.md) 读取。

## 3. 检查命令

先按 [第一次运行](../../plan.md#第一次运行) 设置环境。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.abi-grid-tail --output "$CORAL_TEST_OUT/s2-context"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S2 --case S2.abi-grid-tail --emit-only --output "$CORAL_TEST_OUT/s2-context"
```

先从 TTIR 核对 `N`、`tt.get_program_id` 和常量，再检查准备请求里的签名、Grid 和输入。帧字节和符号调用顺序通过 ABI 断言核对。接上 [3.1 block lowering](01-vector-add-loop.md) 和 [3.2 mask](02-mask-guard.md) 后，用实际适配器运行该用例。预期两个 program 都在 core0，第二个只读写索引 16。已有 S1 两指针回归也应通过。
