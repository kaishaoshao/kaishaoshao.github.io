# 4.2 节：实现 buffer 生命周期和 v3 六运行参数

## 1. 这节课做什么
- **功能目标**：实现 buffer 生命周期和 v3 六运行参数。
- **支持语法**：`v3 结构体 (128B, 8 bindings, 12 scalars)`
- **涉及方言**：task_abi v3 契约
- **阶段标记**：`S3-02`（所属章节：第 4 章：JIT 运行时与动态特化）
- **实现注意**：保留 v2 兼容。按函数签名分别分配 binding/scalar 槽位，constexpr 仅用于编译。

从 [3.0 的 v2 签名和逻辑坐标](../ch03-block-mask/00-abi-v2-program-context.md) 继续。先用相同签名映射回归 v2，再用 `S3.abi-v3` 与 `S3.abi-v3.jit` 验证六个运行时标量。矩阵章沿用 v3 承载 M/N/K 和三组 stride。`S3.abi-v2-capacity` 要在启动前诊断超出槽位的请求。

另用 `S3.abi-v3-order` 和 `S3.abi-v3-order.jit` 检查签名 `(A, X, B, C, Y, D, E, F)`。X、Y 是指针，其余六项是运行时 i32。宿主参考对各槽位加不同权重，正确写回 `-2004195`。交换任意两个标量槽位都会改变结果。传参时按源码形参顺序还原指针和标量，JSON 对象里的键顺序不参与 ABI。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S3 --case S3.abi-v3-order \
  --output "$CORAL_TEST_OUT/abi-order-ir"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S3 \
  --case S3.abi-v3-order --case S3.abi-v3-order.jit \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/abi-order"
```

## 2. 核心代码实现
> 待实现

## 3. 解释说明与注释
> 待实现

## 4. 测试与验证代码
> 待实现
