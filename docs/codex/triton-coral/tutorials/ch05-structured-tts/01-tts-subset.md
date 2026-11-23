# 5.1 节：移植 Triton Ascend 的最小 tts 子集

## 1. 这节课做什么

任务 `S4-01` 从 `strided_bias` 的二维 stride 和 `loop_sum` 的循环访存出发，分析地址如何从 TTIR 转到 SCF、Tensor 和 Linalg。`tts` 在这里承担结构化指针分析与下一步 IR 重写之间的状态交接。

`TritonStructured` 定义在 **Triton Ascend** 的 `third_party/ascend/include/Dialect/TritonStructured/IR/TritonStructuredDialect.td`，注册名为 `tts`，C++ 命名空间为 `mlir::tts`。`tts.get_structured_state` 是指针分析用的占位操作，携带结构化值以及 offset、stride。AscendNPU-IR 的架构文档另列 HFusion、HIVM、HACC、Annotation 和 Scope。 [Triton Ascend 的 tts 定义](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/include/Dialect/TritonStructured/IR/TritonStructuredDialect.td) · [AscendNPU-IR 架构](https://github.com/Ascend/AscendNPU-IR/blob/master/docs/source/zh_cn/introduction/architecture.md)

在 Coral 工程中可以把移植代码放在 `third_party/coral/include/Dialect/TritonStructured/` 和配套的 `lib/Dialect/TritonStructured/`。目录归 Coral 后端维护，方言名由 TableGen 的 `let name = "tts"` 决定。Ch05 的转换 pass 加载独立的 `tts`。`tts.get_structured_state` 与后续 `coral.tile_mma` 各属自己的命名空间。如果按计划把两者都注册，`tts` 计作移植进来的方言，`coral` 计作 Coral 自研目标方言。

## 2. 在转换流水线里放在哪里

```text
TTIR 地址表达
    → 结构化指针分析，供重写使用的 offset/stride 可经 tts 暂存
    → SCF 显式传递循环状态
    → Tensor/Linalg 表达计算，Bufferization 落到 memref
```

先看真实 TTIR 中的 `tt.addptr`、mask 和循环。固定 Triton Ascend 源码提交后，在 Coral 的转换组件中接所需的最小接口。分析和重写要约定偏移单位。本例用元素偏移，最后由类型大小换算字节地址。重写后，跨迭代状态应当是可追踪的 SSA 值。`tts` 属于这个交接点。对已经能还原成基址和规则 stride 的访存，可用标准 `memref` view 表达物理布局。间接索引以及不能折成规则边界的 mask 继续用显式索引和逐 lane 谓词表达。

下面只展示 offset 的递推，实际访存还要用基址和 mask。

```mlir
%last = scf.for %i = %c0 to %rows step %c1
    iter_args(%offset = %initial_offset) -> (index) {
  %next = arith.addi %offset, %row_stride : index
  scf.yield %next : index
}
```

## 3. 测试与验证

按 [第一次运行](../../plan.md#第一次运行) 配好环境，先观察两个已有标准 Triton kernel 的 TTIR。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 \
  --case S4.stride-broadcast --case S4.loop.r3 \
  --output "$CORAL_TEST_OUT/s4-structured-inputs"
```

转换组件注册后，用 lit 核对四点：二维行步长仍由运行时参数决定，循环回边携带 offset，零次迭代保留初值，进入 Bufferization 前结构状态占位已经消除。设备测试沿用相同源码和参考值，分别检查二维 padding 与循环结果。 [阶段用例与参考](../../examples/stage_cases/s4_structured.py)

接下来做 [5.2 二维地址分析](02-stride-layout.md)。Coral 自己的拟议方言从 [ch07 的核内 tile 表示](../ch07-matrix-zvt/02-tile-representation.md) 开始。
