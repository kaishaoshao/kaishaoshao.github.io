# 5.5 节：完成 Bufferization、资源检查及 LLVM 降低

## 1. 这节课做什么
- **功能目标**：完成 Bufferization、资源检查及 LLVM 降低。
- **支持语法**：`张量内存化与 LLVM 降级`
- **涉及方言**：bufferization / memref -> LLVM
- **阶段标记**：`S4-05`（所属章节：第 5 章：二维结构化访存与循环（TTS / Linalg））
- **实现注意**：临时 buffer 必须在 DTCM 容量内，并能证明释放或复用。降低后的 LLVM IR 要通过目标 verifier。

## 2. 观察 tensor 如何映射到 memref

使用 [5.4 的列广播示例](04-linalg-tensor.md)，在锁定的 LLVM SDK 上运行 One-Shot Bufferize。这个实验把函数边界也一起转换，便于观察计算结果复用哪个实参。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/column-bias.mlir" \
  --one-shot-bufferize='bufferize-function-boundaries' \
  -o "$CORAL_TEST_OUT/column-bias-bufferized.mlir"
cat "$CORAL_TEST_OUT/column-bias-bufferized.mlir"
```

## 3. 审查别名与容量

确认生成的 `linalg.generic` 使用 `memref`，并复用可写的输出缓冲。`outs` 给出候选目标。能否原地复用还取决于别名、可写性以及旧 tensor 值是否继续被读。发生读写冲突时，追踪新增的分配和复制，再检查它们的峰值活跃容量是否进入 DTCM 预算。 [One-Shot Bufferize 与拷贝诊断](https://mlir.llvm.org/docs/Bufferization/)

## 4. 用后端产物复核

对 `S4.stride-broadcast.jit` 查看结构化 IR、bufferized IR、LLVM IR 和 ELF。对照输入行步长 11、输出行步长 9 及 padding 的初值，检查 bufferization 前后逻辑视图与写回位置。再用 `S2.inplace.jit` 回归已有原地路径。每个案例同时核对真实数值和 scratch 预算。 [S4 测试入口](../../plan.md#s4-二维访存与循环--tts-linalg)

手写示例中的静态 shape 只用于观察基本行为。生产 lowering 仍需传递运行时布局和读写范围，并在目标 verifier 与镜像装载前发现容量超限。
