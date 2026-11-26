# 7.2 节：为合法矩阵建立可验证的 tile 表示

## 1. 这节课做什么

任务 `S8-02` 把已经验证过形状和类型的 INT8 `tl.dot` 映射到 Coral 核内的 tile 计算。保留逻辑矩阵形状以及累加、布局和写回信息，供 [7.3 Zvt lowering](03-zvt-instruction-gen.md) 使用。

## 2. 可选扩展：为复杂调度保留 Coral tile IR

本节的可编译首版从 bufferized Linalg 生成设备调用。以后需要把目标 tile 交给多个调度 pass 时，再添加下方的独立 IR。将 `CoralOps.td` 与方言声明放在 `third_party/coral/include/Dialect/Coral/`，实现、verifier 和注册代码放在对应 `lib/Dialect/Coral/`。Linalg 到 Coral 的匹配和 Coral 到 LLVM 的 lowering 各自放入转换组件。

下面是 `tile_mma` 的接口草图。A/B 是输入，C 是已初始化的 INT32 累加缓冲。示例采用逻辑连续布局，后续 lowering 负责打包成 Zvt 所需的布局。

```mlir
"coral.tile_mma"(%a, %b, %c) {lhs_signed = true, rhs_signed = true}
    : (memref<16x32xi8>, memref<32x16xi8>, memref<16x16xi32>) -> ()
```

verifier 检查 A 的 K 是否等于 B 的 K、C 的 M/N 是否匹配、符号与元素类型是否属于目标支持组合。接口要体现 A/B 的读取以及 C 的读取和写入，避免优化器把累加当成无副作用计算搬动。这里的 `K=32` 是 Triton 逻辑 tile，现有设备微内核处理的硬件子块是 `K=4`。降低时还要处理补零、有效写回范围，以及避免在 Zvt 状态活跃时插入会重置配置的 `vsetvli`。 [现有 INT8 Zvt 微内核](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/device/zvt.c)

### 选读 HIVMAVE 的目标约束

ch06 的 Vector/RVV 足以建立通用掩码访存和归约。进入 Zvt 时，可挑 Ascend 的 `ave.hir.masked_store` 看一次完整转换。源操作包含存储布局、向量值与谓词，转换测试再对照 `hivm_regbaseintrins` 的指令级表示。读这个测试时关注两个问题：目标约束在哪层验证，经过转换还剩下哪些信息可被下游核对。 [HIVMAVE 操作定义](https://github.com/Ascend/AscendNPU-IR/blob/master/bishengir/include/bishengir/Dialect/HIVMAVE/IR/HIVMAVEOps.td) · [转换回归](https://github.com/Ascend/AscendNPU-IR/blob/master/bishengir/test/Dialect/HIVMAVE/convert-hivmave-to-ave-intrin.mlir)

Coral 可复用这种分层测试。先验证 `coral.tile_mma` 的布局、元素类型和累加效果，再验证合法 tile 降出的配置、计算和写回顺序。对 `msetmtype` 到最后一次 tile 使用的活跃区段，检查其中的指令调度满足 Zvt 配置状态约束。普通 RVV 运算继续走 ch06 的 Vector 路线。

## 3. 生成 K-major 数据和尾块写回

这是 [matmul.c](../../examples/ch07/matmul.c) 的主循环。`tile` 是下一节接入的设备回调，宿主参考用同一回调签名。只有实际读取的元素来自源矩阵，未覆盖的 M/N/K 项在暂存区写 0。C 写回使用原始行 stride，且只覆盖有效行列。

```c
static int multiply_program(const int8_t *a, const int8_t *b, uint32_t *c,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t sa,
                            uint32_t sb, uint32_t sc, uint32_t px, uint32_t py,
                            Tile tile) {
  uint32_t r0 = px * TM, c0 = py * TN;
  if (r0 >= m || c0 >= n)
    return 0;
  uint32_t acc[TM * TN];
  int32_t partial[TM * TN];
  int8_t ap[TK * TM], bp[TK * TN];
  for (unsigned i = 0; i < TM * TN; ++i)
    acc[i] = 0;
  uint32_t valid_m = m - r0 < TM ? m - r0 : TM;
  uint32_t valid_n = n - c0 < TN ? n - c0 : TN;
  for (uint32_t t0 = 0; t0 < k; t0 += TK) {
    for (unsigned t = 0; t < TK; ++t) {
      // Hardware reads four K-major rows. Padding is introduced before the tile.
      for (unsigned r = 0; r < TM; ++r)
        ap[t * TM + r] = r < valid_m && t0 + t < k ? a[(r0 + r) * sa + t0 + t] : 0;
      for (unsigned col = 0; col < TN; ++col)
        bp[t * TN + col] = col < valid_n && t0 + t < k ? b[(t0 + t) * sb + c0 + col] : 0;
    }
    if (tile(ap, bp, partial))
      return 1;
    for (unsigned i = 0; i < TM * TN; ++i)
      acc[i] += (uint32_t)partial[i];
  }
  // Never write the padding of C, including the last physical row.
  for (unsigned r = 0; r < valid_m; ++r)
    for (unsigned col = 0; col < valid_n; ++col)
      c[(r0 + r) * sc + c0 + col] = acc[r * TN + col];
  return 0;
}
```

将这组布局、读写范围和累加语义放进转换 verifier。随后把合法 `coral.tile_mma` 降到布局准备、叶函数调用和有效写回。上面的 C 实现可先用于数值对照。

### 在 bufferization 后选择设备 tile

把 [SelectDeviceMatmul.cpp](../../examples/ch07/SelectDeviceMatmul.cpp) 加到和 7.1 相同的库目标，并在依赖里加入 `MLIRFuncDialect`、`MLIRMemRefDialect` 和 `MLIRTransforms`。在 one-shot bufferization 之后、`convert-linalg-to-loops` 之前，用一个模块 pass 调用下面的 helper。包含 `mlir/Transforms/GreedyPatternRewriteDriver.h`。

```cpp
void addCoralDeviceMatmulPattern(mlir::RewritePatternSet &);

// 在这个模块 pass 的 runOnOperation() 中。
mlir::RewritePatternSet patterns(&getContext());
addCoralDeviceMatmulPattern(patterns);
if (mlir::failed(mlir::applyPatternsGreedily(getOperation(), std::move(patterns))))
  return signalPassFailure();
```

这个选择规则只接受三块不同的直接分配、连续的 row-major 布局和默认地址空间。任意 subview、未知 alias、转置索引或非标准 cast 保留给通用路径。首版可先使用静态 scratch 构造三块 tile，保持第 5 章的容量检查。INT8 降级连到 7.3 的设备符号。

## 4. 测试与验证

[matmul.c](../../examples/ch07/matmul.c) 实现 `pack → tile → 累加 → 有效区写回`。A 和 B 搬入 K-major 临时行，只给缺失元素补零。C 的逻辑范围外保持初值。参考的 host tile 和真正 Zvt leaf 调用共用 pack/writeback 代码，可以在同样输入上定位尾块错误。

先用 [7.1](01-dot-contract.md) 的标准源码生成实际 `tt.dot`。方言注册后，把合法 tile 与 K 不匹配、错误累加类型做成 verifier 正负例。下一步用 `S8.dot.17x19x35.mask1` 和 JIT 镜像检查 M/N/K 尾块，确认 C 的 padding 未改写，并记录实际 Zvt 指令。 [矩阵源码](../../examples/kernels/s8_dot.py) · [设备验收](04-single-core-matrix.md)

本课的 `coral` 操作运行在 Coral 核内。HBF/DRAM 搬运及任务依赖见 [9.3](../ch09-single-core-memory/03-dma-ordering-visibility.md)。
