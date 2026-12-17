# 0.7 节：Triton 常用算子降级全景与 MLIR C++ Pass API 速查

写 Triton Coral 后端（从第 2 章标量一路做到第 9 章工业优化）时，最常查阅的两份资料分别是：
1. **上层 Triton 算子（`tl.*` → TTIR Op）**在 CoralNPU 里应该按什么路线一步步降级到 RV32 / RVV / Zvt；
2. **C++ 编写 MLIR Pass（锁定 LLVM 24 口径）**时天天要调用的核心类、接口与避坑点。

本节把这两层浓缩成一页常备速查表，写第 2–9 章任何代码时都可以随时切回本页对照。

---

## 一、Triton 常用算子（`tl.*`）作用与 CoralNPU 降级路线

| 类别 | Python API (`tl.*`) | 前端 TTIR Op | 作用 | CoralNPU 降级路线（按章节演进） |
| --- | --- | --- | --- | --- |
| **网格坐标** | `tl.program_id(axis)`<br>`tl.num_programs(axis)` | `tt.get_program_id`<br>`tt.get_num_programs` | 取逻辑工号 `pid[0..2]` 和网格大小 `grid[0..2]` | **[3.0 节](../ch03-block-mask/00-abi-v2-program-context.md)**：从隐藏末参 `const NcKernelArgs *args` 偏移 `word 2` / `word 5` 生成 `llvm.getelementptr` + `llvm.load` |
| **张量构造** | `tl.arange(0, BLOCK)`<br>`tl.full(...)` / 隐式广播 | `tt.make_range`<br>`tt.splat` / `arith.constant dense<>` | 构造一维索引区间 `[0, BLOCK)` 或把标量广播成张量 | **[3.1 节](../ch03-block-mask/01-vector-add-loop.md)**：`make_range` → `scf.for` 归纳变量 `%lane`，`splat` 零开销消解为原标量；<br>**[第 5 章](../ch05-structured-tts/README.md)**：经 `PtrAnalysis` 吸收进 `tts.make_tptr` 的 `offsets/sizes/strides` |
| **指针与访存** | `ptr + offs`<br>`tl.load(p, mask, other)`<br>`tl.store(p, v, mask)` | `tt.addptr`<br>`tt.load`<br>`tt.store` | 指针偏移与带掩码防越界读写 | **[2.4](../ch02-scalar-single-core/04-full-scalar-and-scf.md)/[3.1](../ch03-block-mask/01-vector-add-loop.md)**：`addptr` → `llvm.getelementptr`；带 `mask` 的 `load`/`store` 包进 `scf.if %mask`（不满足绝不访存，else 返回 `other`）；<br>**[5.1–5.2](../ch05-structured-tts/01-tts-subset.md)**：`PtrAnalysis` → `tts.make_tptr`/`tts.load`/`tts.store` → `memref.subview` + `memref.copy`；<br>**[第 6 章](../ch06-vector-rvv/01-vlen-vectorization.md)**：降到 `vector.maskedload/store` → RVV `vsetvli` + `vle32.v` / `vse32.v` |
| **逐元素算术与选择** | `+ - * / < ==`<br>`tl.where(cond, a, b)` | `arith.addi/addf/muli/...`<br>`arith.cmpi/cmpf`<br>`arith.select` | 标量或逐元素算术、比较与条件选择 | **[3.1 节](../ch03-block-mask/01-vector-add-loop.md)**：在 `scf.for` 内克隆为标量 `arith.*` → `ArithToLLVM`；<br>**[5.4](../ch05-structured-tts/04-linalg-tensor.md)/[6.1](../ch06-vector-rvv/01-vlen-vectorization.md)**：打包进 `linalg.generic` → 向量化为 RVV `vadd.vv` / `vfmul.vv` / `vmerge.vvm` |
| **控制流** | Python `if / for / while` | `scf.if`、`scf.for`、`scf.while` | 结构化分支与循环（带 `iter_args` 累加状态） | **[2.4 节](../ch02-scalar-single-core/04-full-scalar-and-scf.md)+**：`SCFToControlFlow`（`scf` → `cf.cond_br/br`）→ `ControlFlowToLLVM` → RV32 分支跳转指令 |
| **超越数学函数** | `tl.sqrt` / `tl.abs`<br>`tl.exp` / `tl.log` / `tl.sin` / `libdevice.erf` | `math.sqrt` / `math.absf`<br>`math.exp` / `math.log` / `tt.extern_elementwise` | 硬件直出算术 vs 软浮点/多项式数学库函数 | **两级分流（[5.5](../ch05-structured-tts/05-bufferization-llvm.md)/[8.1](../ch08-single-core-coverage/01-type-op-extension.md)）**：<br>① `math.sqrt`/`absf`/`fma` → `MathToLLVM` → RV32F 硬指令 `fsqrt.s` / `fmadd.s`；<br>② `math.exp`/`log`/`erf`/`tanh` → `ConvertMathToLibm` → `func.call @expf` → 静态链接 `libcoral_math.a`（`ld.lld --gc-sections` 按需裁剪） |
| **归约与扫描** | `tl.sum` / `tl.max` / `tl.argmax`<br>`tl.cumsum` | `tt.reduce`<br>`tt.scan` | 沿指定维度折叠求和/求最值，或前缀扫描 | **[6.2](../ch06-vector-rvv/02-reduce-scan.md)/[9.2](../ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md)**：先转 `linalg.reduce` → `CoralReduceToRvvPass` 拆成 `scf.for` 向量寄存器常驻累加（`vadd.vv`/`vmax.vv` + 尾保留 `tu`）+ 出循环唯一 1 次 `vector.reduction` → RVV `vredsum.vs` / `vredmax.vs` |
| **矩阵乘** | `tl.dot(a, b, acc)` | `tt.dot` | 2D 分块矩阵乘加（INT8 `16×16×32` / FP16 `16×16×16`） | **[7.2](../ch07-matrix-zvt/02-tile-representation.md)/[9.2](../ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md)**：`tt.dot` → `linalg.matmul` / `linalg.mmt4d` → 匹配提升为 `coral.tile_mma`（经 Verifier 验形/布局）→ 下沉到 Zvt 微核调用 / `vtmms.tvv` |
| **形状变换** | `tl.trans` / `tl.reshape` / `tl.broadcast_to` | `tt.trans` / `tt.reshape` / `tt.broadcast` | 转置、改形与多维广播 | **[5.4](../ch05-structured-tts/04-linalg-tensor.md)/[8.6](../ch08-single-core-coverage/06-single-core-optimizations.md)**：转置优先折叠进 `linalg.generic` 的 `affine_map<(d0,d1)->(d1,d0)>`（零拷贝），复杂场景降为 `linalg.transpose` / `memref.collapse_shape` |

---

## 二、编写 C++ MLIR Pass 最常用的 API 速查（锁定 LLVM 24 口径）

| 场景 | 常用 API | 作用与注意事项 |
| --- | --- | --- |
| **类型识别与转换** | `isa<T>(v)`、`cast<T>(v)`、`dyn_cast<T>(v)` | MLIR/LLVM 禁用 RTTI，**严禁 `dynamic_cast`**，一律用 `isa`/`cast`/`dyn_cast` 判断 `RankedTensorType`、`tt::PointerType`、`IntegerType`、`MemRefType` |
| **遍历 IR** | `module.walk([&](Operation *op) { ... })`<br>`op->getParentOfType<FunctionOpInterface>()` | `walk` 递归遍历所有嵌套 Region；找外层函数用 `getParentOfType<FunctionOpInterface>()`（能穿透 `scf.if`/`scf.for`） |
| **创建新 Op** | `OpBuilder` / `PatternRewriter`<br>`arith::AddIOp::create(b, loc, lhs, rhs)`<br>`rewriter.setInsertionPoint(op)` | LLVM 24 推荐静态 `Op::create(builder, loc, ...)` 风格；构造带区域循环体用 `scf::ForOp::create(..., bodyBuilderLambda)` |
| **替换与删除 Op** | `rewriter.replaceOp(op, newVals)`<br>`rewriter.replaceOpWithNewOp<NewOp>(op, ...)`<br>`rewriter.eraseOp(op)`<br>`rewriter.modifyOpInPlace(op, [&]{ ... })` | 在 `PatternRewriter` 中**绝对不要直接 `op->erase()`**，必须走 `rewriter` 接口，否则 Dialect Conversion 会崩溃 |
| **SSA 值映射** | `IRMapping` / `DenseMap<Value, Value> laneMap` | 如 [3.1 节 `BlockLowering.cpp`](../ch03-block-mask/01-vector-add-loop.md) 中记录“旧张量值 → 当前 lane 标量值”，克隆/重建 Op 时按表查新操作数 |
| **方言转换骨架** | `LLVMTypeConverter`（设 `overrideIndexBitwidth(32)`）<br>`LLVMConversionTarget`（`addLegalDialect` / `addIllegalDialect`）<br>`RewritePatternSet` + `applyFullConversion` | `applyFullConversion` 要求所有非法方言 Op **100% 转换干净**，漏掉任意一条就会报 `failed to legalize operation`；做局部改写/优化时改用 `applyPatternsGreedily` |
| **类型桥接** | `getTypeConverter()->materializeTargetConversion(rewriter, loc, dstTy, val)` | 当旧类型（如 `!tt.ptr`）需要转为目标类型（`!llvm.ptr`）时使用，避免手写 `UnrealizedConversionCastOp` 在 LLVM 24 下编译报错 |
| **标准降级流水线组装** | `populateArithToLLVMConversionPatterns`<br>`populateSCFToControlFlowConversionPatterns`<br>`createOneShotBufferizePass`<br>`createConvertLinalgToLoopsPass`<br>`createConvertMathToLibmPass`<br>`createCanonicalizerPass` / `createCSEPass` | **避坑**：① 所有 MemRef/Arith/Func/CF 转 LLVM 选项必须设 `indexBitwidth = 32`；② 在 LLVM 22–24 上**不要调用 `createRemoveDeadValuesPass()`**（会误删 K 循环累加器 `iter_args`，见 [9.1 节](../ch09-industrial-opt-patterns/01-production-pipeline-and-loop-opt.md)） |

---

## 三、全书统一降级心法图

```text
Python @triton.jit
  └─► TTIR（高阶语义：带 Block、Mask、ProgramID、Dot）
        ├─ [Ch02–Ch03 捷径]  1D Block 标量化 (scf.for) ──────────────────────┐
        └─ [Ch05–Ch09 正式]  PtrAnalysis → tts → Linalg (融合/Tiling/Pack)   │
                               ├─ 向量路径: Vector → RVV 1.0 (vsetvli/vadd)  │
                               ├─ 矩阵路径: coral.tile_mma → Zvt (vtmms.tvv) │
                               └─ 标量/控制流: Bufferize → SCF → CF ─────────┤
                                                                             ▼
                                              LLVM Dialect (index=32) → RV32 LLVM IR
                                                                             │
                                         Clang + lld (+ start.S + link.ld + libcoral_math.a)
                                                                             ▼
                                                     静态裸机 ELF → coral-rvv-sim RTL
```

---

## 导航

- 上一节：[0.6 节：Coral NPU 分层存储、显式 DMA 与多核控制面](06-coral-memory-dma-multicore.md)
- 下一章：[第 1 章：验证 Triton 后端发现与 C++ 插件骨架](../ch01-skeleton/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
