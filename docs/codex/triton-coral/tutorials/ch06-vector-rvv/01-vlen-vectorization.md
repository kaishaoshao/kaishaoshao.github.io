# 6.1 节：路线 A — 按 VLEN/LMUL/双累加器自动向量化与统一 RV32V 降级 `[已验证]`

> **本节解决什么问题**：把第 5 章 `Bufferization` 产出的 `linalg.generic` 与 `1D / 2D` 最内层轴 `linalg.reduce`，通过 **MLIR `vector` 方言 → LLVM 后端（路线 A）** 高效降级为标准的 **CoralNPU `RV32IMF_Zve32f`（`VLEN=128`）** 机器码，并彻底修掉 LLVM 24 的两个致命坑（`i32 <-> i64` MemRef 描述符冲突与折叠后的 `vector.constant_mask` 合法化失败）。

---

## 一、核心原理：从 GPU Warp 到单核 RVV `VLEN / LMUL / numAcc`

CoralNPU 是单核 `warp_size = 1`、`VLEN = 128 bit` 的 `Zve32f` 处理器，没有 SIMT warp。在 `f32`/`i32`（`SEW = 32`）下：

| `LMUL` | 寄存器组占用 | 单次 `VLMAX`（`e32`） | 适合场景 |
| :---: | :---: | :---: | :--- |
| **`m1`** | 1 个向量寄存器 | `4` lanes | 寄存器极紧张的小算子 |
| **`m2`** | 2 个向量寄存器 | `8` lanes | 常规逐元素与归约默认档（`N=256` 较 `m1` **−19.0%**） |
| **`m4`** | 4 个向量寄存器 | `16` lanes | 大块连续逐元素 / 规约（`N=256` 较 `m1` **−26.8%**） |

**为什么不要在循环内频繁做水平归约（`vfred*.vs`）？**
- 正确姿势是 **`LMUL=2/4` 循环内纵向向量累加（`vfadd.vv`/`vadd.vv`）+ 可选双累加器 `numAcc=2` 隐藏 RAW 依赖延迟 + 循环外唯一 1 次横向归约（`vfred*.vs`/`vred*.vs`）**。
- 当 `dimN` 静态整除 `lanes` 时直接发射无掩码 `vector.load`；非整除尾块（如 `N=251`）用 `vector.create_mask + vector.maskedload` 填充单位元（`AddF` 必须用 IEEE-754 **`-0.0`**）。

---

## 二、CoralNPU `Zve32f` 支持 vs 非法 RVV 指令矩阵

`CoralLinalgVectorizePass` 与 `CoralReduceToRvvPass` 均内置 **`elemBits > 32` 拦截护栏**（对应 `flags.bzl` / `RvvDecode.scala`）：

| 类别 | 指令 | 状态 | 备注 |
| :--- | :--- | :--- | :--- |
| 基础访存与配置 | `vsetvli` / `vsetivli`、`vle32.v` / `vse32.v`、`vse16.v` | `[已验证]` | 路线 A/B 均已 Live RTL 执行 |
| 单精度/整型算术 | `vfadd.vv`、`vadd.vv`/`vadd.vx`、`vfmacc.vf` 等 | `[已验证]` | 32-bit `Zve32f` 全速执行 |
| 归约 | `vfredosum.vs`、`vfredusum.vs`、`vfredmax.vs`、`vfredmin.vs`、`vredsum.vs`、`vredmax.vs`、`vredmin.vs` | `[已验证]` | `fastMathReduce` 控制 `osum`/`usum` |
| 特色向量指令 | `vslideup.vi`、`vmseq.vx`、`vfirst.m`、`vmerge.vvm`、`vnclip.wx` | `[已验证]` | 由 6.2 节 **路线 B** 直接生成 |
| 浮点扩宽 | `vfwadd` / `vfwsub` / `vfwmul` / `vfwmacc` / `vfwnmacc` / `vfwmsac` / `vfwnmsac` | **硬件 trap** | `RvvDecode.scala` 译码期判非法 |
| 64-bit 元素 | `e64`（`f64` / `i64` 向量） | **硬件 trap** | 本章 pass 已自动跳过并回退标量 |

---

## 三、升级后的 `CoralReduceToRvvPass.cpp`（1D/2D + `LMUL` + `numAcc=2`）

完整源码位于 [examples/ch06/CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp)（已在 `compiler-1` 编译进 `libtriton.so` 并通过本地 LLVM 24 `-Wall -Wextra -Werror`）。本次核心升级点：

1. **放开 2D 最内层轴归约**：`detectReduceKind()` 同时匹配 `1D (dim=0 -> 0D)` 与 `2D (dim=1 -> 1D)`，外层逐行循环、内层向量寄存器常驻累加（`8x32->8` 实测 `1131c`、`max_err=0.0`）；
2. **双累加器展开（`numAcc=2`）**：主循环步长为 `2 * lanes`，维护 `iterArgs[0]`、`iterArgs[1]` 两条独立累加链，循环外合并后仅做 **1 次** `vector.reduction`（`N=256 f32 sum` 从 `m2,acc=1` 的 `904c` 降到 `818c`）；
3. **`Zve32f` 护栏**：`if (elemBits == 0 || elemBits > 32) return failure();` 干净拦截 `f64`/`i64`（`test_5_zve32f_e64_guard` 验证）；
4. **严格 IEEE-754 单位元**：`AddF` 使用 `-0.0`，避免 `-0.0 + (+0.0)` 符号位错误。

核心双累加器主循环片段（来自 [CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp#L254-L280)）：

```cpp
    // 双累加器主循环：每步处理 2 * lanes，隐藏连续 vfadd/vadd 的 RAW 延迟。
    Value cStep2 = arith::ConstantIndexOp::create(b, loc, lanes * 2);
    Value mainBound = knownStatic
                          ? Value(arith::ConstantIndexOp::create(
                                b, loc, (staticN / (lanes * 2)) * (lanes * 2)))
                          : Value(arith::MulIOp::create(
                                b, loc, arith::DivUIOp::create(b, loc, dimN, cStep2),
                                cStep2));
    auto mainLoop = scf::ForOp::create(
        b, loc, c0, mainBound, cStep2, ValueRange{initVec, initVec},
        [&](OpBuilder &lb, Location lloc, Value iv, ValueRange iterArgs) {
          Value c0Vec = vector::LoadOp::create(lb, lloc, vecTy, input,
                                               makeIndices(iv));
          Value iv1 = arith::AddIOp::create(lb, lloc, iv, cLanes);
          Value c1Vec = vector::LoadOp::create(lb, lloc, vecTy, input,
                                               makeIndices(iv1));
          Value n0 = emitVerticalCombine(lb, lloc, kind, iterArgs[0], c0Vec);
          Value n1 = emitVerticalCombine(lb, lloc, kind, iterArgs[1], c1Vec);
          scf::YieldOp::create(lb, lloc, ValueRange{n0, n1});
        });
    accVec = emitVerticalCombine(b, loc, kind, mainLoop.getResult(0),
                                 mainLoop.getResult(1));
```

---

## 四、升级后的 `RVVVectorizePipeline.cpp`（两个 LLVM 24 必踩之坑与快数学开关）

完整源码位于 [examples/ch06/RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)。它一次解决三个关键工程问题：

1. **共享 32-bit `LLVMTypeConverter`**：LLVM 24 的独立 `--convert-vector-to-llvm` 没有 `--index-bitwidth`，混用 `--finalize-memref-to-llvm=index-bitwidth=32` 会残留 `unrealized_conversion_cast (i32 <-> i64)`。统一在 `CoralRV32VectorToLLVMPass` 中设置 `options.overrideIndexBitwidth(32)` 一次性降级全部 7 个方言。
2. **修复 `vector.constant_mask` 折叠报错**（`N=251` 实测抓出）：`canonicalizer` 会把静态尾块的 `vector.create_mask(3)` 折成 `vector.constant_mask [3]`，但 LLVM 24 的 `populateVectorToLLVMConversionPatterns` 不再直接合法化 1D `vector.constant_mask`。补上 `Lower1DConstantMaskToArith` 即可彻底消除：

```cpp
// LLVM 24 补丁：canonicalizer 会把静态 tail `vector.create_mask(k)` 折叠成
// `vector.constant_mask [k]`，但 `populateVectorToLLVMConversionPatterns` 不再直接
// 降级 1D `vector.constant_mask`；在此把它展开为 `arith.constant dense<...>`。
struct Lower1DConstantMaskToArith : OpRewritePattern<vector::ConstantMaskOp> {
  using OpRewritePattern<vector::ConstantMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ConstantMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto vecTy = dyn_cast<VectorType>(op.getType());
    if (!vecTy || vecTy.getRank() != 1 || vecTy.isScalable())
      return failure();
    int64_t n = vecTy.getDimSize(0);
    int64_t k = op.getMaskDimSizes()[0];
    SmallVector<bool> bits(n, false);
    for (int64_t i = 0; i < k && i < n; ++i)
      bits[i] = true;
    auto attr = DenseElementsAttr::get(vecTy, ArrayRef<bool>(bits));
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, vecTy, attr);
    return success();
  }
};
```

3. **`fastMathReduce` 开关（`vfredosum.vs` vs `vfredusum.vs`）**：
   - `fastMathReduce = false`（默认）：严格遵守 IEEE-754 顺序，发射 `vfredosum.vs`；
   - `fastMathReduce = true`：传给 `populateVectorToLLVMConversionPatterns(..., /*reassociateFPReductions=*/true)`，允许发射无序树状归约 **`vfredusum.vs`**（`m4, acc=2` 下再降到 `808c`）。

---

## 五、本节门禁验证

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch06/check_rvv_codegen.py" --sdk "$SDK"
```

在 `compiler-1` 上还会随 6.3 节 [test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py) 一起实测 1D/2D 归约、非整除尾块 `N=251` 与 `e64` 护栏（全部通过）。

## 导航

- 上一节：[第 6 章总览（三路线与加速方法）](README.md)
- 下一节：[6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核](02-reduce-scan.md)
- 返回：[全书总目录](../../README.md)
