# 0.7 节：Triton 后端适配基础知识、常用算子降级与 MLIR C++ API 速查

写 Triton Coral 后端（从第 2 章标量一路做到第 9 章工业优化）时，初学者最容易卡住的往往不是硬件本身，而是 **MLIR 的基础抽象** 与 **Triton 算子的降级规律**。本节把最核心的基础知识、两套 C++ 改写模板、算子降级全景表与锁定 LLVM 24 的 API 避坑点浓缩在一页，写第 2–9 章任何代码时都可以随时切回查阅。

---

## 一、先打牢 5 个 MLIR 底层核心概念（看懂 C++ 源码必备）

### 1. MLIR IR 的五层嵌套树结构

无论 TTIR、Linalg 还是 LLVM Dialect，MLIR 里的一切代码都长成同一棵树：

```text
ModuleOp (builtin.module)               ← 整个编译单元（对应一个 .mlir 文件）
 └─ Operation (tt.func @vector_add)     ← 函数本身也是一条 Operation！
     └─ Region (函数体 / 循环体 / 分支体) ← 控制流区域（一个 Op 可以带 0~多个 Region）
         └─ Block (^bb0(%arg0: !tt.ptr)) ← 基本块，入口参数叫 BlockArgument
             └─ Operation (%z = arith.addi %x, %y {overflowFlags=...} : i32)
                 ├─ Operands  (输入 Value：%x, %y)
                 ├─ Results   (输出 Value：%z，类型是 Type：i32)
                 └─ Attributes (编译期静态元数据，如 start = 0, end = 16)
```

新手最常混淆的 **4 个名词** 一句话分清：
- **`Value`**：运行期流动的数据（只有两种来源——某条指令的返回值 `OpResult`，或基本块入口参数 `BlockArgument`）；
- **`Type`**：`Value` 的编译期类型（如 `i32`、`!tt.ptr<i32>`、`tensor<16xi32>`、`!llvm.ptr`）；
- **`Attribute`**：写死在 IR 里的编译期常量元数据（如 `tt.make_range {start = 0 : i32, end = 16 : i32}` 中的 `0` 和 `16`）；
- **`Location`**：源码行号信息（创建任何新 Op 时都要透传原 `op.getLoc()`，这样报错才能精准定位到 Python 第几行）。

---

### 2. SSA（静态单赋值）与为什么循环必须写 `iter_args` / `scf.yield`

MLIR 严格遵守 **SSA（Static Single Assignment）**：**每个 `%变量` 只能被定义一次，绝不能被重新赋值！**

```mlir
// ❌ C 语言思维（MLIR 里非法！%acc 不能被反复改写）：
// acc = 0; for (i = 0; i < N; ++i) { acc = acc + x[i]; }

// ✅ MLIR 的 SSA 写法（把跨迭代状态显式声明为 iter_args，每轮末尾用 scf.yield 交棒）：
%c0_idx = arith.constant 0 : index
%c1_idx = arith.constant 1 : index
%c0 = arith.constant 0 : i32
%final = scf.for %i = %c0_idx to %N step %c1_idx iter_args(%acc = %c0) -> (i32) {
  %v = memref.load %x[%i] : memref<?xi32>
  %next = arith.addi %acc, %v : i32  // 产生新值 %next，而不是修改 %acc
  scf.yield %next : i32              // 把 %next 交给下一轮的 %acc（末轮则成为 %final）
}
```

> **记住这一点，第 2.4、5.3、6.2、9.1 章的循环降级瞬间全通**：`scf.for` 里的 `iter_args` 就是循环携带变量，转成 LLVM IR 后会自动变成基本块开头的 **`phi` 节点**！

---

### 3. 两套 MLIR 改写引擎怎么选？（附最小 C++ 模板与头号大坑 `OpAdaptor`）

写 Pass 时只有两种模式，切勿混用：

| 引擎 | 适用场景 | 典型代表 | 核心特征 |
| --- | --- | --- | --- |
| **`OpConversionPattern<Op>` + `applyFullConversion`** | **跨方言降级且改类型**（如 `!tt.ptr` → `!llvm.ptr`、`tt.*` → `llvm.*`） | Ch02/03 `TritonCoralToLLVM.cpp` | 配合 `LLVMTypeConverter` 与 `ConversionTarget`；**漏掉任何一条非法 Op 都会立刻报错**（安全网） |
| **`OpRewritePattern<Op>` + `applyPatternsGreedily`** | **同方言化简、融合、规范化优化**（不强求整图变方言） | Ch06 `CoralReduceToRvvPass`、Ch08/09 优化 Pass | 不断迭代触发规则直到不动点，不改写的 Op 原样保留 |

**新手写 `OpConversionPattern` 的头号大坑：`op.getX()` vs `adaptor.getX()`！**

```cpp
// 最小 OpConversionPattern 模板（跨方言降级必背）：
struct MyAddPtrLowering : OpConversionPattern<tt::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(tt::AddPtrOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // ⚠️ 关键区别：
    //   op.getPtr()      -> 旧值，类型还是 !tt.ptr<i32>（不能直接喂给 LLVM Op！）
    //   adaptor.getPtr() -> 已经过 TypeConverter 转好的新值，类型是 !llvm.ptr！
    Value llvmPtr = adaptor.getPtr();
    Value offset  = adaptor.getOffset();

    // 1. 取原指针指向的元素类型（元素类型信息要从原 op.getPtr().getType() 上拿！）
    auto ptrTy = cast<tt::PointerType>(op.getPtr().getType());
    Type elemTy = getTypeConverter()->convertType(ptrTy.getPointeeType());

    // 2. 用 LLVM 24 静态 ::create() 构造新 Op，并通过 rewriter 替换原 Op
    Value gep = LLVM::GEPOp::create(
        rewriter, op.getLoc(), llvmPtr.getType(), elemTy, llvmPtr, ValueRange{offset});
    rewriter.replaceOp(op, gep);
    return success();
  }
};
```

> **一条黄金法则**：**取操作数值用 `adaptor.getXxx()`（已转新类型），查原始高层语义/属性/原指针元素类型用 `op.getXxx()`**！

---

### 4. 修改 IR 时的两条保命铁律（插入点 & 逆序删除）

1. **保存与恢复插入点**：用 `OpBuilder::InsertionGuard guard(builder);` 包裹临时跳转（如跳到函数开头插常量或跳进 `scf.for` 内部插指令），作用域结束会自动恢复原插入点，避免后面指令插错基本块。
2. **批量删除旧 Op 必须逆序（`llvm::reverse`）**：在 `BlockLowering.cpp` 这类手写改写里，如果 `opB` 用了 `opA` 的结果，先删 `opA` 会立刻触发 MLIR 断言 `Assertion 'use_empty() && "Cannot destroy a value that still has uses!"'`；按 **`llvm::reverse(oldOps)` 从后往前删**，就能保证删每条指令时它的消费者已经被清干净了。

### 5. 看懂 LLVM/MLIR 的 C++ 习惯用法：`isa<T>` / `cast<T>` / `dyn_cast<T>` 与常用基础类型

刚从标准 C++ 转进 MLIR 源码，最先让人发懵的就是满屏的 `isa<T>`、`cast<T>`、`dyn_cast<T>`。

#### （1）为什么不用标准 C++ 的 `dynamic_cast`？
为了追求极致编译速度与更小二进制体积，LLVM/MLIR（包括我们锁定的 LLVM 24）在 CMake 里显式关闭了 C++ RTTI（`-DLLVM_ENABLE_RTTI=OFF`，即 `-fno-rtti`）。因此标准 C++ 的 `dynamic_cast` 和 `typeid` **直接编译不过**，LLVM 自己实现了一套零开销的静态类型识别模板（定义在 `llvm/Support/Casting.h`）：

| 函数 | 含义（一句话记牢） | 类型不匹配时的行为 | 典型写法 |
| --- | --- | --- | --- |
| **`isa<T>(x)`** | “`x` 是不是 `T` 类型？”（只问真假，不转换） | 返回 `false`（支持多类型：`isa<A, B>(x)` 等价于 `isa<A>(x) \|\| isa<B>(x)`） | `if (isa<arith::AddIOp, arith::SubIOp>(op))` |
| **`cast<T>(x)`** | “**我敢打包票** `x` 一定是 `T`，直接强转给我！” | Debug/Assertions 下**直接断言崩溃（abort）**，绝不能拿来试探 | `auto intTy = cast<IntegerType>(val.getType());` |
| **`dyn_cast<T>(x)`** | “试着把 `x` 转成 `T`；是就返回转换后的值，不是就返回空” | 返回空值（`nullptr` 或空包装对象，`bool` 为 `false`），**要求 `x` 本身非空** | `if (auto tensorTy = dyn_cast<RankedTensorType>(ty)) { ... }` |
| **`dyn_cast_or_null<T>(x)`**<br>**`isa_and_nonnull<T>(x)`** | 先判 `x` 是否为空，再做 `dyn_cast` / `isa` | `x` 为 `nullptr` 时安全返回空/`false`，不会解引用空指针崩溃 | `if (auto def = dyn_cast_or_null<arith::ConstantOp>(v.getDefiningOp()))` |

**记住初学者最常踩的 2 个坑**：
1. **`v.getDefiningOp()` 可能返回 `nullptr`！** 当 `v` 是函数/基本块参数（`BlockArgument`，例如核函数的参数 `%X`、`%N`）时，它不是任何指令的结果，`getDefiningOp()` 返回空指针——此时如果直接写 `dyn_cast<...>(v.getDefiningOp())` 会立刻段错误崩溃，**必须用 `dyn_cast_or_null`**，或者直接用 MLIR 提供的便捷成员函数 `v.getDefiningOp<arith::ConstantOp>()`（内部已自带判空）。
2. **`cast<T>` vs `dyn_cast<T>` 选型口诀**：不确定类型时一律 `if (auto x = dyn_cast<T>(y))`；只有在前面已经通过 `isa<T>` 校验过、或者契约保证必为 `T` 时才写 `cast<T>`。

```cpp
// 实战对比：在 BlockLowering.cpp / TritonCoralToLLVM.cpp 里天天这样写
void inspectValue(mlir::Value v) {
  mlir::Type ty = v.getType();

  // 1) 不确定是不是 1D 张量：用 dyn_cast + if
  if (auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(ty)) {
    // 进来后 ranked 必有效，可以安全调用 .getRank() / .getShape()
    if (ranked.getRank() == 1) {
      // 2) 只判断元素是不是整数或 f32：用 isa
      if (mlir::isa<mlir::IntegerType, mlir::Float32Type>(ranked.getElementType())) {
        int64_t blockSize = ranked.getDimSize(0);
        (void)blockSize;
      }
    }
  }

  // 3) 查 v 是不是常量产生出来的（v 可能是 BlockArgument，所以用模板版 getDefiningOp<T>() 或 dyn_cast_or_null）
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>()) {
    // 此时已确定 cst 非空
    auto attr = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue());
    if (attr) {
      int64_t num = attr.getInt();
      (void)num;
    }
  }
}
```

#### （2）顺带认识另外 4 个高频 MLIR / LLVM C++ 类型

| 类型 | 是什么（对比标准 C++） | 为什么 MLIR 不用 `std::` 版本 |
| --- | --- | --- |
| **`LogicalResult`**<br>`success()` / `failure()` / `succeeded()` / `failed()` | 只有“成功/失败”两种状态的返回值（类似 `bool`，但强制显式语义） | 防止把 `true`/`false` 含义搞反（C 语言 0 成功 vs C++ `true` 成功）；`matchAndRewrite` 没匹配上必须 `return failure();`，改写成功 `return success();` |
| **`Operation *`** vs **具名 Op（如 `tt::LoadOp`）** | `Operation *` 是通用基类指针；`tt::LoadOp` 是包着一个 `Operation *` 的轻量值类型句柄（仅 8 字节，按值传递不拷贝！） | 所以你会看到 `tt::LoadOp op` 不带 `*` 号，用 `op.getPtr()` 调专属方法，用 `op->getLoc()` / `op->getBlock()` 调通用 `Operation` 方法（`->` 自动解包成 `Operation *`） |
| **`SmallVector<T, N>`** | 带栈上小缓冲优化的动态数组（类似 `std::vector<T>`） | 元素数 `<= N` 时完全在栈上分配，零 `malloc` 开销（如 `SmallVector<Value, 4> args`） |
| **`ArrayRef<T>`** / **`ValueRange`** / **`StringRef`** | 只读切片视图（指针 + 长度，类似 C++20 `std::span` / `std::string_view`） | 传参零拷贝；可无缝接收 `{a, b}`、`SmallVector`、`std::vector` |

---

## 二、Triton Python 前端 ↔ C++ 后端是怎么握手的？

在 `third_party/coral/backend/compiler.py` 里，Triton 通过 `BaseBackend` 的几个固定钩子驱动整个编译流程：

```text
用户调用 triton.compile() / kernel[grid](...)
  ├─ 1. parse_options()   ──► 解析 CoralOptions（arch / num_warps / num_stages）
  ├─ 2. hash()            ──► 计算缓存指纹（SDK 工具 + start.S/link.ld + 选项，任一变化自动重编！）
  ├─ 3. load_dialects()   ──► 通过 nanobind 调 C++ 注册 coral / tts 自定义方言
  └─ 4. add_stages()      ──► 依次串起三级编译流水线：
        ├─ make_ttir()    ──► Python AST → TTIR（提取函数名与参数签名 kinds）
        ├─ make_llir()    ──► 调 C++ Pass (TritonCoralToLLVM / tts+Linalg) → LLVM Dialect → RV32 LLVM IR
        └─ make_elf()     ──► Clang + lld 链接 start.S + entry.c + kernel.o + libcoral_math.a → 静态 ELF
```

---

## 三、Triton 常用算子（`tl.*`）作用与 CoralNPU 降级路线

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

## 四、编写 C++ MLIR Pass 最常用的 API 速查（锁定 LLVM 24 口径）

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

## 五、全书统一降级心法图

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
