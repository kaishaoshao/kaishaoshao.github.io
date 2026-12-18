# 0.7 节：Triton 后端适配基础知识、常用算子降级与 MLIR C++ API 详尽手册

写 Triton Coral 后端（从第 2 章标量一路做到第 9 章工业优化）时，初学者最容易卡住的往往不是 RISC-V 硬件本身，而是 **MLIR 的对象模型、LLVM 24 禁 RTTI/禁异常的 C++ 编程范式，以及 Triton 算子如何逐层降级**。

本节是一份面向动手实战的**系统入门与开发速查手册**：你可以先通读一遍建立完整心智模型，在写第 2–9 章任何 C++ Pass 或 Python 驱动时随时切回本页对照。

---

## 一、MLIR IR 对象模型：五层树、Def-Use 链与 SSA

### 1. 用真实 `vector_add` 看懂 MLIR 的五层嵌套树

无论 TTIR、Linalg、SCF 还是 LLVM Dialect，MLIR 里的一切代码都遵守同一套五层嵌套结构：

```text
ModuleOp (builtin.module)                   ← 层 1：整个编译单元（对应一份 .mlir 文件）
 └─ Operation (tt.func @vector_add)         ← 层 2：函数本身也是一条 Operation！
     └─ Region { ... }                      ← 层 3：控制流区域（函数体、循环体、if 分支体）
         └─ Block (^bb0(%X: !tt.ptr<i32>))  ← 层 4：基本块（入口形参叫 BlockArgument）
             └─ Operation (%z = arith.addi %x, %y : i32)  ← 层 5：具体指令
                 ├─ Operands   : 输入 Value（%x, %y）
                 ├─ Results    : 输出 Value（%z，类型是 Type：i32）
                 ├─ Attributes : 编译期静态常量元数据（如 start = 0 : i32, end = 16 : i32）
                 └─ Location   : 源码文件/行号（新建 Op 时必须透传原 op.getLoc()）
```

把一段真实 TTIR 对照到这 5 个概念上：

```mlir
module {                                                     // ModuleOp
  tt.func public @add_one(%X: !tt.ptr<i32>, %Y: !tt.ptr<i32>) {  // Operation + Region + Block(%X, %Y 是 BlockArgument)
    %c1 = arith.constant 1 : i32                             // %c1 是 OpResult，1 : i32 是 Attribute
    %v  = tt.load %X : !tt.ptr<i32>                          // %X 是 Operand，%v 是 OpResult（Type 为 i32）
    %r  = arith.addi %v, %c1 : i32                           // %v、%c1 是 Operands，%r 是 OpResult
    tt.store %Y, %r : !tt.ptr<i32>                           // 无 Result 的副作用 Operation
    tt.return                                                // 基本块 Terminator（终结指令）
  }
}
```

### 2. Def-Use 链：编译器如何追踪“谁生产了谁、谁消费了谁”

MLIR 在内存中维护了双向 **Def-Use 链**，写 Pass 做分析（如 `PtrAnalysis`、`CoralSinkI1ProducersPass`、`BlockLowering`）几乎都在顺着这条链上下游走：

```text
向上找生产者（Def）：  Value v  ──►  v.getDefiningOp()      （若是函数/块参数 BlockArgument 则返回 nullptr！）
向下找消费者（Use）：  Value v  ──►  v.getUsers()           （返回所有使用 v 的 Operation* 范围）
常用快捷判定：         v.use_empty() / v.hasOneUse() / v.replaceAllUsesWith(newVal)
```

```cpp
// 示例：安全地沿 Def-Use 链向上/向下检查
void traceDefUse(mlir::Value v) {
  // 向上找生产者：注意 BlockArgument 没有 definingOp，必须判空！
  if (mlir::Operation *defOp = v.getDefiningOp()) {
    llvm::StringRef opName = defOp->getName().getStringRef();
    (void)opName;
  } else {
    // v 一定是某个 Block（例如函数入口或 scf.for 循环体）的 BlockArgument
    auto arg = mlir::cast<mlir::BlockArgument>(v);
    unsigned argIdx = arg.getArgNumber();
    (void)argIdx;
  }

  // 向下遍历所有消费者
  for (mlir::Operation *user : v.getUsers()) {
    mlir::Block *userBlock = user->getBlock();
    (void)userBlock;
  }
}
```

### 3. SSA（静态单赋值）：为什么 `scf.for` 和 `scf.if` 都要写 `scf.yield`？

MLIR 严格遵守 **SSA（Static Single Assignment）**：**每个 `%变量` 只能被定义一次，绝不能原地改写！**

#### 场景 A：循环累加（`scf.for` 的 `iter_args`）

```mlir
// ❌ C 语言思维（在 MLIR 中非法，%acc 不能被重新赋值）：
// acc = 0; for (i = 0; i < N; ++i) { acc = acc + x[i]; }

// ✅ MLIR 的 SSA 写法：跨迭代变量显式放进 iter_args，每轮末尾用 scf.yield 交棒
%c0_idx = arith.constant 0 : index
%c1_idx = arith.constant 1 : index
%c0 = arith.constant 0 : i32
%final = scf.for %i = %c0_idx to %N step %c1_idx iter_args(%acc = %c0) -> (i32) {
  %v = memref.load %x[%i] : memref<?xi32>
  %next = arith.addi %acc, %v : i32    // 产生全新 SSA 值 %next，而不是修改 %acc
  scf.yield %next : i32                // 把 %next 交给下一轮的 %acc（末轮结束则成为 %final）
}
```

#### 场景 B：带掩码防越界加载（`scf.if` 返回值，2.4 与 3.1 节核心！）

```mlir
// ✅ tl.load(ptr, mask=cond, other=7) 降级后的真实结构：
//    cond 为真时才真的访存；cond 为假时绝不碰内存，直接交回 %other！
%val = scf.if %cond -> (i32) {
  %loaded = llvm.load %ptr : !llvm.ptr -> i32
  scf.yield %loaded : i32              // then 分支的返回值
} else {
  scf.yield %other : i32               // else 分支的返回值（必须与 then 同类型）
}
```

> **底层直觉**：无论是 `scf.for` 的 `iter_args` 还是 `scf.if` 的分支返回值，经过 `SCFToControlFlow` 降级到 LLVM IR 后，都会自然变成基本块汇合处的 **`phi` 节点**！

---

## 二、LLVM / MLIR 的 C++ 编程范式：`isa`/`cast`/`dyn_cast` 与核心类型

LLVM/MLIR（包括我们锁定的 LLVM 24）为了编译速度与二进制体积，在 CMake 中强制关闭了两项标准 C++ 特性：
- **`-DLLVM_ENABLE_RTTI=OFF`（`-fno-rtti`）**：标准 `dynamic_cast` 和 `typeid` **直接编译报错**；
- **`-DLLVM_ENABLE_EH=OFF`（`-fno-exceptions`）**：标准 `try / catch / throw` **全部禁用**。

为了弥补这两项关闭的特性，LLVM/MLIR 建立了自己的一整套零开销替代品——看懂下面 4 张表，就能无障碍读懂全书所有 C++ Pass！

### 1. 零 RTTI 类型转换全家桶（`llvm/Support/Casting.h`）

LLVM 在每个类内部用枚举 `Kind` 或静态 `TypeID` 配合 `static bool classof(const Base *)` 实现零虚表、零运行时开销的类型识别：

| 函数 | 一句话含义 | 不匹配时会怎样 | 是否允许传入空值 | 典型用法 |
| --- | --- | --- | :---: | --- |
| **`isa<T>(x)`** | “`x` 是不是 `T`？”（只问真假，不转换） | 返回 `false`；支持多类型 `isa<A, B>(x)` | ❌ 要求非空 | `if (isa<arith::AddIOp, arith::SubIOp>(op))` |
| **`isa_and_nonnull<T>(x)`** | “`x` 非空 **并且** 是 `T` 吗？” | `x` 为空或不是 `T` 都返回 `false` | ✅ 安全 | `if (isa_and_nonnull<memref::AllocOp>(v.getDefiningOp()))` |
| **`cast<T>(x)`** | “**我敢打包票** `x` 一定是 `T`，直接转给我！” | Assertions 开启时**直接 abort 崩溃** | ❌ 要求非空 | `auto intTy = cast<IntegerType>(val.getType());` |
| **`dyn_cast<T>(x)`** | “试着转成 `T`；是就返回新类型，不是就返回空” | 返回空值（`nullptr` 或空句柄，`bool` 为 `false`） | ❌ 要求非空 | `if (auto t = dyn_cast<RankedTensorType>(ty))` |
| **`dyn_cast_or_null<T>(x)`** | 先判 `x` 非空，再做 `dyn_cast<T>` | `x` 为空或不是 `T` 都安全返回空 | ✅ 安全 | `if (auto c = dyn_cast_or_null<arith::ConstantOp>(v.getDefiningOp()))` |

**初学者避坑 3 条铁律**：
1. **`v.getDefiningOp()` 经常返回 `nullptr`**：只要 `v` 是函数参数或循环归纳变量（`BlockArgument`），就没有生产者 Op。绝不要直接写 `dyn_cast<...>(v.getDefiningOp())`——要么用 `dyn_cast_or_null`，要么直接用 MLIR 封装好的模板方法 **`v.getDefiningOp<arith::ConstantOp>()`**（内部已自动判空）。
2. **`cast<T>` 绝不能拿来“猜类型”**：只有在前面已经通过 `isa<T>` 判定，或者接口契约 100% 保证类型时才能写 `cast<T>`；凡是不确定的地方一律用 `if (auto x = dyn_cast<T>(y))`。
3. **LLVM 24 中统一使用 `mlir::isa` / `mlir::cast` / `mlir::dyn_cast`（自由函数）**，取代旧教程里的成员写法 `ty.dyn_cast<...>()`（成员版在 LLVM 20+ 已移除，直接用自由函数才能过编译！）。

```cpp
// 完整示例：组合使用 isa / dyn_cast / cast / getDefiningOp<T>()
void inspectCoralValue(mlir::Value v) {
  mlir::Type ty = v.getType();

  // 1. 不确定是不是 RankedTensorType：用 dyn_cast + if 守卫
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(ty)) {
    mlir::Type elemTy = tensorTy.getElementType();
    // 2. 只做类型判断：用 isa<A, B>
    if (tensorTy.getRank() == 1 && mlir::isa<mlir::IntegerType, mlir::Float32Type>(elemTy)) {
      int64_t blockSize = tensorTy.getDimSize(0);
      (void)blockSize;
    }
  }

  // 3. 已知确定是整数类型后，再安全地用 cast 获取位宽
  if (mlir::isa<mlir::IntegerType>(ty)) {
    unsigned bits = mlir::cast<mlir::IntegerType>(ty).getWidth();
    (void)bits;
  }

  // 4. 安全检查生产者（兼容 BlockArgument 为空指针的情况）
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) {
      int64_t val = intAttr.getInt();
      (void)val;
    }
  }
}
```

### 2. 无异常错误处理：`LogicalResult` 与 `FailureOr<T>`

因为关闭了 C++ 异常，MLIR 函数用返回值显式表达成功或失败：

| 类型 | 构造与判别方法 | 常见用法 |
| --- | --- | --- |
| **`LogicalResult`** | 返回 `success()` / `failure()`；判断用 `succeeded(res)` / `failed(res)` | `matchAndRewrite()` 没匹配上必须 `return failure();`（不是报错，只是告诉框架换下一条规则）；`applyFullConversion()` 失败时写 `if (failed(...)) { signalPassFailure(); return; }` |
| **`FailureOr<T>`** | 类似 `std::optional<T>`，但语义明确是“成功带值 `T` 或失败” | `FailureOr<Value> buf = getBuffer(...); if (failed(buf)) return failure(); Value v = *buf;` |

### 3. `Operation *` 与具名 Op 句柄（为什么有时用 `.` 有时用 `->`？）

这是刚读 MLIR 代码时最容易困惑的语法现象：

```cpp
void handleLoad(mlir::triton::LoadOp loadOp) {
  // loadOp 不是指针，而是一个仅占 8 字节的轻量值包装器（内部只存 1 个 Operation*），
  // 所以永远按值传递（不要写 LoadOp* 或 const LoadOp&）！
  mlir::Value ptr = loadOp.getPtr();       // 用 `.`  调用 tt.load 的专属方法
  mlir::Location loc = loadOp.getLoc();    // 少数常用方法也转发了 `.`
  mlir::Block *blk = loadOp->getBlock();   // 用 `->` 自动解包成通用 Operation*，调用通用方法
  mlir::Operation *raw = loadOp.getOperation();  // 显式拿到通用 Operation*
  (void)ptr; (void)loc; (void)blk; (void)raw;
}
```

### 4. 高频容器、视图与类型/属性族谱

#### （1）高频容器与零拷贝视图

| LLVM/MLIR 类型 | 对比标准 C++ | 关键特性与避坑 |
| --- | --- | --- |
| **`SmallVector<T, N>`** | `std::vector<T>` | 元素个数 `<= N` 时直接分配在栈上，零堆内存分配（`N` 可省略由 LLVM 自动选默认值） |
| **`ArrayRef<T>`** | `std::span<const T>` | 只读数组视图（指针+长度，16 字节），零拷贝接收 `{1, 2}`、`SmallVector`、`std::vector` |
| **`ValueRange` / `TypeRange`** | `ArrayRef<Value>` 增强版 | 可直接传入单个 `Value`、初始化列表 `{a, b}`、`SmallVector<Value>` 或 `op->getOperands()` |
| **`StringRef`** | `std::string_view` | **不拥有内存**！只作函数参数和临时切片，切勿把指向临时 `std::string` 的 `StringRef` 存成成员变量（会悬垂指针） |
| **`DenseMap<K, V>`** | `std::unordered_map` | 开放寻址扁平哈希表，键为 `Value` / `Operation*` 时极快（如 3.1 的 `laneMap`） |
| **`IRMapping`** | `DenseMap<Value, Value>` 专用版 | 专门用于克隆 Region/Op 时映射旧 `Value` → 新 `Value`（`mapping.map(oldV, newV)` / `mapping.lookupOrDefault(v)`） |

#### （2）高频 MLIR `Type` 与 `Attribute` 一览

| 类别 | 具体 C++ 类 | 对应 IR 写法 | 高频读取/构造方法 |
| --- | --- | --- | --- |
| **整数/浮点** | `IntegerType` / `Float32Type` / `Float16Type` | `i1`、`i8`、`i32`、`f32`、`f16` | `ty.getWidth()`、`b.getI32Type()`、`b.getF32Type()` |
| **索引类型** | `IndexType` | `index` | `b.getIndexType()`；**注意**：到 LLVM 降级时必须设 `indexBitwidth = 32` 才对应 RV32 `i32`！ |
| **张量类型** | `RankedTensorType` | `tensor<16xi32>`、`tensor<4x16xf32>` | `ty.getRank()`、`ty.getShape()`、`ty.hasStaticShape()`、`ty.getElementType()` |
| **内存引用** | `MemRefType` | `memref<16x32xi8, strided<[32, 1], offset: ?>, 1>` | `ty.getShape()`、`ty.getLayout().isIdentity()`、`ty.getMemorySpace()`（`1` 常表示片上 DTCM） |
| **向量类型** | `VectorType` | `vector<8xi32>` / `vector<[4]xi32>` | `VectorType::get({8}, i32)`、`ty.isScalable()` |
| **Triton / LLVM 指针** | `tt::PointerType` / `LLVM::LLVMPointerType` | `!tt.ptr<i32>` / `!llvm.ptr` | `ptrTy.getPointeeType()`（注意 LLVM 24 使用不透明指针 `!llvm.ptr`，本身不再带元素类型！） |
| **常用属性** | `IntegerAttr` / `FloatAttr` / `DenseElementsAttr` / `StringAttr` | `16 : i32`、`dense<0> : tensor<16xi32>` | `b.getI32IntegerAttr(16)`、`DenseElementsAttr::get(vecTy, attr)`、`b.getStringAttr("coral")` |

---

## 三、两套 MLIR 改写引擎深入对比与 C++ 实战模板

写 Pass 时只有两大引擎，先选对引擎再动手，能省掉一半调试时间：

| 维度 | 引擎 A：`DialectConversion`（`applyFullConversion`） | 引擎 B：贪心重写（`applyPatternsGreedily`） |
| --- | --- | --- |
| **核心用途** | **跨方言降级 + 改变类型**（如 `tt.*` → `llvm.*`、`!tt.ptr` → `!llvm.ptr`） | **同方言化简、融合、规整、局部替换**（保留大部分其他方言） |
| **Pattern 基类** | `OpConversionPattern<Op>`（带 `OpAdaptor` 参数） | `OpRewritePattern<Op>` |
| **配套对象** | `LLVMTypeConverter` + `LLVMConversionTarget` | 只需 `RewritePatternSet` |
| **漏转换后果** | **立即报错** `failed to legalize operation`（极好的安全网） | 静默保留未匹配的 Op |
| **本教程示例** | Ch02–Ch03 `TritonCoralToLLVM.cpp` | Ch06 `CoralReduceToRvvPass.cpp`、Ch08–Ch09 全部优化 Pass |

### 模板 A：跨方言降级（`OpConversionPattern` — 重点吃透 `op` vs `adaptor`！）

```cpp
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

struct CoralAddPtrLowering : mlir::OpConversionPattern<mlir::triton::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::triton::AddPtrOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter &rewriter) const override {
    // 核心铁律：
    //   1) 取运行时操作数值 -> 用 adaptor.getXxx()（类型已被 TypeConverter 转成 !llvm.ptr / i32）
    //   2) 查高层语义/原指针元素类型 -> 用 op.getXxx().getType()（!llvm.ptr 不透明，已丢失元素类型！）
    mlir::Value llvmPtr = adaptor.getPtr();
    mlir::Value offset = adaptor.getOffset();

    auto origPtrTy = mlir::cast<mlir::triton::PointerType>(op.getPtr().getType());
    mlir::Type elemTy = getTypeConverter()->convertType(origPtrTy.getPointeeType());
    if (!elemTy)
      return rewriter.notifyMatchFailure(op, "unsupported pointee type");

    // LLVM 24 推荐静态 Op::create(builder, loc, ...) 构造新指令
    mlir::Value gep = mlir::LLVM::GEPOp::create(
        rewriter, op.getLoc(), llvmPtr.getType(), elemTy, llvmPtr, mlir::ValueRange{offset});
    rewriter.replaceOp(op, gep);
    return mlir::success();
  }
};
```

> **如何选合法化目标（`ConversionTarget`）？**
> - `target.addLegalDialect<LLVM::LLVMDialect>()`：LLVM 方言所有 Op 直接合法；
> - `target.addIllegalDialect<tt::TritonDialect>()`：Triton 方言所有 Op 必须 100% 降掉；
> - `target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp fn) { ... })`：按条件合法（例如函数签名全部变成合法类型后才放行）。

### 模板 B：同方言优化（`OpRewritePattern` — 重点防止无限循环！）

```cpp
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

struct StripRedundantCast : mlir::OpRewritePattern<mlir::linalg::Mmt4DOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::linalg::Mmt4DOp op, mlir::PatternRewriter &rewriter) const override {
    bool changed = false;
    // 原地修改操作数时必须包在 modifyOpInPlace 中，通知框架重新触发相关 Pattern
    rewriter.modifyOpInPlace(op, [&]() {
      for (mlir::OpOperand &operand : op->getOpOperands()) {
        auto castOp = operand.get().getDefiningOp<mlir::tensor::CastOp>();
        if (!castOp)
          continue;
        auto srcTy = mlir::dyn_cast<mlir::RankedTensorType>(castOp.getSource().getType());
        auto dstTy = mlir::dyn_cast<mlir::RankedTensorType>(castOp.getType());
        if (srcTy && dstTy && srcTy.hasStaticShape() &&
            srcTy.getElementType() == dstTy.getElementType()) {
          operand.set(castOp.getSource());
          changed = true;
        }
      }
    });
    // ⚠️ 防无限循环铁律：只有真正修改了 IR 才 return success()，没改必须 return failure()！
    return changed ? mlir::success() : mlir::failure();
  }
};
```

### 手写结构改写（`OpBuilder` + `walk`）的 3 条保命铁律

1. **临时跳转插入点必须加 `InsertionGuard`**：
   ```cpp
   {
     mlir::OpBuilder::InsertionGuard guard(builder);
     builder.setInsertionPointToStart(&func.getBody().front());
     auto c0 = mlir::arith::ConstantIndexOp::create(builder, loc, 0);
     (void)c0;
   } // 离开花括号自动恢复原插入点！
   ```
2. **严禁边遍历 Block 边删/移指令**：先用 `walk` 把目标 `Operation *` 收集进 `SmallVector<Operation *> worklist`，遍历结束后再统一改写，避免链表迭代器失效。
3. **批量删除旧指令必须逆序（`llvm::reverse`）**：若 `opB` 消费了 `opA` 的结果，先删 `opA` 会立刻触发 `Cannot destroy a value that still has uses!` 断言；按 `for (Operation *op : llvm::reverse(oldOps)) op->erase();` 从后往前删就万无一失。

---

## 四、TableGen（`.td`）、Pass 生命周期与 Python ↔ C++ 握手链

### 1. TableGen（`.td`）到底怎么变成 C++ 代码的？

手写一个 MLIR Pass 或自定义 Dialect（如第 5 章 `tts`、第 7 章 `coral`）需要几十行重复样板代码，TableGen 用声明式 `.td` 文件在 CMake 构建期自动生成 `.inc` 头文件：

```text
Passes.td / Coral.td
   │  CMake 自动调用 mlir-tblgen --gen-pass-decls / --gen-op-decls
   ▼
build/.../Passes.h.inc & CoralOps.{h,cpp}.inc
   │  在 C++ 源码中通过宏开关把生成代码贴进来：
   │    #define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
   │    #include "TritonCoralToLLVM/Passes.h.inc"
   ▼
自动生成基类 ConvertTritonCoralToLLVMBase<Derived> + 命令行开关 --convert-triton-coral-to-llvm
```

### 2. `PassManager` 的两种挂接粒度

- **`pm.addPass(createMyModulePass())`**：Module 级 Pass（`OperationPass<ModuleOp>`），可跨函数改写、修改 `target triple` / `data layout`、或者生成新的 `func.func`（如 Ch02/03 `TritonCoralToLLVM`、Ch08 `CoralKernelEntryPass`）。
- **`pm.addNestedPass<mlir::func::FuncOp>(createMyFuncPass())`**：Function 级 Pass（`OperationPass<func::FuncOp>`），只读写单个函数内部（如 `CoralReduceToRvvPass`、`CoralSinkI1ProducersPass`），MLIR 可并行调度多个函数。

### 3. Triton Python 前端 ↔ C++ 后端握手全链路

```text
用户调用 triton.compile() / kernel[grid](...)
  ├─ 1. parse_options()   ──► 解析 CoralOptions（arch / num_warps / num_stages）
  ├─ 2. hash()            ──► 计算编译缓存指纹（SDK 工具 + start.S/link.ld + entry_codegen.py + 选项）
  │                           ⚠️ 漏算任一文件会导致“改了代码但命中旧缓存没生效”！
  ├─ 3. load_dialects()   ──► 通过 nanobind（triton_coral.cc）调 C++ 注册 coral / tts 方言
  └─ 4. add_stages()      ──► 依次串起三级编译流水线：
        ├─ make_ttir()    ──► Python AST → TTIR（提取函数名与参数签名 kinds）
        ├─ make_llir()    ──► 调 C++ Pass (coral.add_...) → LLVM Dialect → RV32 LLVM IR
        └─ make_elf()     ──► Clang + lld 链接 start.S + entry.c + kernel.o + libcoral_math.a → 静态 ELF
```

---

## 五、Triton 常用算子（`tl.*`）作用与 CoralNPU 降级路线全景表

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

## 六、锁定 LLVM 24 常见 API 避坑清单

| 坑点 | 常见错误写法 | 锁定 LLVM 24 正确写法 |
| --- | --- | --- |
| **类型转换语法** | `ty.dyn_cast<IntegerType>()` | `mlir::dyn_cast<mlir::IntegerType>(ty)`（自由函数） |
| **创建新 Op** | 旧式 `builder.create<arith::AddIOp>(loc, a, b)`（部分新版本触发弃用警告） | 统一用 `arith::AddIOp::create(builder, loc, a, b)` |
| **类型桥接** | `rewriter.createOrFold<UnrealizedConversionCastOp>(...)`（多结果 Op 编译失败） | `getTypeConverter()->materializeTargetConversion(rewriter, loc, dstTy, val)` |
| **独立编译头文件警告** | `clang++ -Wall -Wextra -Werror -I"$sdk/include"`（上游头报 unused-parameter） | 把 `-I` 换为 **`-isystem "$sdk/include"`** |
| **32 位目标索引位宽** | 漏设 `indexBitwidth`，导致 MemRef 描述符生成 64 位偏移 | `LowerToLLVMOptions` 与所有 `*ToLLVMConversionPassOptions` 一律设 `indexBitwidth = 32` |
| **K 循环归约结果归零** | 流水线里调用 `createRemoveDeadValuesPass()` | **LLVM 22–24 必须跳过 `remove-dead-values`**，改用 `Canonicalizer + CSE + LICM`（见 [9.1 节](../ch09-industrial-opt-patterns/01-production-pipeline-and-loop-opt.md)） |

---

## 七、全书统一降级心法图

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
