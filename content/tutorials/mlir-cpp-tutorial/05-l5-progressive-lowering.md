---
title: "L5：MLIR 渐进式降级与 Dialect Conversion（核心重点）"
description: "Progressive Lowering、ConversionTarget、TypeConverter、OpAdaptor、unrealized_conversion_cast 与真实上游源码破译。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - lowering
  - tutorial
---

> **在 MLIR 中的落点**：跨方言降级 Pass、`ConversionTarget`、`TypeConverter`、`OpConversionPattern`、`--reconcile-unrealized-casts`  
> **学习目标**：L4 讲的是“IR 怎么设计、怎么在同一层里优化”；这一章攻克 MLIR 最核心的下半场——**如何把高层方言一步步降级（Lowering）到低层方言乃至 LLVM IR / 硬件机器码**，最后逐行破译一段真实的 MLIR 上游降级源码！

---

## 5.1 为什么 MLIR 要“渐进式降级（Progressive Lowering）”？

传统编译器往往只有一层大一统 IR（例如直接把前端 AST 翻译成 LLVM IR）。但对于 AI 编译器或领域特定语言，**一步到位会丢掉所有高层语义**——一旦矩阵乘法变成 3 重 `for` 循环加指针偏移，编译器就很难再看出“这原本是个矩阵乘，可以做分块（Tiling）和算子融合”。

MLIR 的核心哲学是**像下楼梯一样一层一层降级**：**每一层只做它最擅长的优化，做完再降到下一层**！

```mermaid
flowchart TD
  L1["高层算子层 (TOSA / StableHLO / Linalg on Tensor)<br/>✨ 优化：算子融合、分块 (Tiling)、布局变换"]
  L2["内存化层 (Bufferization: tensor -> memref)<br/>✨ 优化：显式内存分配、缓冲区复用、消除多余拷贝"]
  L3["结构化控制流 + 向量层 (SCF + Vector + Arith)<br/>✨ 优化：循环展开、SIMD 向量化、常量折叠"]
  L4["控制流图层 (CF: cf.br / cf.cond_br + Arith)<br/>✨ 动作：把结构化 for/if 拆成基本块跳转"]
  L5["LLVM 方言层 (llvm.*)<br/>✨ 动作：对齐 LLVM 类型系统 (!llvm.ptr, i64)"]
  L6["LLVM IR (.ll) -> 目标机器码 / JIT 执行<br/>✨ 优化：指令选择、寄存器分配、指令调度"]

  L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

**一眼看懂渐进式降级的威力**：  
不管上面来了 PyTorch、TensorFlow 还是你自己写的 Toy 语言，只要都能降到 `linalg` 或 `scf`，底下所有中后端优化和硬件代码生成**全部自动复用**！

---

## 5.2 两套重写引擎对照：优化 vs 降级

初学者最容易把 L4.6 的“贪心重写”和本章的“方言转换”混为一谈。一张表彻底分清：

| 维度 | `Greedy Pattern Rewrite`（同层优化） | `Dialect Conversion`（跨方言降级） |
| --- | --- | --- |
| **典型目标** | 化简、常量折叠、代数恒等变换（`x + 0 -> x`） | 把高层方言翻译成低层方言（`arith -> llvm`、`linalg -> scf`） |
| **是否强制校验目标合法性** | 否（能匹配多少算多少） | **是**（通过 `ConversionTarget` 严格验收！） |
| **是否需要同时改类型** | 通常不需要 | **经常需要**（通过 `TypeConverter` 把 `tensor` 变 `memref`、`index` 变 `i64`） |
| **Pattern 基类** | `RewritePattern` / `OpRewritePattern<Op>` | `OpConversionPattern<Op>`（多一个 `OpAdaptor` 参数！） |
| **驱动函数** | `applyPatternsAndFoldGreedily(...)` | `applyPartialConversion(...)` / `applyFullConversion(...)` |

---

## 5.3 Dialect Conversion 核心四大件（写任何降级 Pass 都离不开）

### 1. `ConversionTarget`（合法性裁判）
降级前，你要先给裁判一份“黑名单 / 白名单”：
- **`addLegalDialect<...>`（合法）**：这些方言的操作允许留下来；
- **`addIllegalDialect<...>`（非法）**：这些方言的操作**必须全部被改写掉**，漏掉任何一个都会报错；
- **`addDynamicallyLegalOp<...>`（动态合法）**：同一个操作，**满足条件才合法**！最经典例子：`func.return` 只有当它的操作数类型全部变成新类型（如 `!llvm.ptr`）时才算合法，否则必须触发降级模式更新它的类型。

### 2. `TypeConverter`（类型转换器）
降级往往伴随着数据表示的变化，例如：
- `vec<4xi32>` → `memref<4xi32>`（从抽象值变成内存缓冲区）；
- `memref<4xi32>` → `!llvm.ptr`（从带形状的缓冲区变成底层裸指针）。

你把类型映射规则注册进 `TypeConverter`，框架会在需要的时候自动帮你查表转换类型。

### 3. `OpConversionPattern<Op>` 与 `OpAdaptor`（降级最容易踩坑的地方！）
写 `OpConversionPattern` 时，函数签名长这样：
```cpp
LogicalResult matchAndRewrite(
    AddIOp op,                  // 旧操作（它的操作数还是旧类型！）
    OpAdaptor adaptor,          // 适配器：里面装的才是 TypeConverter 转换后的新类型操作数！
    ConversionPatternRewriter &rewriter) const override;
```
> ⭐ **核心重点**：降级时**永远要从 `adaptor.getLhs()` / `adaptor.getRhs()` 拿操作数**，不要去拿 `op.getLhs()`！因为上游指令可能已经先一步降级成了新类型，`adaptor` 里装的才是能直接喂给新方言指令的合法操作数。

### 4. `Partial` vs `Full` Conversion 与 `builtin.unrealized_conversion_cast`（胶水转换！）
这是很多 MLIR 新手看了半年还一头雾水的问题：**命令行里那个 `--reconcile-unrealized-casts` 到底是干嘛的？**

- 在**渐进式降级**里，我们往往把多个方言拆成多个独立的 Pass（先跑 `--convert-arith-to-llvm`，再跑 `--convert-func-to-llvm`）。
- 当第 1 趟 **局部降级（`applyPartialConversion`）** 把 `high.vec_add` 降成了 `mid.loop_add`（结果类型变成 `memref<4xi32>`），但下游的 `func.return` 还没降级、仍然期待 `vec<4xi32>` 时——**类型对不上了！**
- 此时框架会自动在中间插一条临时胶水指令：
  ```mlir
  %cast0 = builtin.unrealized_conversion_cast %2 : memref<4xi32> to vec<4xi32>
  ```
- 等到下一趟降级把下游也全部转成 `!llvm.ptr` 后，胶水链变成了 `!llvm.ptr -> memref -> vec -> !llvm.ptr`（首尾绕回同一个类型！）。
- 最后运行 **`--reconcile-unrealized-casts`**：它追踪整条胶水链，把首尾类型抵消的胶水一键全部撕掉，得到干干净净的底层 IR！

---

## 5.4 纯 C++ 零依赖实战：亲手跑通迷你渐进式降级引擎

完整可运行源码见 [`examples/L5_01_progressive_lowering.cpp`](/static/mlir-cpp-tutorial/examples/L5_01_progressive_lowering.cpp)。  
它用纯 C++17 完整实现了上面的四大件，并演示了 **两趟降级（`high` → `mid` → `low`）+ 胶水自动插入 + `reconcileUnrealizedCasts` 撕胶水 + 漏写规则被 `FullConversion` 拦住**的全过程！

### 实测输出（逐段细看每一步的变化！）
```text
== 0. 初始高层 IR（high 方言，操作 vec<4xi32>）==
  %0 = high.const() -> vec<4xi32>
  %1 = high.const() -> vec<4xi32>
  %2 = high.vec_add(%0 : vec<4xi32>, %1 : vec<4xi32>) -> vec<4xi32>
  func.return(%2 : vec<4xi32>)

== 1. 第 1 趟局部降级后（high -> mid；自动插入胶水 cast 衔接 func.return）==
  %0 = mid.alloc_const() -> memref<4xi32>
  %1 = mid.alloc_const() -> memref<4xi32>
  %2 = mid.loop_add(%0 : memref<4xi32>, %1 : memref<4xi32>) -> memref<4xi32>
  %cast0 = builtin.unrealized_conversion_cast(%2 : memref<4xi32>) -> vec<4xi32>
  func.return(%cast0 : vec<4xi32>)

== 2. 第 2 趟全量降级后（mid -> low；出现可首尾抵消的胶水 cast 链）==
  %0 = low.llvm_const() -> !llvm.ptr
  %1 = low.llvm_const() -> !llvm.ptr
  %2 = low.llvm_add(%0 : !llvm.ptr, %1 : !llvm.ptr) -> !llvm.ptr
  %cast1 = builtin.unrealized_conversion_cast(%2 : !llvm.ptr) -> memref<4xi32>
  %cast0 = builtin.unrealized_conversion_cast(%cast1 : memref<4xi32>) -> vec<4xi32>
  %cast2 = builtin.unrealized_conversion_cast(%cast0 : vec<4xi32>) -> !llvm.ptr
  func.return(%cast2 : !llvm.ptr)

== 3. 运行 reconcile-unrealized-casts 后（成功消除 3 个胶水 cast！）==
  %0 = low.llvm_const() -> !llvm.ptr
  %1 = low.llvm_const() -> !llvm.ptr
  %2 = low.llvm_add(%0 : !llvm.ptr, %1 : !llvm.ptr) -> !llvm.ptr
  func.return(%2 : !llvm.ptr)

== 4. 反例：故意漏写降级规则时，FullConversion 自动拦截 ==
  [转换失败] FullConversion 发现无法降级的非法操作: high.unknown_op
  applyFullConversion 结果: Failure (成功拦住漏降级的非法操作!)
```

---

## 5.5 成果检验：逐行破译一段真实的 MLIR 上游降级源码！

现在你已经学完 L0~L5，来检验一下实战成果——下面是一段**真实风格的 MLIR `arith` → `llvm` 降级源码**，看看每一行分别对应我们学过的哪一层知识：

```cpp
// ① L1 命名空间 + L1 结构体继承 + L1 类模板（指定要降级的操作 arith::AddIOp）
struct AddIOpLowering : public mlir::OpConversionPattern<mlir::arith::AddIOp> {
  // ② L1 继承基类构造函数（using 复用）
  using OpConversionPattern<mlir::arith::AddIOp>::OpConversionPattern;

  // ③ L3 LogicalResult 无异常返回 + L4 强类型句柄 AddIOp（按值传）
  //    + L5 OpAdaptor（新类型操作数）+ L1 引用 &（可修改 IR 的 rewriter）
  mlir::LogicalResult matchAndRewrite(
      mlir::arith::AddIOp op,
      OpAdaptor adaptor,
      mlir::ConversionPatternRewriter &rewriter) const override {

    // ④ L4 强类型句柄用点 . 查类型，L5 TypeConverter 转换目标类型
    mlir::Type newResType = getTypeConverter()->convertType(op.getType());
    if (!newResType)
      return mlir::failure();  // ⑤ L3 失败不抛异常，返回 failure()

    // ⑥ L4 通过 rewriter（而不是直接 delete）+ L4 Location（op.getLoc()）
    //    + L5 从 adaptor 取已转换的左右操作数，原地替换成 llvm::AddOp！
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddOp>(
        op, newResType, adaptor.getLhs(), adaptor.getRhs());

    return mlir::success();    // ⑦ L3 返回成功
  }
};
```

**怎么样？** 放在学本教程之前像“外星天书”的代码，现在是不是**每一行、每一个符号都清清楚楚**了？

---

## 5.6 实战闭环：把真实 MLIR 跑一遍（`arith` → LLVM IR → JIT）

最后回到真实 MLIR 工具链（以 LLVM/MLIR 15 为例），把所有知识点连成完整闭环。

写一段 6 行的 `demo.mlir`：
```mlir
func.func @main() {
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %sum = arith.addi %c2, %c3 : i32
  vector.print %sum : i32
  return
}
```

三步走：
```bash
# 1. 多方言渐进降级到 LLVM 方言，最后用 --reconcile-unrealized-casts 撕掉过渡胶水！
mlir-opt-15 demo.mlir \
  --convert-arith-to-llvm --convert-vector-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts > demo.ll.mlir

# 2. 翻译为标准 LLVM IR（.ll）
mlir-translate-15 --mlir-to-llvmir demo.ll.mlir -o demo.ll

# 3. JIT 直接执行 @main
mlir-cpu-runner-15 -e main -entry-point-result=void \
  --shared-libs=/path/to/libmlir_c_runner_utils.so demo.ll.mlir
```

降级后的 `demo.ll.mlir`：
```mlir
module attributes {llvm.data_layout = ""} {
  llvm.func @printNewline()
  llvm.func @printI64(i64)
  llvm.func @main() {
    %0 = llvm.mlir.constant(5 : i32) : i32
    %1 = llvm.mlir.constant(5 : i64) : i64
    llvm.call @printI64(%1) : (i64) -> ()
    llvm.call @printNewline() : () -> ()
    llvm.return
  }
}
```

JIT 最终输出：`5`。  
现在你看这一小段输出，就能同时看透背后发生的两件大事：
1. **L4 贪心折叠模式**：在降级前把 `2 + 3` 直接在编译期折成了 `constant(5)`；
2. **L5 渐进式降级 + 胶水清理**：多个 `--convert-*-to-llvm` Pass 按 Partial Conversion 接力把 `arith`/`vector`/`func`/`cf` 逐个翻译到 `llvm` 方言，最后 `--reconcile-unrealized-casts` 清理干净！

### 本章动手练习（附参考提示）
1. 在 `examples/L5_01_progressive_lowering.cpp` 里给 `high` 方言新增一条 `high.vec_mul` 指令，并分别注册 `high.vec_mul -> mid.loop_mul` 和 `mid.loop_mul -> low.llvm_mul` 两条降级模式，跑通完整两趟降级。
2. 尝试把第 2 趟里的 `addDynamicallyLegalOp("func.return", ...)` 注释掉，改成直接 `addLegalDialect("func")`，运行观察 `reconcileUnrealizedCasts` 还能不能撕掉胶水（为什么不能？）。

<details>
<summary>点击查看练习参考思路</summary>

- **练习 1**：只需要在 `stage1Patterns` 增加 `SimpleOpLowering("high.vec_mul", "mid", "loop_mul")`，在 `stage2Patterns` 增加 `SimpleOpLowering("mid.loop_mul", "low", "llvm_mul")`——感受 MLIR 降级规则“模块化可插拔”的爽感！
- **练习 2**：去掉动态合法性后，`func.return` 一直保持合法状态、没有被降级，它仍然期待旧类型 `vec<4xi32>`；此时胶水链是从 `!llvm.ptr -> memref<4xi32> -> vec<4xi32>`，**首尾类型不同**，因此 `reconcileUnrealizedCasts` 不能撕掉它——这也正是为什么 MLIR 里 `func.return` 必须靠 `DynamicallyLegal` 驱动类型更新。

</details>

---

## 5.7 工程衔接：真实 MLIR 仓库里的 `PassManager`、`OperationPass` 与 `CMakeLists.txt`

当你合上本教程、第一次打开真实 MLIR 仓库（例如官方 Toy Tutorial 或 `llvm-project/mlir`）时，还会碰到最后三块“工程粘合剂”，花 2 分钟认个脸熟即可无缝衔接：

### 1. `PassManager`：把多个 Pass 串成流水线（Pipeline）
写好各个优化/降级 Pass 后，怎么按顺序调度它们？靠 `mlir::PassManager`：
```cpp
mlir::PassManager pm(&context);
pm.addPass(mlir::createCanonicalizerPass());          // ① 先做同层化简/常量折叠 (L4)
pm.addPass(mlir::createConvertArithToLLVMPass());     // ② 局部降级 arith -> llvm (L5)
pm.addPass(mlir::createConvertFuncToLLVMPass());      // ③ 降级 func -> llvm (L5)
pm.addPass(mlir::createReconcileUnrealizedCastsPass()); // ④ 撕掉过渡胶水 cast (L5)

if (mlir::failed(pm.run(module)))                     // 返回 LogicalResult（不抛异常！）
  return 1;
```
> 命令行 `mlir-opt --pass-a --pass-b` 底层干的就是把这些 Pass 依次 `addPass` 进 `PassManager` 然后 `pm.run(module)`！

### 2. 为什么常见 `OperationPass<func::FuncOp>`？（多线程并行的秘密）
你在真实源码里会看到两种 Pass 粒度：
- **`OperationPass<ModuleOp>`**：作用于整个模块（例如跨函数内联、全局符号降级），单线程跑整个 `ModuleOp`；
- **`OperationPass<func::FuncOp>`**：只读写单个函数内部（例如函数内常量折叠、`arith -> llvm`）。因为各个函数彼此隔离，MLIR 的 `PassManager` 默认会**自动开多线程并行跑所有函数**——前提是你的函数级 Pass **绝不能偷偷修改函数外部的其他函数或全局模块**！

### 3. `CMakeLists.txt` 里 `.td` 是怎么变成 `.h.inc` / `.cpp.inc` 的？
你不用每次手动敲 `mlir-tblgen`，真实 MLIR 工程在 `CMakeLists.txt` 里用两行宏自动完成代码生成：
```cmake
set(LLVM_TARGET_DEFINITIONS Ops.td)
mlir_tablegen(Ops.h.inc -gen-op-decls)   # 编译时自动生成 Ops.h.inc
mlir_tablegen(Ops.cpp.inc -gen-op-defs)  # 编译时自动生成 Ops.cpp.inc
add_public_tablegen_target(MyOpsIncGen)  # 把生成任务挂进 CMake 依赖图
```
构建项目时，CMake 会先调用 `mlir-tblgen` 把 `.td` 展开成 `build/` 目录下的 `.inc` 文件，再编译包含它们的 `.cpp` 源码。

---

## 下一步学习建议

到这里你已经具备阅读并上手编写 MLIR C++ Pass 的完整基础，推荐接下来按这个顺序实战：
1. 在终端运行 `make run` 把本教程 **16 个零依赖示例**全部亲手跑一遍，做完各章动手练习；
2. 通读并动手跑 **MLIR 官方 Toy Tutorial（第 1~6 章）**：每一章都能在本教程的 L1~L5 里找到精确映射；
3. 挑一个上游简单方言（如 `mlir/lib/Conversion/ArithToLLVM/ArithToLLVM.cpp`）直接读源码，把 [L3 速查表](./03-l3-llvm-utils) 留在手边随时翻查。

---

👉 返回总目录：[README.md](./index)
