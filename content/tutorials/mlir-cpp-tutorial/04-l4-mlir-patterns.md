---
title: "L4：MLIR 专有模式与设计思路（核心重点）"
description: "五层嵌套 IR、OpBuilder、Def-Use/RAUW、类型唯一化、classof 三件套、TableGen 与同层重写。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - tutorial
---

> **在 MLIR 中的落点**：嵌套 IR 实体、`OpBuilder`、类型唯一化、`classof` 校验、TableGen 自动生成、遍历与同层模式重写  
> **学习目标**：把 L1~L3 的所有功力串起来，彻底吃透 MLIR 最核心的 **7 大设计思路**，看懂真实 MLIR 源码里的每一个结构。

---

## 4.1 MLIR 的灵魂：五层嵌套 IR、`Attribute`、`Location`、`OpBuilder` 与 Def-Use 链

L1.7 里我们写的最小 IR 是扁平的（只有 `Block -> Operation`），但**真实 MLIR 区别于传统 LLVM IR 最根本的设计，是“俄罗斯套娃”式的嵌套 IR**：

```mermaid
flowchart TD
  M["ModuleOp（本身也是 Operation）"] --> R1["Region（区域）"]
  R1 --> B1["Block（基本块）"]
  B1 --> F["func.func（Operation）"]
  F --> R2["Region（函数体区域）"]
  R2 --> B2["Block（函数基本块）"]
  B2 --> C["arith.constant {value=1} // Attribute"]
  B2 --> L["scf.for {lower=0, upper=4}（嵌套 Operation）"]
  L --> R3["Region（循环体区域）"]
  R3 --> B3["Block（循环基本块）"]
  B3 --> A["arith.addi(%0, %1) // Operands"]
```

读懂真实 MLIR 代码，必须立刻分清这 4 个高频概念：
1. **`Operand` vs `Attribute`**：
   - `Operand` 是运行期流动的 SSA 值（如 `arith.addi(%0, %1)` 里的 `%0, %1`）；
   - `Attribute` 是编译期写死的静态常量元数据（如 `arith.constant {value = 1}`、`scf.for {lower = 0, upper = 4}`、`func.func {sym_name = @loop_demo}`）。
2. **`Location`（源码位置）**：每条指令都背着一份 `loc("demo.py":6)`，用于报错定位与调试信息传递——所以真实 MLIR 里几乎每个 `builder.create<Op>(loc, ...)` **第一个参数都是 `loc`**。
3. **`OpBuilder`（IR 组装工人）**：你不会直接手动 `new Operation` 往 `Block` 里塞，而是先 `builder.setInsertionPointToEnd(&block)` 指定插入点，再调用 `builder.create<...>(loc, ...)`。
4. **Def-Use 链与 RAUW（`replaceAllUsesWith`）**：每个 SSA `Value` 自己记录着“谁用了我”。想把所有用到 `%0` 的地方全部替换成 `%2`，不需要扫遍整个程序，直接顺着 Use 链 $O(\text{uses})$ 改完即可！

### 完整可运行代码：[`examples/L4_04_nested_ir_and_builder.cpp`](/static/mlir-cpp-tutorial/examples/L4_04_nested_ir_and_builder.cpp)

### 实测输出
```text
== 1. OpBuilder 构建出的嵌套 IR（注意 Attribute vs Operand 与 loc）==
func.func {sym_name = @loop_demo}  // loc(demo.py:1) {
  %0 = arith.constant {value = 1} : i32  // loc(demo.py:2)
  %1 = arith.constant {value = 2} : i32  // loc(demo.py:3)
  %2 = arith.constant {value = 99} : i32  // loc(demo.py:4)
  scf.for {lower = 0, step = 1, upper = 4}  // loc(demo.py:5) {
    %3 = arith.addi(%0, %1) : i32  // loc(demo.py:6)
  }
}

== 2. 递归 walk（后序遍历：自动深入 scf.for 内部，无需手写递归）==
  visit: arith.constant @ demo.py:2
  visit: arith.constant @ demo.py:3
  visit: arith.constant @ demo.py:4
  visit: arith.addi @ demo.py:6
  visit: scf.for @ demo.py:5
  visit: func.func @ demo.py:1

== 3. Def-Use 链 RAUW：把所有用到 %0 的地方 O(uses) 直接替换成 %2 ==
  替换前 %0 的使用者数量 = 1
  替换后 %0 的使用者数量 = 0，%2 的使用者数量 = 1
func.func {sym_name = @loop_demo}  // loc(demo.py:1) {
  %0 = arith.constant {value = 1} : i32  // loc(demo.py:2)
  %1 = arith.constant {value = 2} : i32  // loc(demo.py:3)
  %2 = arith.constant {value = 99} : i32  // loc(demo.py:4)
  scf.for {lower = 0, step = 1, upper = 4}  // loc(demo.py:5) {
    %3 = arith.addi(%2, %1) : i32  // loc(demo.py:6)
  }
}
```

---

## 4.2 句柄 + 类型唯一化（Interning）：解决 L1 的 9 次拷贝问题

还记得 L1.7 最小 SSA IR 里，2 条指令就拷贝了 9 次 `Value` 吗？MLIR 的解法叫**类型唯一化（Type Interning）**：

- **实体只存一份**：比如 `i32` 对应的 `TypeStorage`，整个程序只存在 `MLIRContext`（“类型户口本”）的池子里唯一一份；
- **用户手里的 `Type` 只是轻量句柄**：内部只包着一个 8 字节指针 `const TypeStorage *storage_`；
- **一举两得**：
  1. 按值传递、拷贝 `Type` 只需要拷 8 字节（零字符串拷贝）；
  2. 判断两个类型是否相等（`i32a == i32b`），直接比较两个指针地址是否相等——**从逐字符比较变成 $O(1)$ 一次整数比较！**

---

## 4.3 告别 `dynamic_cast`：`classof` + `isa` / `dyn_cast` / `cast` 三件套

LLVM/MLIR 禁用 C++ 原生 RTTI 和 `dynamic_cast`（太慢、需要虚表），改用手写 `classof` 配合三个小模板：

| 函数 | 作用 | 什么时候用 |
| --- | --- | --- |
| `isa<T>(v)` | 只判断“是不是 `T`”（返回 `bool`） | 只需要判断类型，不需要访问派生类成员时 |
| `dyn_cast<T>(v)` | 是 `T` 就返回目标类型，不是就返回空 | 不确定类型、且命中后要访问成员时（**切忌先 `isa` 再 `cast`**） |
| `cast<T>(v)` | 强转成目标类型，转错在 Debug 下 `assert` 崩溃 | 你逻辑上 100% 确定它就是 `T` 时 |

### 完整可运行代码：[`examples/L4_01_rtti_and_interning.cpp`](/static/mlir-cpp-tutorial/examples/L4_01_rtti_and_interning.cpp)

### 实测输出
```text
== (A) isa / dyn_cast / cast ==
  isa<AddOp>(op1) -> 命中: my.add(3, 4)
  dyn_cast<ConstantOp>(op1) -> 未命中，返回 nullptr
  dyn_cast<ConstantOp>(op2) -> 命中，值 = 42

== (B) 类型唯一化：指针相等就是类型相等 ==
  get() 三次调用后，池中实体数量 = 2  (i32 只存了一份)
  i32a == i32b ? true   (比较的只是一个指针，O(1))
  i32a == f32  ? false
  sizeof(Type) = 8 字节 (值传递拷贝成本极低)
```

> ⚠️ **必看细节（为什么真实 MLIR 有时写 `.` 有时写 `->`？）**  
> 在教学示例 `L4_01` 中我们用了传统继承 `struct AddOp : Operation`（这是 **LLVM IR** 的做法），所以 `dyn_cast<AddOp>(op)` 返回的是指针 `AddOp *`，访问成员用箭头 `->`。  
> 而在 **真实 MLIR** 中，`arith::AddIOp` **并不继承 `Operation`**，而是包装着一个 `Operation *` 的值句柄！因此真实代码长这样：
> ```cpp
> // 注意：没有星号 *，addOp 是按值返回的轻量句柄，用点 . 访问方法！
> if (auto addOp = llvm::dyn_cast<mlir::arith::AddIOp>(op)) {
>   mlir::Value lhs = addOp.getLhs();
> }
> // 裸实体指针 Operation * 才用箭头 ->：
> op->getLoc();
> ```

---

## 4.4 读源码不再迷路：区分两组最容易搞混的核心名字

### 第一组：`Operation` vs `Op` vs `OperationName`

| 名字 | 它是什么 | 类型何时已知 | 典型出现位置 |
| --- | --- | --- | --- |
| `Operation *` | **底层通用实体**：操作数、结果、属性、区域都挂在它身上 | 运行期才知道 | 遍历、通用模式、序列化 |
| `Op`（如 `arith::AddIOp`） | **CRTP 强类型薄壳句柄**：只包着一个 `Operation*` | 编译期已知 | 绝大多数手写业务代码 |
| `OperationName` | **唯一化的名字**：内部是指针比较 | — | 方言注册、比较、调试打印 |

**一句话记忆**：`Operation` 是底层实体，`Op` 是带类型的薄壳句柄，两者互转**零成本**：
```cpp
arith::AddIOp typed = /* ... */;                     // 强类型句柄（用 . 访问）
mlir::Operation *raw = typed;                        // 隐式取出底层裸指针（用 -> 访问）
arith::AddIOp back = llvm::cast<arith::AddIOp>(raw); // 再包回强类型句柄
```

### 第二组：`Value` vs `OpResult` vs `BlockArgument`

```mermaid
flowchart TD
  V["Value<br/>值的通用句柄（按值传递，极轻量）"]
  R["OpResult<br/>某个 Operation 产生的结果"]
  A["BlockArgument<br/>函数或基本块的参数（如 %0, %1）"]
  V --> R
  V --> A
```

---

## 4.5 TableGen (ODS)：你写 21 行，它帮你生成 516 行 C++

我们在 L2 看到的那些超长 `OpTrait::NOperands<2>::Impl` 模板，其实都是 **TableGen (ODS)** 从 `.td` 文件自动生成的。

完整 `.td` 文件见 [`examples/ops.td`](/static/mlir-cpp-tutorial/examples/ops.td)（注意：实际编写必须使用**半角美元符 `$`**）：

```tablegen
include "mlir/IR/OpBase.td"

def My_Dialect : Dialect {
  let name = "my";
  let cppNamespace = "::my";
}

class My_Op<string mnemonic, list<Trait> traits = []>
    : Op<My_Dialect, mnemonic, traits>;

def My_AddOp : My_Op<"add", []> {
  let summary = "add two integers";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
}

def My_ConstantOp : My_Op<"constant", []> {
  let summary = "integer constant";
  let arguments = (ins I32Attr:$value);
  let results = (outs I32:$result);
}
```

运行 `mlir-tblgen` 后，这 21 行会展开成 **165 行声明 (`Ops.h.inc`) + 351 行定义 (`Ops.cpp.inc`)**：
- `(ins I32:$lhs, I32:$rhs)` → 自动推导 `OpTrait::NOperands<2>::Impl`，并生成 `getLhs()` / `getRhs()`；
- `(outs I32:$result)` → 自动推导 `OpTrait::OneResult` + `OneTypedResult<IntegerType>::Impl`；
- 免费生成 `AddOp::build(...)` 构造器、`AddOp::verifyInvariantsImpl()` 合法性校验器，以及将在 **L5 降级** 中大显身手的 `AddOpAdaptor`。

---

## 4.6 同方言优化的日常：遍历（`walk`）与不动点贪心重写（`RewritePattern`）

写 MLIR **同方言优化 Pass**（例如常量折叠、代数化简、死代码消除）时，最经典的组合是：
1. **用 `walk` 遍历嵌套 IR**：传一个 Lambda `[&](Operation *op) { ... }`，无需手写递归；
2. **用 `RewritePattern` 写局部规则**：实现 `matchAndRewrite(...)`，不匹配返回 `failure()`，改写完成返回 `success()`；
3. **交给贪心驱动器（`applyPatternsAndFoldGreedily`）**：一轮一轮反复跑，直到**不动点（Fixed Point）**——再跑一轮也没有任何模式能命中为止。

> ⚠️ **写真实 Pattern 的铁律**：在 `matchAndRewrite` 里面修改或删除 IR 时，**必须通过 `PatternRewriter` 完成**（如 `rewriter.replaceOp(op, keep)`、`rewriter.eraseOp(op)`），**绝不能绕开 `rewriter` 直接 `op->erase()`**！因为贪心驱动器内部维护着工作队列，绕开它删节点会立刻触发悬空指针崩溃。

### 完整可运行代码：[`examples/L4_02_walk_and_rewrite.cpp`](/static/mlir-cpp-tutorial/examples/L4_02_walk_and_rewrite.cpp)

### 实测输出
```text
== 优化前 ==
  %0 = const 0
  %1 = const 7
  %2 = add %1, %0
  %3 = mul %2, %1
  %4 = const 1
  %5 = mul %3, %4

== 模式重写（跑到不动点）==
  第 1 轮: 模式 add-zero-fold 命中 %2 -> 已折叠
  第 1 轮: 模式 mul-one-fold 命中 %5 -> 已折叠

== 优化后 ==
  %0 = const 0
  %1 = const 7
  %3 = mul %1, %1
  %4 = const 1

共折叠 2 次；IR 从 6 个操作缩减到 4 个。
```

---

## 4.7 编译器代码的两条红线：树状所有权 + 无异常错误处理

1. **红线一（所有权清晰，绝不手写 `delete`）**：`MLIRContext` → `Module`（`OwningOpRef`）→ `Region` → `Block` → `Operation`，全部用 `std::unique_ptr` 表达树状所有权；只读传 `const &`，移交所有权用 `std::move`。
2. **红线二（禁用 C++ 异常，用返回值表达错误）**：规则没匹配返回 `LogicalResult`，带值返回用 `FailureOr<T>` / `Result<T>`，严重错误用 `llvm::Error` / `emitError()`。

### 完整可运行代码：[`examples/L4_03_ownership_and_error.cpp`](/static/mlir-cpp-tutorial/examples/L4_03_ownership_and_error.cpp)

### 实测输出（观察自动级联析构顺序）
```text
== 成功的构建（注意离开作用域时的析构顺序）==
  构建成功，操作数 = 3
[析构] Module 释放
  [析构] Region 释放，里面 3 个操作随之释放
    [析构] arith.addi 释放
    [析构] arith.addi 释放
    [析构] arith.addi 释放
  —— 离开作用域，整棵 IR 自动释放，零泄漏

== 失败的构建：不抛异常，返回错误信息 ==
  ok() = false
  错误信息 = 操作数量必须为正数

== 所有权只能移动，不能拷贝（编译器帮你拦错）==
  移动后 a 是否为空: 是
  移动后 b 是否持有 Module: 是
[析构] Module 释放
  [析构] Region 释放，里面 0 个操作随之释放
```

### 本章动手练习（附参考提示）
1. 在 `examples/L4_02_walk_and_rewrite.cpp` 中增加第 3 个模式 `ConstMulFold`：当 `mul` 的左右操作数都是常量时，直接把 `%3 = mul %1, %1` 折叠成 `const 49`！
2. 在 `examples/L4_04_nested_ir_and_builder.cpp` 的 `scf.for` 内部再嵌套一层 `scf.if`，重新编译运行观察 `walk()` 的后序遍历顺序。

<details>
<summary>点击查看练习参考思路</summary>

- **练习 1**：在 `ConstMulFold::matchAndRewrite` 中，检查 `op.name == "mul"`，分别调用 `auto l = findConst(block, op.lhs); auto r = findConst(block, op.rhs);`；若 `l && r` 都存在，直接原地把 `op.name = "const"; op.constVal = (*l) * (*r);` 返回 `LogicalResult::Success`（注意别忘了在 `main()` 里把它 `push_back` 进 `patterns`）。
- **练习 2**：先 `builder.setInsertionPointToEnd(&loopBody);` 创建 `scf.if`，再给 `ifOp->addRegion().addBlock()`，把插入点切到 `ifBody` 后创建 `arith.addi`。运行后你会看到 `walk()` 先访问最内层的 `arith.addi`，再依次往外访问 `scf.if` → `scf.for` → `func.func`。

</details>

---

👉 下一站（降级全解与真实源码破译）：[L5 MLIR 渐进式降级与 Dialect Conversion（核心重点）](./05-l5-progressive-lowering)
