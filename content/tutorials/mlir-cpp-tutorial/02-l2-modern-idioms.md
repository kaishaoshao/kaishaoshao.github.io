---
title: "L2：现代惯用法（读懂即可）"
description: "模板特化、if constexpr、enable_if、CRTP、Traits 空标签类与 Trait vs Interface。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - tutorial
---

> **在 MLIR 中的落点**：`mlir::Op`、`OpTrait`、`OpInterface`  
> **学习心态（重要！）**：这一层看起来尖括号特别多，很多小白在这里被劝退。但记住优先级是**“读懂即可”**——MLIR 的大部分模板代码都是 TableGen 自动生成的，你不需要自己手写花哨模板，只要打开源码时**能认出它在干什么、不发怵**就过关！

---

## 2.1 模板特化（Template Specialization）：给“通用模具”开特例

### 名词与原理
在 L1 里我们学了模板 `template <typename T>`，它对所有类型一视同仁。  
但如果我想：“大部分类型默认返回 `unknown`，唯独 `int` 返回 `i32`、`float` 返回 `f32`、任何指针类型 `U*` 返回 `ptr<...>`”——这就叫**模板特化**：
- **全特化**：把模板参数全部钉死成具体类型，写成 `template <> struct TypeName<int> { ... };`。
- **偏特化**：只限定一部分特征（比如限定它是一个指针 `U*`），写成 `template <typename U> struct TypeName<U *> { ... };`。

在 MLIR 源码里，`llvm::DenseMapInfo<T>`、`mlir::TypeID`、`mlir::OpTrait::NOperands<N>::Impl` 到处都是模板特化。

---

## 2.2 编译期分支：`if constexpr` 与 `std::enable_if`

### 名词与原理
普通的 `if (条件)` 是在程序**跑起来之后**判断走哪条路；而**编译期分支**是在**编译阶段**就根据类型特征决定保留哪段代码，另一段直接被编译器扔掉：
- **现代 C++17 写法（直观）**：`if constexpr (std::is_integral_v<T>) { ... }`；
- **LLVM/MLIR 老代码写法（经常在头文件里见到）**：`std::enable_if<条件, int>::type = 0`，利用 SFINAE 规则在条件不满足时把某个函数重载屏蔽掉。看到 `enable_if` 不用怕，直接把它心里翻译成**“只有满足尖括号里条件的类型才能调用我”**即可！

### 完整可运行代码：[`examples/L2_01_template_specialization.cpp`](/static/mlir-cpp-tutorial/examples/L2_01_template_specialization.cpp)

### 实测输出
```text
== 1. 模板特化（根据类型在编译期分派）==
  TypeName<int>    = i32
  TypeName<float>  = f32
  TypeName<int*>   = ptr<...>
  TypeName<double> = unknown

== 2. 编译期分支（if constexpr）==
  [if constexpr] 42 是整数类型 -> 可做位运算
  [if constexpr] 3.14 是浮点类型 -> 走 IEEE-754

== 3. 老代码里常见的 std::enable_if ==
  kindByEnableIf(42)    = 整数重载命中 (enable_if)
  kindByEnableIf(3.14f) = 浮点重载命中 (enable_if)
```

---

## 2.3 CRTP 与 Traits 空标签类：逐行翻译真实 MLIR 的 `Ops.h.inc`

你打开任何一个 MLIR 方言生成的 `Ops.h.inc`，第一眼都会撞上这段“天书”：

```cpp
class AddOp : public ::mlir::Op<
      AddOp,
      ::mlir::OpTrait::ZeroRegions,
      ::mlir::OpTrait::OneResult,
      ::mlir::OpTrait::OneTypedResult<::mlir::IntegerType>::Impl,
      ::mlir::OpTrait::ZeroSuccessors,
      ::mlir::OpTrait::NOperands<2>::Impl,
      ::mlir::OpTrait::OpInvariants> {
public:
  using Op::Op;
  using Op::print;
  using Adaptor = AddOpAdaptor;
};
```

现在我们把它拆成两个极好懂的概念：

### 概念 A：CRTP（奇异递归模板模式）—— 和 L1.8 的虚函数正面对比！
还记得 L1.8 [`L1_08_lambda_and_virtual.cpp`](/static/mlir-cpp-tutorial/examples/L1_08_lambda_and_virtual.cpp) 里实测的数字吗？
- 用传统 `virtual` 虚函数：`VirtualAddOp` 只有两个 `int`（8 字节），却膨胀成了 **16 字节**（多了 8 字节隐藏虚表指针 `vptr`），且每次调用都要运行期查虚表；
- 而 **CRTP** 把派生类自己作为模板参数传给基类：`class AddOp : public Op<AddOp>`。基类在编译期就知道派生类叫 `ConcreteType`，直接用 `static_cast<ConcreteType *>(this)` 静态转过去调用派生类方法——**彻底干掉虚表指针，零运行时开销！**

### 概念 B：Traits（空标签类）
后面那一串 `OpTrait::ZeroRegions`、`OpTrait::OneResult`、`OpTrait::NOperands<2>::Impl`，在 C++ 层面就是一组**空的标签结构体**（外加少量静态混入方法）。
- 得益于 C++ 的**空基类优化（EBO）**，继承这些空标签类**占 0 字节内存**；
- 却能在编译期用 `std::is_base_of<Trait, OpT>::value` 查出“这个操作有没有副作用（`Pure`）”、“满不满足交换律（`Commutative`）”。

### 完整可运行代码：[`examples/L2_02_crtp_and_traits.cpp`](/static/mlir-cpp-tutorial/examples/L2_02_crtp_and_traits.cpp)

### 实测输出（对比 L1.8 的 16 字节，看最后三行零开销铁证！）
```text
== CRTP：接口只写一次，派生类自动获得 ==
  my.add(3, 4)
  my.load(%addr8)

== Traits：能力编码进类型，编译期可查 ==
  hasTrait<AddOp, Pure>()        = true
  hasTrait<LoadOp, Pure>()       = false
  hasTrait<AddOp, Commutative>() = true

== 编译期分支（if constexpr）==
  [my.add] 支持交换律，可以把常量操作数统一挪到右边！
  [my.load] 不支持交换律，不能随便交换操作数。

== 零开销证据 ==
  sizeof(AddOp)         = 8 字节 (正好两个 int，没有多余字节)
  sizeof(LoadOp)        = 4 字节 (正好一个 int)
  is_polymorphic<AddOp> = false  (没有虚函数表!)
```

| 对比维度 | L1.8 传统虚函数 (`VirtualAddOp`) | L2.3 CRTP + Traits (`AddOp`) |
| --- | --- | --- |
| `sizeof(含两个 int)` | **16 字节**（含 8 字节虚表指针） | **8 字节**（零额外内存） |
| `std::is_polymorphic` | `true` | `false` |
| 分派时机 | 运行期查虚表 | 编译期静态绑定（可直接内联） |

---

## 2.4 一张表分清 `Trait` vs `Interface`

小白读 MLIR 最常问：既然有了 `OpTrait`，为什么还有 `OpInterface`？

| 维度 | `OpTrait`（特征标签） | `OpInterface`（操作接口） |
| --- | --- | --- |
| **本质** | 编译期标签 / 模板混入 | 一组可动态查询与调用的方法 |
| **查询方式** | 编译期 `hasTrait`（或 `op->hasTrait<...>()`） | 运行期 `dyn_cast<MyInterface>(op)` |
| **运行时开销** | 无（或极低） | 有（虚分派 / 概念模型查找） |
| **典型例子** | `Pure`、`Commutative`、`OneResult` | `MemoryEffectOpInterface`、`InferTypeOpInterface` |

**一句话记忆**：能在编译期贴死的通用属性用 **Trait**；当你不知道具体是哪个操作、但想在运行期统一调用“请帮我推导结果形状”这类多态行为时，用 **Interface**。

### 本章动手练习（附参考提示）
1. 在 `examples/L2_01_template_specialization.cpp` 里为 `bool` 增加一个全特化 `TypeName<bool>` 返回 `"i1"`，验证输出。
2. 在 `examples/L2_02_crtp_and_traits.cpp` 里新增一个空标签 `struct Terminator {};` 和 `struct ReturnOp : Op<ReturnOp>, Terminator`，验证 `sizeof(ReturnOp)` 是否不受空标签影响。

<details>
<summary>点击查看练习参考思路</summary>

- **练习 1**：照着 `TypeName<int>` 写一个全特化：
  ```cpp
  template <>
  struct TypeName<bool> {
    static const char *get() { return "i1"; }
  };
  ```
- **练习 2**：若 `ReturnOp` 里放一个 `int retVal;`，继承 `Op<ReturnOp>, Terminator` 后 `sizeof(ReturnOp)` 依然是 **4 字节**（如果 `ReturnOp` 没有任何成员变量，C++ 规定空类对象大小至少为 1 字节以保证不同对象地址不同，但加上任意成员后空基类就完全占 0 字节）。

</details>

---

👉 下一站：[L3 LLVM 工具库（高频查表）](./03-l3-llvm-utils)
