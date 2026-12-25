---
title: "L1：语言基础（必会）"
description: "命名空间、类与对象、const &、模板、std::move、unique_ptr、Lambda、虚函数与报错避坑。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - tutorial
---

> **在 MLIR 中的落点**：函数签名、生命周期、零拷贝借用与回调多态  
> **学习目标**：彻底搞懂 8 个必会 C++ 基石语法，亲手编译跑通 8 个从简单到实战的 `.cpp` 程序，并避开新手最常踩的 4 个报错坑。这一层**不要跳过**，每看懂一个概念，MLIR 源码就会清晰一大片。

---

## 1.1 命名空间（`namespace`）：给代码加上“姓氏”

### 名词与原理
在一个大型编译器工程里，算术模块有 `AddOp`，张量模块也有 `AddOp`。如果没有隔离，编译器会报“名字重定义错误”。  
`namespace` 的作用就是给代码加上“姓氏”，用双冒号 `::`（作用域解析符）指明你要的是哪一家的东西，例如：
- `std::string`：C++ 标准库（`std`）里的字符串；
- `mlir::arith::AddIOp`：`mlir` 里的 `arith` 方言里的整数加法操作。

### 完整可运行代码：[`examples/L1_01_namespace.cpp`](/static/mlir-cpp-tutorial/examples/L1_01_namespace.cpp)

```cpp
namespace arith {
struct AddOp {
  std::string desc() const { return "arith::AddOp (标量整数/浮点加法)"; }
};
}  // namespace arith

namespace tensor {
struct AddOp {
  std::string desc() const { return "tensor::AddOp (张量逐元素加法)"; }
};
}  // namespace tensor
```

### 实测输出
```text
1. 完整限定名访问:
   arith::AddOp (标量整数/浮点加法)
   tensor::AddOp (张量逐元素加法)
2. 嵌套命名空间:
   mlir::detail::version() = 17
3. 局部 using 声明:
   arith::AddOp (标量整数/浮点加法)
```

> **MLIR 避坑守则**：头文件（`.h`）里**绝不要写** `using namespace mlir;`（会污染所有包含这个头文件的人），始终写完整的 `mlir::Operation` 或只在 `.cpp` 里局部 `using`。

---

## 1.2 类与对象（`struct` / `class`、构造/析构、初始化列表、`static`）

### 名词与原理
1. **`struct` vs `class`**：两者在 C++ 里能力完全一样，唯一区别是默认访问权限：`struct` 默认 `public`（公开，适合纯数据包），`class` 默认 `private`（私有，适合封装复杂状态）。
2. **成员初始化列表**：构造函数后跟 `: name_(...), numOperands_(...)`，是在成员变量诞生的瞬间直接给初值，比进入 `{}` 再赋值少一次默认构造。
3. **析构函数（`~MiniOp()`）**：对象离开大括号 `{}` 时**自动触发**，且按“后创建的先销毁（LIFO）”顺序执行。
4. **函数末尾的 `const`**：如 `int getNumOperands() const`，向编译器承诺“我只读不改”。
5. **`static` 成员**：属于整个类，所有对象共用同一份数据（不需要创建对象就能用 `MiniOp::getAliveCount()` 访问）。

### 完整可运行代码：[`examples/L1_02_class_and_object.cpp`](/static/mlir-cpp-tutorial/examples/L1_02_class_and_object.cpp)

### 实测输出（重点观察 `op2` 先于 `op1` 析构）
```text
struct ValueInfo: %0 : i32

进入作用域前，存活对象数 = 0
  [构造] 创建操作 arith.addi（当前存活对象数 = 1）
  [构造] 创建操作 arith.constant（当前存活对象数 = 2）
  读取 op1: name=arith.addi, operands=2
  读取 op2: name=arith.constant, operands=0
  [析构] 销毁操作 arith.constant（当前存活对象数 = 1）
  [析构] 销毁操作 arith.addi（当前存活对象数 = 0）
离开作用域后，存活对象数 = 0
```

---

## 1.3 值传递 vs 指针 `*` vs 引用 `&` vs 零拷贝借用 `const &`

### 名词与原理
在 MLIR 的函数签名里，你 90% 的时间都在和这 4 种传参方式打交道：

| 写法 | 生活类比 | 是否拷贝 | 能否改原件 | 能否为空 | MLIR 典型场景 |
| --- | --- | --- | --- | --- | --- |
| `T x` | **复印一份** | 是 | 改的是副本 | 否 | `int`、`Type`、`Value` 等极轻量句柄 |
| `const T &x` | **只读外号** | **否（零拷贝）** | **否（只读）** | 否 | 读取字符串、容器、大结构体（**最常用**） |
| `T &x` | **可写外号** | **否（零拷贝）** | 是 | 否 | 需要在函数内修改调用者的 `Block`、`OpBuilder` |
| `const T *p` / `T *p` | **门牌号纸条** | **否（只传地址）** | 视 `const` 而定 | **能（`nullptr`）** | `Operation *`、`dyn_cast` 返回值（可能为空） |

### 完整可运行代码：[`examples/L1_03_const_ref_and_pointer.cpp`](/static/mlir-cpp-tutorial/examples/L1_03_const_ref_and_pointer.cpp)

### 实测输出（对比内存地址与拷贝计数！）
```text
原对象 op 的内存地址 = 0x7ffedba9c1a0

== 1. 按值传递（会复印）==
    [警告] 触发了一次拷贝！node=arith.muli
  readByValue    看到: arith.muli (副本地址=0x7ffedba9c1c0)
  当前累计拷贝次数 = 1

== 2. const & 零拷贝只读借用（地址相同，0 拷贝）==
  readByConstRef 看到: arith.muli (原件地址=0x7ffedba9c1a0)
  当前累计拷贝次数 = 1

== 3. 非 const 引用修改原件 ==
  修改后 op.name = arith.addi

== 4. 指针传递（可以指向对象，也可以为空 nullptr）==
  inspectByPointer 看到: arith.addi (地址=0x7ffedba9c1a0)
  inspectByPointer: 收到空指针 (nullptr)，安全跳过
```

看清楚了吗？`readByConstRef` 看到的内存地址和原对象**完全一致**，拷贝次数一动不动，而且有 `const` 保护绝不会误改数据——这就是 C++ 的**零拷贝只读借用**。

---

## 1.4 模板入门（`template <typename T>`）：编译期的代码模具

### 名词与原理
- **模板（Template）**：把“数据类型”甚至“常量整数”做成参数，写一份通用代码，由编译器在**编译期**按你实际传入的类型自动生成多份代码（这一过程叫**模板实例化**）。
- **三种最常见形态**：
  1. **函数模板**：`template <typename T> T maxValue(const T &a, const T &b)`（编译器通常能自动猜出 `T`）；
  2. **类模板**：`template <typename T> class Box`（使用时写 `Box<int>`）；
  3. **带整数参数的类模板**：`template <typename T, std::size_t N> class FixedBuffer` —— 这就是 MLIR 里 `llvm::SmallVector<mlir::Value, 4>` 中那个 `4` 的由来！

### 完整可运行代码：[`examples/L1_04_templates.cpp`](/static/mlir-cpp-tutorial/examples/L1_04_templates.cpp)

### 实测输出
```text
== 1. 函数模板（编译器自动推导 T）==
  maxValue(3, 7)             = 7
  maxValue(2.5, 1.8)         = 2.5
  maxValue("addi", "muli")   = muli

== 2. 类模板（手动用尖括号 <...> 指定 T）==
  intBox = 42
  strBox = mlir::Operation

== 3. 带整数容量 N 的类模板（类似 SmallVector<T, N>）==
  size=3, capacity=4, elements=[10, 20, 30]
```

---

## 1.5 移动语义（`std::move`）：从“复印”升级到“直接搬家”

### 名词与原理
假设你刚造好一个装了 1000 个操作数的 `std::vector`，马上要把它放进 `Operation` 里，原来的局部变量以后再也不用：
- 如果走**拷贝构造（`const T &`）**：重新申请内存、把 1000 个元素挨个抄一遍，再把旧的销毁——纯属浪费！
- 如果走**移动构造（`T &&`，右值引用）**：直接把旧 `vector` 内部指向堆内存的指针**过户**给新对象，把旧对象置空，**常数时间 $O(1)$ 完成！**

**小白最常误解的一点**：`std::move(x)` 本身**并不搬运任何字节**，它只是一张“授权书”，告诉编译器：“`x` 我后面不要了，请把它当成右值，优先调用移动构造函数！”

### 完整可运行代码：[`examples/L1_05_move_semantics.cpp`](/static/mlir-cpp-tutorial/examples/L1_05_move_semantics.cpp)

### 实测输出
```text
== 1. 拷贝：original 保持完好，但多花了一份内存 ==
  [拷贝构造] 复印了一份 "linalg.matmul"
  拷贝后 original.name = "linalg.matmul", operands.size() = 3
  拷贝后 copied.name   = "linalg.matmul", operands.size() = 3

== 2. 移动：用 std::move 声明“original 我不要了，请直接搬走” ==
  [移动构造] 直接搬走了 "linalg.matmul" 的内部资源
  移动后 original.name = "", operands.size() = 0  (已被掏空)
  移动后 moved.name    = "linalg.matmul", operands.size() = 3

统计：拷贝次数 = 1，移动次数 = 1
```

---

## 1.6 智能指针 `std::unique_ptr` 与 RAII 生命周期管理

### 名词与原理
- **RAII（资源获取即初始化）**：C++ 管理内存的最高法则——把堆内存交给栈上的局部对象托管；只要这个局部对象离开作用域 `{}`，析构函数就会自动帮你释放内存，**永远不需要手写 `delete`**。
- **`std::unique_ptr<T>`**：最常用的独占型智能指针。
  - 创建方式：`auto p = std::make_unique<T>(构造参数...)`；
  - 规则 1：**同一时刻只能有一个主人**，写 `auto q = p;` 会直接编译报错；
  - 规则 2：**只能用 `std::move(p)` 移交所有权**，移交后原指针 `p` 自动变成 `nullptr`；
  - 规则 3：**只借用不抢所有权时**，传 `*p`（`const T &`）或 `p.get()`（`T *`）。

### 完整可运行代码：[`examples/L1_06_unique_ptr_raii.cpp`](/static/mlir-cpp-tutorial/examples/L1_06_unique_ptr_raii.cpp)

### 实测输出
```text
== 1. std::make_unique 创建独占智能指针 ==
  [堆上分配] 创建基本块 bb0
  借用查看: ^bb0
  [自动释放] 销毁基本块 bb0（无需手写 delete）
  已离开第 1 个作用域，bb0 已被自动清理

== 2. 所有权禁止拷贝，只能用 std::move 移交 ==
  [堆上分配] 创建基本块 entry
  移交前 entry 是否为空: 否
  takeOwnership 接管了 ^entry
  [自动释放] 销毁基本块 entry（无需手写 delete）
  移交后 entry 是否为空: 是
```

---

## 1.7 L1 综合小实战：只用 L1 基础语法搭出最小 SSA IR

学完上面 6 个必会语法，你现在**已经能用纯 C++ 搭出一个会打印 MLIR 风格 IR 的骨架**了！  
一个最小 SSA IR 就三样东西：`Value`（值）、`Operation`（操作）、`Block`（基本块）。

完整源码见 [`examples/L1_07_minimal_ir.cpp`](/static/mlir-cpp-tutorial/examples/L1_07_minimal_ir.cpp)，真实运行输出：

```text
func.func @demo(%0: i32, %1: i32) -> i32 {
  %2 = "arith.addi"(%0, %1) : (i32, i32) -> i32
  %3 = "arith.muli"(%2, %1) : (i32, i32) -> i32
  return %3 : i32
}

[统计] 构造这两条 IR 期间，Value 对象共被拷贝 9 次
[统计] 加上打印传参后，累计拷贝 13 次
[统计] 基本块里存了 2 个 Operation，每个 Operation 都揣着自己的 Value 副本
```

**停下来想一想**：仅仅 2 条指令、4 个操作数，带 `std::string` 的 `Value` 就被拷贝了 **9 次**！真实程序里有几十万条指令，这样拷贝内存和性能都会爆掉——这也是后面 L4 **句柄 + 类型唯一化** 要解决的真问题。

---

## 1.8 补齐 MLIR 高频基础：Lambda、虚函数多态与 5 个常用关键字

在进入 L2 之前，再把你在 MLIR 源码里**几乎每页都会遇到**的几个现代 C++ 小工具一次搞清楚：

1. **Lambda 匿名函数**：`[捕获列表](参数列表) { 函数体 }`
   - `[&]`：按引用捕获外部变量（可读写）；
   - `[=]`：按值拷贝捕获外部变量；
   - `[&visited]`：只按引用捕获 `visited` 这一个变量（更安全清晰）。
   - 在 MLIR 里：`funcOp.walk([&](arith::AddIOp op) { ... });` 用的就是 Lambda！
2. **传统继承 + 虚函数多态**：
   - `virtual void print() const = 0;`：纯虚函数，强制子类必须实现；
   - `void print() const override`：`override` 让编译器帮你检查有没有把函数名拼错；
   - `virtual ~BaseOp() = default;`：虚析构函数，保证通过基类指针释放子类时不漏析构；
   - **关键伏笔**：带虚函数的类每个对象都会多出一个 **8 字节隐藏虚表指针（vptr）**——下面跑完代码记住 `sizeof(VirtualAddOp) = 16`，去 L2 对比 CRTP 的 `sizeof(AddOp) = 8` 你会瞬间顿悟！
3. **5 个高频小语法顺手记住**：
   - `auto`：让编译器自动推导变量类型（例如 `auto res = buildModule(3);`）；
   - 范围 `for`：`for (const auto &op : ops)` —— 依次借用容器里的每个元素，零拷贝；
   - `explicit`：加在单参数构造函数前，禁止编译器偷偷做隐式类型转换；
   - `enum class OpKind { Add, Mul }`：强类型枚举，必须写 `OpKind::Add`，不污染外部命名空间；
   - `std::optional<T>`：表示“可能有值，也可能为空（`std::nullopt`）”，替代不安全的 `-1` 魔法值。

### 完整可运行代码：[`examples/L1_08_lambda_and_virtual.cpp`](/static/mlir-cpp-tutorial/examples/L1_08_lambda_and_virtual.cpp)

### 实测输出
```text
== 1. enum class + std::optional ==
  Const 查表: has_value=true, value=42
  Add   查表: has_value=false

== 2. 传统虚函数多态 + Lambda 回调 ==
  [virtual] my.add(3, 4)
  [virtual] my.load(%addr8)
  Lambda 共访问了 2 个操作

== 3. 虚函数表的代价（对比 L2_02 的 CRTP！）==
  sizeof(VirtualAddOp)         = 16 字节 (两个 int 只要 8 字节，多出 8 字节是隐藏的虚表指针 vptr!)
  sizeof(VirtualLoadOp)        = 16 字节 (一个 int 只要 4 字节，含 vptr + 内存对齐变成 16 字节!)
  is_polymorphic<VirtualAddOp> = true (多态类型)
```

---

## 1.9 新手最常踩的 4 个 C++ 坑（报错对照表）

| 踩坑写法 | 编译器 / 运行时表现 | 正确改法 |
| --- | --- | --- |
| 在 `const T &x` 函数里写 `x.name = "a"` | 编译报错：`passing 'const ...' as 'this' argument discards qualifiers` | 要修改原件就改成 `T &x`，不想改就别赋值 |
| 拷贝独占指针 `auto b = a;`（`a` 是 `unique_ptr`） | 编译报错：`use of deleted function 'unique_ptr(const unique_ptr&)'` | 移交所有权用 `std::move(a)`；只借用传 `*a` 或 `a.get()` |
| `std::move(s)` 之后又去读取 `s` | 不报错，但 `s` 已被掏空（数据变成空的或未指定状态） | `std::move` 只对“马上不再使用”的变量调用 |
| 返回指向局部 `std::string` 的 `StringRef` / 引用 | 编译警告 + 运行期乱码/崩溃（悬空指针） | 返回局部新造的字符串请按值返回 `std::string` |

### 本章动手练习（附参考提示）
1. 把 `examples/L1_03_const_ref_and_pointer.cpp` 里 `// node.name = "hack";` 取消注释，亲眼认识 `const` 报错信息。
2. 把 `examples/L1_06_unique_ptr_raii.cpp` 里 `// auto copy = entry;` 取消注释，看编译器如何阻止非法共享所有权。
3. 在 `examples/L1_08_lambda_and_virtual.cpp` 里新增一个 `VirtualMulOp`，把它 `push_back` 进 `ops`，并用 Lambda 只统计 `VirtualAddOp` 的个数。

<details>
<summary>点击查看练习参考思路</summary>

- **练习 1**：取消注释后 `g++` 会报 `passing 'const std::string' as 'this' argument discards qualifiers`，因为 `node` 是 `const BigIRNode &`，内部所有成员都自动变成只读。
- **练习 2**：取消注释后会报 `use of deleted function`，因为 `std::unique_ptr` 显式删除了拷贝构造函数；若要转移所有权，应写成 `auto moved = std::move(entry);`。
- **练习 3**：给 `BaseOp` 加一个纯虚函数 `virtual std::string opName() const = 0;`，在 `VirtualAddOp` 返回 `"my.add"`、`VirtualMulOp` 返回 `"my.mul"`；在 Lambda 里写 `if (op.opName() == "my.add") ++addCount;`（记得在捕获列表里写 `[&addCount]`）。

</details>

---

👉 下一站：[L2 现代惯用法（读懂即可）](./02-l2-modern-idioms)
