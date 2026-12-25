---
title: "L3：LLVM 工具库（高频查表）"
description: "StringRef、ArrayRef、SmallVector、DenseMap、LogicalResult、FailureOr 原理与速查表。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - llvm
  - tutorial
---

> **在 MLIR 中的落点**：几乎所有 Pass / Builder / Pattern 函数签名  
> **学习心态**：不要试图一口气背完所有 API！先通过下面的小例子搞懂**“为什么 LLVM/MLIR 不用 `std::string` / `std::vector` 而要自己造一套工具类”**，然后把文末的速查表当字典，写代码或读源码时随查随用。

---

## 3.1 为什么 MLIR 到处都是 `StringRef`、`ArrayRef`、`SmallVector`？

编译器有一个非常鲜明的运行特征：**要创建和传递海量“很短的字符串”和“只有 1~4 个元素的数组”**（比如一个操作的名字 `"arith.addi"`、一个操作的 2 个操作数、一个张量的 4 维形状 `[1, 3, 224, 224]`）。

如果每次都用标准库的 `std::string` 和 `std::vector`：
1. `std::string` 传参容易不小心触发堆内存分配和拷贝；
2. `std::vector` 哪怕只装 2 个元素，也要向操作系统申请一次堆内存；
3. `std::unordered_map` 底层是链表节点，内存碎片多、CPU 缓存命中率低；
4. LLVM/MLIR **禁用 C++ 异常**，而且 LLVM 15 时代官方基线还是 C++14（当时标准库连 `std::string_view` 和 `std::optional` 都还没有！）。

于是 LLVM 自己打造了一套极致追求零开销的“标准库强化版”。

---

## 3.2 纯 C++ 零依赖演示：亲眼看懂 4 大核心工具类的原理

不用装几 GB 的 LLVM，我们用不到 100 行标准 C++17 把 `StringRef`、`ArrayRef`、`SmallVector`、`LogicalResult`、`FailureOr` 的内部原理完整模拟了出来。

完整可运行源码见 [`examples/L3_01_llvm_utils_demo.cpp`](/static/mlir-cpp-tutorial/examples/L3_01_llvm_utils_demo.cpp)。

### 实测输出
```text
== 1. StringRef + ArrayRef（统一接收 vector / C 数组，零拷贝）==
  op="tosa.conv2d", shape=[1x3x224x224]
    -> LogicalResult: success()
  op="linalg.matmul", shape=[16x64]
    -> LogicalResult: success()
  空名字校验 -> LogicalResult: failure()

== 2. SmallVector<int, 4>（<=4 在栈上，>4 自动升堆）==
  放入 3 个元素: size=3, 是否还在栈上=true
  放入 5 个元素: size=5, 是否还在栈上=false

== 3. FailureOr<int> / std::optional（不用异常表达“可能失败”）==
  parse(32) -> has_value=true, value=32
  parse(-8) -> has_value=false
```

### 你要立刻记住的 3 个使用细节
1. **`StringRef` 和 `ArrayRef` 是“视图（View）”**：它们只存 `(指针, 长度)`，**按值传递就是零拷贝**（所以你在 MLIR 里永远看到 `void foo(StringRef name, ArrayRef<Value> ops)`，**不需要写** `const StringRef &`！）。
   > ⚠️ **新手高频坑（悬空视图）**：因为 `StringRef` 不拥有内存，下面这种写法是严重 Bug：
   > ```cpp
   > llvm::StringRef badName() {
   >   std::string local = "arith.addi";
   >   return local;  // 错！local 离开函数就销毁，StringRef 指向了无效内存！
   > }
   > ```
   > 只要字符串是函数里临时拼出来的，请直接按值返回 `std::string`。
2. **`SmallVector<T, N>`**：当不确定到底存多少个元素，但 99% 的情况不超过 `N` 个时就用它；函数参数如果只是要读，尽量接收 `ArrayRef<T>`，或者接收 `SmallVectorImpl<T> &`（这样不用关心调用者的 `N` 是 4 还是 8）。
3. **`LogicalResult`**：判断成功/失败请用 MLIR 提供的辅助函数 `succeeded(res)` / `failed(res)`，语义一目了然。

---

## 3.3 LLVM / MLIR 高频工具类速查表

| 名字 | 所属命名空间 | 标准库近似平替 | 一句话解释 & 为什么 MLIR 用它 |
| --- | --- | --- | --- |
| `StringRef` | `llvm::` | `std::string_view` | 只读字符串窗口：只存指针和长度，不拷贝、不拥有内存 |
| `ArrayRef<T>` | `llvm::` | `std::span<const T>` | 只读数组视图：零拷贝传参，可无缝接 `vector` / `SmallVector` / C 数组 |
| `SmallVector<T, N>` | `llvm::` | `std::vector<T>` | $\le N$ 个元素住栈上，超了才自动搬到堆上，大幅减少堆分配 |
| `DenseMap<K, V>` | `llvm::` | `std::unordered_map` | 开放寻址紧凑哈希表：更省内存、CPU 缓存友好、查找更快 |
| `SmallPtrSet<T*, N>` | `llvm::` | `std::unordered_set` | 专存指针的小集合，小数据不进堆 |
| `Optional<T>` | `llvm::` | `std::optional<T>` | 可空的 `T`（LLVM 15 基线 C++14 时使用；LLVM 16+ 已逐步迁回 `std::optional`） |
| `LogicalResult` | `mlir::` | `bool`（强语义） | 表达 `success()` / `failure()`，替代被禁用的 C++ 异常 |
| `FailureOr<T>` | `mlir::` | `std::optional<T>` | 成功时携带返回值 `T`，失败时返回 `failure()` |
| `MLIRContext` | `mlir::` | — | 所有 `Type` / `Attribute` / 方言的“户口本”，提供唯一化与生命周期管理 |
| `OpBuilder` | `mlir::` | — | IR 的“组装工人”，维护插入点并 `create<Op>(loc, ...)`（详见 L4.1 实战） |

> **版本小贴士**：LLVM 15（许多 Linux 发行版软件源里的默认版本）的 C++ 基线是 **C++14**；从 **LLVM 16** 起升到 **C++17**。因此看旧文章里的 `llvm::Optional` 和看新源码里的 `std::optional`，其实是同一回事。

### 本章动手练习（附参考提示）
1. 在 `examples/L3_01_llvm_utils_demo.cpp` 里，把 `SmallVector<int, 4>` 改成 `SmallVector<int, 6>`，看看放入 5 个元素时 `isOnStack()` 的变化。
2. 给 `ArrayRef` 增加一个 `operator[](std::size_t idx) const` 下标访问方法，并在 `main()` 里打印 `shape[0]`。

<details>
<summary>点击查看练习参考思路</summary>

- **练习 1**：改成 `SmallVector<int, 6>` 后，放入 5 个元素时 `5 <= 6`，`isOnStack()` 依然是 `true`，零堆分配。
- **练习 2**：在 `ArrayRef` 的 `public:` 区域加一行即可：
  ```cpp
  const T &operator[](std::size_t idx) const { return data_[idx]; }
  ```

</details>

---

👉 下一站（核心重点）：[L4 MLIR 专有模式与设计思路（核心重点）](./04-l4-mlir-patterns)
