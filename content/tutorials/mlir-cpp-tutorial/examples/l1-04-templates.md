---
title: "L1_04_templates.cpp"
description: "L1 语言基础：模板入门（函数模板与类模板）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 语言基础：模板入门（函数模板与类模板）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_04_templates.cpp -o L1_04_templates && ./L1_04_templates
```

## 完整源码

```cpp
// L1_04_templates.cpp —— L1 语言基础：模板入门（函数模板与类模板）
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_04_templates.cpp -o L1_04_templates && ./L1_04_templates

#include <iostream>
#include <string>
#include <vector>

// 1. 函数模板：把“数据类型”变成参数 T
//    编译器会在编译期根据你传入的实参，自动把 T 替换成 int / double / std::string
template <typename T>
T maxValue(const T &a, const T &b) {
  return (a > b) ? a : b;
}

// 2. 类模板：给容器/包装器做“通用模具”
//    真实 MLIR 里的 ArrayRef<T>、SmallVector<T, N>、FailureOr<T> 都是类模板！
template <typename T>
class Box {
 private:
  T item_;

 public:
  explicit Box(T item) : item_(std::move(item)) {}
  const T &get() const { return item_; }
};

// 3. 带“非类型模板参数”（例如整数 N）的类模板
//    这就是 llvm::SmallVector<int, 4> 里那个 4 的由来！
template <typename T, std::size_t N>
class FixedBuffer {
 private:
  T data_[N];  // 编译期就确定大小，直接分配在栈上，零堆内存开销
  std::size_t count_ = 0;

 public:
  bool push(const T &val) {
    if (count_ >= N) return false;
    data_[count_++] = val;
    return true;
  }

  std::size_t size() const { return count_; }
  std::size_t capacity() const { return N; }
  const T &at(std::size_t idx) const { return data_[idx]; }
};

int main() {
  std::cout << "== 1. 函数模板（编译器自动推导 T）==\n";
  std::cout << "  maxValue(3, 7)             = " << maxValue(3, 7) << "\n";
  std::cout << "  maxValue(2.5, 1.8)         = " << maxValue(2.5, 1.8) << "\n";
  std::cout << "  maxValue(\"addi\", \"muli\")   = "
            << maxValue(std::string("addi"), std::string("muli")) << "\n\n";

  std::cout << "== 2. 类模板（手动用尖括号 <...> 指定 T）==\n";
  Box<int> intBox(42);
  Box<std::string> strBox("mlir::Operation");
  std::cout << "  intBox = " << intBox.get() << "\n";
  std::cout << "  strBox = " << strBox.get() << "\n\n";

  std::cout << "== 3. 带整数容量 N 的类模板（类似 SmallVector<T, N>）==\n";
  FixedBuffer<int, 4> buf;
  buf.push(10);
  buf.push(20);
  buf.push(30);
  std::cout << "  size=" << buf.size() << ", capacity=" << buf.capacity()
            << ", elements=[";
  for (std::size_t i = 0; i < buf.size(); ++i) {
    if (i > 0) std::cout << ", ";
    std::cout << buf.at(i);
  }
  std::cout << "]\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_04_templates.cpp`（位于仓库 `examples/L1_04_templates.cpp`）
- 上一示例：[L1_03_const_ref_and_pointer.cpp](./l1-03-const-ref-and-pointer)
- 下一示例：[L1_05_move_semantics.cpp](./l1-05-move-semantics)
