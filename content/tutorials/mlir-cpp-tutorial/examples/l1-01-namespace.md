---
title: "L1_01_namespace.cpp"
description: "L1 语言基础：命名空间（namespace）与 :: 作用域解析符"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 语言基础：命名空间（namespace）与 :: 作用域解析符
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_01_namespace.cpp -o L1_01_namespace && ./L1_01_namespace
```

## 完整源码

```cpp
// L1_01_namespace.cpp —— L1 语言基础：命名空间（namespace）与 :: 作用域解析符
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_01_namespace.cpp -o L1_01_namespace && ./L1_01_namespace

#include <iostream>
#include <string>

// 场景：在真实 MLIR 里，不同方言（Dialect）都可能有同名的操作，比如 AddOp。
// 命名空间相当于给每个模块加上“姓氏”，彻底避免名字冲突。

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

// 命名空间还可以嵌套（MLIR 中常见 mlir::arith::AddIOp）
namespace mlir {
namespace detail {
int version() { return 17; }
}  // namespace detail
}  // namespace mlir

int main() {
  // 1. 完整限定名（推荐在头文件中使用，清晰且绝不冲突）
  arith::AddOp a;
  tensor::AddOp t;

  std::cout << "1. 完整限定名访问:\n";
  std::cout << "   " << a.desc() << "\n";
  std::cout << "   " << t.desc() << "\n";

  // 2. 嵌套命名空间访问
  std::cout << "2. 嵌套命名空间:\n";
  std::cout << "   mlir::detail::version() = " << mlir::detail::version() << "\n";

  // 3. using 声明：只引入某一个具体名字（比 using namespace 更安全）
  {
    using arith::AddOp;
    AddOp localAdd;
    std::cout << "3. 局部 using 声明:\n";
    std::cout << "   " << localAdd.desc() << "\n";
  }

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_01_namespace.cpp`（位于仓库 `examples/L1_01_namespace.cpp`）
- 下一示例：[L1_02_class_and_object.cpp](./l1-02-class-and-object)
