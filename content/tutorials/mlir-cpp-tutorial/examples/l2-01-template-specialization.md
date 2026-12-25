---
title: "L2_01_template_specialization.cpp"
description: "L2 现代惯用法：模板特化 + 编译期分支（if constexpr / enable_if）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l2
---

> [!info] L2 示例：L2 现代惯用法：模板特化 + 编译期分支（if constexpr / enable_if）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L2 现代惯用法](../02-l2-modern-idioms)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L2_01_template_specialization.cpp -o L2_01_template_specialization && ./L2_01_template_specialization
```

## 完整源码

```cpp
// L2_01_template_specialization.cpp —— L2 现代惯用法：模板特化 + 编译期分支（if constexpr / enable_if）
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L2_01_template_specialization.cpp -o L2_01_template_specialization && ./L2_01_template_specialization

#include <iostream>
#include <type_traits>

// ============================================================================
// 1. 模板特化（Template Specialization）：给“通用模具”写特定类型的“特例版本”
//    在 MLIR 里，像 TypeID、DenseMapInfo<T>、AttrOrTypePrinter 都大量用模板特化
// ============================================================================

// 通用模板（兜底版本）
template <typename T>
struct TypeName {
  static const char *get() { return "unknown"; }
};

// 全特化版本：当 T == int 时，走这里
template <>
struct TypeName<int> {
  static const char *get() { return "i32"; }
};

// 全特化版本：当 T == float 时，走这里
template <>
struct TypeName<float> {
  static const char *get() { return "f32"; }
};

// 偏特化版本：只要 T 是“某种类型的指针 U*”，都走这里
template <typename U>
struct TypeName<U *> {
  static const char *get() { return "ptr<...>"; }
};

// ============================================================================
// 2. 编译期分支：C++17 的 if constexpr vs 传统 std::enable_if
// ============================================================================

// C++17 写法（直观推荐）：不成立的分支在编译期直接丢弃，根本不会生成机器码
template <typename T>
void describeNumber(T value) {
  if constexpr (std::is_integral_v<T>) {
    std::cout << "  [if constexpr] " << value << " 是整数类型 -> 可做位运算\n";
  } else if constexpr (std::is_floating_point_v<T>) {
    std::cout << "  [if constexpr] " << value << " 是浮点类型 -> 走 IEEE-754\n";
  } else {
    std::cout << "  [if constexpr] 其他类型\n";
  }
}

// 传统 C++14/LLVM 老代码常见写法：std::enable_if（条件不满足时把该函数重载屏蔽掉）
template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
const char *kindByEnableIf(T) {
  return "整数重载命中 (enable_if)";
}

template <typename T, typename std::enable_if<std::is_floating_point<T>::value, int>::type = 0>
const char *kindByEnableIf(T) {
  return "浮点重载命中 (enable_if)";
}

int main() {
  std::cout << "== 1. 模板特化（根据类型在编译期分派）==\n";
  std::cout << "  TypeName<int>    = " << TypeName<int>::get() << "\n";
  std::cout << "  TypeName<float>  = " << TypeName<float>::get() << "\n";
  std::cout << "  TypeName<int*>   = " << TypeName<int *>::get() << "\n";
  std::cout << "  TypeName<double> = " << TypeName<double>::get() << "\n\n";

  std::cout << "== 2. 编译期分支（if constexpr）==\n";
  describeNumber(42);
  describeNumber(3.14f);

  std::cout << "\n== 3. 老代码里常见的 std::enable_if ==\n";
  std::cout << "  kindByEnableIf(42)    = " << kindByEnableIf(42) << "\n";
  std::cout << "  kindByEnableIf(3.14f) = " << kindByEnableIf(3.14f) << "\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L2 现代惯用法](../02-l2-modern-idioms)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L2_01_template_specialization.cpp`（位于仓库 `examples/L2_01_template_specialization.cpp`）
- 上一示例：[L1_08_lambda_and_virtual.cpp](./l1-08-lambda-and-virtual)
- 下一示例：[L2_02_crtp_and_traits.cpp](./l2-02-crtp-and-traits)
