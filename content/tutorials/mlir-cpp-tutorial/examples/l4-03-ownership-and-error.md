---
title: "L4_03_ownership_and_error.cpp"
description: "L4.7：编译器代码的两条红线（RAII 所有权 + 无异常错误处理）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l4
---

> [!info] L4 示例：L4.7：编译器代码的两条红线（RAII 所有权 + 无异常错误处理）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L4 MLIR 设计模式](../04-l4-mlir-patterns)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L4_03_ownership_and_error.cpp -o L4_03_ownership_and_error && ./L4_03_ownership_and_error
```

## 完整源码

```cpp
// L4_03_ownership_and_error.cpp —— L4.7：编译器代码的两条红线（RAII 所有权 + 无异常错误处理）
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L4_03_ownership_and_error.cpp -o L4_03_ownership_and_error && ./L4_03_ownership_and_error

#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace toy_raii {

// 1. 树状所有权：Module 拥有 Region，Region 拥有多个 Operation
//    绝不手写 new / delete，全部交给 std::unique_ptr 自动释放！
struct Operation {
  std::string name;
  int numOperands;

  Operation(std::string n, int k) : name(std::move(n)), numOperands(k) {}
  ~Operation() { std::cout << "    [析构] " << name << " 释放\n"; }
};

struct Region {
  std::vector<std::unique_ptr<Operation>> ops;

  void add(std::string name, int nOps) {
    ops.push_back(std::make_unique<Operation>(std::move(name), nOps));
  }

  ~Region() {
    std::cout << "  [析构] Region 释放，里面 " << ops.size()
              << " 个操作随之释放\n";
    // 离开这里时，vector 自动销毁里面的每个 unique_ptr<Operation>
  }
};

struct Module {
  std::unique_ptr<Region> body;

  Module() : body(std::make_unique<Region>()) {}
  ~Module() { std::cout << "[析构] Module 释放\n"; }
};

// 2. 失败用返回值表达，而不是 throw 异常（类似 MLIR 的 FailureOr<T>）
template <typename T>
class Result {
  std::optional<T> value_;
  std::string error_;

  Result() = default;

 public:
  static Result success(T v) {
    Result r;
    r.value_ = std::move(v);
    return r;
  }

  static Result failure(std::string msg) {
    Result r;
    r.error_ = std::move(msg);
    return r;
  }

  bool ok() const { return value_.has_value(); }
  T &value() { return *value_; }
  const T &value() const { return *value_; }
  const std::string &error() const { return error_; }
};

Result<std::unique_ptr<Module>> buildModule(int nOps) {
  if (nOps <= 0) {
    return Result<std::unique_ptr<Module>>::failure("操作数量必须为正数");
  }
  auto m = std::make_unique<Module>();
  for (int i = 0; i < nOps; ++i) {
    m->body->add("arith.addi", 2);
  }
  return Result<std::unique_ptr<Module>>::success(std::move(m));
}

}  // namespace toy_raii

int main() {
  using namespace toy_raii;

  std::cout << "== 成功的构建（注意离开作用域时的析构顺序）==\n";
  {
    auto res = buildModule(3);
    if (res.ok()) {
      std::cout << "  构建成功，操作数 = " << res.value()->body->ops.size()
                << "\n";
    }
  }  // <-- res 在此处离开作用域，自动触发 Module -> Region -> Operation 级联析构
  std::cout << "  —— 离开作用域，整棵 IR 自动释放，零泄漏\n";

  std::cout << "\n== 失败的构建：不抛异常，返回错误信息 ==\n";
  {
    auto bad = buildModule(0);
    std::cout << "  ok() = " << std::boolalpha << bad.ok() << "\n";
    std::cout << "  错误信息 = " << bad.error() << "\n";
  }

  std::cout << "\n== 所有权只能移动，不能拷贝（编译器帮你拦错）==\n";
  {
    auto a = std::make_unique<Module>();
    // auto c = a;  // <-- 如果取消注释，编译器会直接报错：unique_ptr 禁止拷贝！
    auto b = std::move(a);  // 所有权从 a 转移到 b
    std::cout << "  移动后 a 是否为空: " << (a == nullptr ? "是" : "否") << "\n";
    std::cout << "  移动后 b 是否持有 Module: " << (b != nullptr ? "是" : "否")
              << "\n";
  }

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L4 MLIR 设计模式](../04-l4-mlir-patterns)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L4_03_ownership_and_error.cpp`（位于仓库 `examples/L4_03_ownership_and_error.cpp`）
- 上一示例：[L4_02_walk_and_rewrite.cpp](./l4-02-walk-and-rewrite)
- 下一示例：[L4_04_nested_ir_and_builder.cpp](./l4-04-nested-ir-and-builder)
