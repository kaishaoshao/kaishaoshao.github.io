---
title: "L1_08_lambda_and_virtual.cpp"
description: "L1 补齐高频基础：Lambda、传统虚函数多态，以及 auto/enum class/std::optional"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 补齐高频基础：Lambda、传统虚函数多态，以及 auto/enum class/std::optional
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_08_lambda_and_virtual.cpp -o L1_08_lambda_and_virtual && ./L1_08_lambda_and_virtual
```

## 完整源码

```cpp
// L1_08_lambda_and_virtual.cpp —— L1 补齐高频基础：Lambda、传统虚函数多态，以及 auto/enum class/std::optional
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_08_lambda_and_virtual.cpp -o L1_08_lambda_and_virtual && ./L1_08_lambda_and_virtual

#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

// ============================================================================
// 1. enum class（强类型枚举）+ std::optional（可能为空的返回值）
// ============================================================================
enum class OpKind { Add, Mul, Const };

// 用 std::optional<int> 表达“可能查得到，也可能查不到”，比返回 -1 更安全清晰
std::optional<int> lookupConstant(OpKind kind) {
  if (kind == OpKind::Const) return 42;
  return std::nullopt;  // 表示“没有值”
}

// ============================================================================
// 2. 传统面向对象继承 + 虚函数（virtual / override / 纯虚函数 = 0）
//    学完这里，去 L2 看 CRTP 时你就能一眼体会“去掉虚表指针”是什么意思！
// ============================================================================
struct BaseOp {
  // 虚析构函数：凡是有虚函数的基类，必须写 virtual ~BaseOp()，
  // 否则通过基类指针销毁派生类对象时会漏调派生类析构函数！
  virtual ~BaseOp() = default;

  // 纯虚函数（= 0）：规定“所有派生类必须自己实现 print()”
  virtual void print() const = 0;
};

struct VirtualAddOp : BaseOp {
  int lhs;
  int rhs;

  VirtualAddOp(int a, int b) : lhs(a), rhs(b) {}

  // override：让编译器帮忙检查“我确实重写了基类的虚函数”，防拼写错误
  void print() const override {
    std::cout << "  [virtual] my.add(" << lhs << ", " << rhs << ")\n";
  }
};

struct VirtualLoadOp : BaseOp {
  int addr;
  explicit VirtualLoadOp(int a) : addr(a) {}

  void print() const override {
    std::cout << "  [virtual] my.load(%addr" << addr << ")\n";
  }
};

// 接收 Lambda 回调的通用遍历函数（这就是 MLIR 里 op->walk(...) 的写法原型）
template <typename Func>
void forEachOp(const std::vector<std::unique_ptr<BaseOp>> &ops, Func callback) {
  for (const auto &opPtr : ops) {  // 范围 for + auto 自动推导类型 + const & 零拷贝
    callback(*opPtr);
  }
}

int main() {
  std::cout << "== 1. enum class + std::optional ==\n";
  auto v1 = lookupConstant(OpKind::Const);
  auto v2 = lookupConstant(OpKind::Add);
  std::cout << "  Const 查表: has_value=" << std::boolalpha << v1.has_value()
            << ", value=" << *v1 << "\n";
  std::cout << "  Add   查表: has_value=" << v2.has_value() << "\n\n";

  std::cout << "== 2. 传统虚函数多态 + Lambda 回调 ==\n";
  std::vector<std::unique_ptr<BaseOp>> ops;
  ops.push_back(std::make_unique<VirtualAddOp>(3, 4));
  ops.push_back(std::make_unique<VirtualLoadOp>(8));

  int visited = 0;
  // Lambda 表达式：[&visited] 按引用捕获外部变量，(const BaseOp &op) 是回调参数
  forEachOp(ops, [&visited](const BaseOp &op) {
    op.print();  // 运行期通过虚表分派到 VirtualAddOp 或 VirtualLoadOp
    ++visited;
  });
  std::cout << "  Lambda 共访问了 " << visited << " 个操作\n\n";

  std::cout << "== 3. 虚函数表的代价（对比 L2_02 的 CRTP！）==\n";
  std::cout << "  sizeof(VirtualAddOp)         = " << sizeof(VirtualAddOp)
            << " 字节 (两个 int 只要 8 字节，多出 8 字节是隐藏的虚表指针 vptr!)\n";
  std::cout << "  sizeof(VirtualLoadOp)        = " << sizeof(VirtualLoadOp)
            << " 字节 (一个 int 只要 4 字节，含 vptr + 内存对齐变成 16 字节!)\n";
  std::cout << "  is_polymorphic<VirtualAddOp> = "
            << std::is_polymorphic<VirtualAddOp>::value << " (多态类型)\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_08_lambda_and_virtual.cpp`（位于仓库 `examples/L1_08_lambda_and_virtual.cpp`）
- 上一示例：[L1_07_minimal_ir.cpp](./l1-07-minimal-ir)
- 下一示例：[L2_01_template_specialization.cpp](./l2-01-template-specialization)
