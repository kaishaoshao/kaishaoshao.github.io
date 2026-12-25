---
title: "L2_02_crtp_and_traits.cpp"
description: "L2.3：CRTP 与 Traits，MLIR 的零开销抽象灵魂"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l2
---

> [!info] L2 示例：L2.3：CRTP 与 Traits，MLIR 的零开销抽象灵魂
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L2 现代惯用法](../02-l2-modern-idioms)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L2_02_crtp_and_traits.cpp -o L2_02_crtp_and_traits && ./L2_02_crtp_and_traits
```

## 完整源码

```cpp
// L2_02_crtp_and_traits.cpp —— L2.3：CRTP 与 Traits，MLIR 的零开销抽象灵魂
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L2_02_crtp_and_traits.cpp -o L2_02_crtp_and_traits && ./L2_02_crtp_and_traits

#include <iostream>
#include <type_traits>  // std::is_base_of, std::is_polymorphic

namespace toy_crtp {

// 1. Traits：一组空结构体，只用来给操作贴“能力标签”
//    得益于 C++ 的空基类优化（EBO），继承它们不占额外内存！
struct Pure {};         // 无副作用
struct Commutative {};  // 操作数可交换（a + b == b + a）

// 2. CRTP 基类：派生类把自己作为模板参数 ConcreteType 传进来
template <typename ConcreteType>
class Op {
 public:
  // 编译期向下转型：没有任何虚函数表和运行时开销
  ConcreteType &self() { return *static_cast<ConcreteType *>(this); }
  const ConcreteType &self() const {
    return *static_cast<const ConcreteType *>(this);
  }

  // 统一接口只写一次，分派到派生类的 printImpl()
  void print() const { self().printImpl(); }

  static const char *name() { return ConcreteType::getName(); }
};

// 3. 具体操作：继承 CRTP 基类 + 贴上需要的 Trait 标签
struct AddOp : Op<AddOp>, Pure, Commutative {
  int lhs;
  int rhs;

  AddOp(int a, int b) : lhs(a), rhs(b) {}

  static const char *getName() { return "my.add"; }
  void printImpl() const {
    std::cout << "  " << getName() << "(" << lhs << ", " << rhs << ")\n";
  }
};

struct LoadOp : Op<LoadOp> {  // 读内存不是 Pure，也不可交换，所以不贴那两个标签
  int addr;

  explicit LoadOp(int a) : addr(a) {}

  static const char *getName() { return "my.load"; }
  void printImpl() const {
    std::cout << "  " << getName() << "(%addr" << addr << ")\n";
  }
};

// 4. 编译期查询：检查某个 OpT 是否贴了某个 Trait 标签
template <typename OpT, typename Trait>
constexpr bool hasTrait() {
  return std::is_base_of<Trait, OpT>::value;
}

// 5. 演示 C++17 编译期分支（if constexpr）：只对带 Commutative 标签的操作生效
template <typename OpT>
void describeOptimization(const OpT &) {
  std::cout << "  [" << OpT::name() << "] ";
  if constexpr (hasTrait<OpT, Commutative>()) {
    std::cout << "支持交换律，可以把常量操作数统一挪到右边！\n";
  } else {
    std::cout << "不支持交换律，不能随便交换操作数。\n";
  }
}

}  // namespace toy_crtp

int main() {
  using namespace toy_crtp;

  AddOp add(3, 4);
  LoadOp load(8);

  std::cout << "== CRTP：接口只写一次，派生类自动获得 ==\n";
  add.print();
  load.print();

  std::cout << "\n== Traits：能力编码进类型，编译期可查 ==\n";
  std::cout << std::boolalpha;
  std::cout << "  hasTrait<AddOp, Pure>()        = " << hasTrait<AddOp, Pure>()
            << "\n";
  std::cout << "  hasTrait<LoadOp, Pure>()       = " << hasTrait<LoadOp, Pure>()
            << "\n";
  std::cout << "  hasTrait<AddOp, Commutative>() = "
            << hasTrait<AddOp, Commutative>() << "\n";

  std::cout << "\n== 编译期分支（if constexpr）==\n";
  describeOptimization(add);
  describeOptimization(load);

  std::cout << "\n== 零开销证据 ==\n";
  std::cout << "  sizeof(AddOp)         = " << sizeof(AddOp)
            << " 字节 (正好两个 int，没有多余字节)\n";
  std::cout << "  sizeof(LoadOp)        = " << sizeof(LoadOp)
            << " 字节 (正好一个 int)\n";
  std::cout << "  is_polymorphic<AddOp> = "
            << std::is_polymorphic<AddOp>::value
            << "  (没有虚函数表!)\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L2 现代惯用法](../02-l2-modern-idioms)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L2_02_crtp_and_traits.cpp`（位于仓库 `examples/L2_02_crtp_and_traits.cpp`）
- 上一示例：[L2_01_template_specialization.cpp](./l2-01-template-specialization)
- 下一示例：[L3_01_llvm_utils_demo.cpp](./l3-01-llvm-utils-demo)
