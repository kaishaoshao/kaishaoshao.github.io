---
title: "L4_01_rtti_and_interning.cpp"
description: "L4.2 & L4.3：MLIR 的两个“反常识”设计"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l4
---

> [!info] L4 示例：L4.2 & L4.3：MLIR 的两个“反常识”设计
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L4 MLIR 设计模式](../04-l4-mlir-patterns)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L4_01_rtti_and_interning.cpp -o L4_01_rtti_and_interning && ./L4_01_rtti_and_interning
```

## 完整源码

```cpp
// L4_01_rtti_and_interning.cpp —— L4.2 & L4.3：MLIR 的两个“反常识”设计
//   (A) 不用 dynamic_cast，改用 classof + isa / dyn_cast / cast
//   (B) 类型唯一化（Interning）：指针相等 == 类型相等
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L4_01_rtti_and_interning.cpp -o L4_01_rtti_and_interning && ./L4_01_rtti_and_interning

#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// ============================================================================
// 部分 A：LLVM/MLIR 风格的轻量级类型判断（不依赖 C++ RTTI / 虚函数表）
// ============================================================================
namespace toy_rtti {

struct Operation {
  std::string name;
  explicit Operation(std::string n) : name(std::move(n)) {}
};

struct AddOp : Operation {
  int lhs, rhs;
  AddOp(int a, int b) : Operation("my.add"), lhs(a), rhs(b) {}

  // 每个派生类自己声明“我认哪种 Operation”
  static bool classof(const Operation *op) { return op->name == "my.add"; }
};

struct ConstantOp : Operation {
  int value;
  explicit ConstantOp(int v) : Operation("my.constant"), value(v) {}

  static bool classof(const Operation *op) { return op->name == "my.constant"; }
};

// 三个核心模板函数 —— 这就是 LLVM/MLIR 里 isa / dyn_cast / cast 的本质
template <class To, class From>
bool isa(const From *v) {
  return v != nullptr && To::classof(v);
}

template <class To, class From>
To *dyn_cast(From *v) {
  return isa<To>(v) ? static_cast<To *>(v) : nullptr;
}

template <class To, class From>
To *cast(From *v) {
  assert(isa<To>(v) && "cast 用错了类型！");
  return static_cast<To *>(v);
}

}  // namespace toy_rtti

// ============================================================================
// 部分 B：类型唯一化（Type Interning）与 MLIRContext
// ============================================================================
namespace toy_type {

// 真正存放类型数据的地方（整个程序里每种类型只存一份）
struct TypeStorage {
  std::string name;
};

// 暴露给用户的 Type：只是一个轻量的“指针句柄”
class Type {
  const TypeStorage *storage_;

 public:
  explicit Type(const TypeStorage *s) : storage_(s) {}

  // 核心魔法：类型相等 == 指针地址相等，O(1) 整数比较，不用逐字符比字符串！
  bool operator==(Type other) const { return storage_ == other.storage_; }
  bool operator!=(Type other) const { return storage_ != other.storage_; }

  const std::string &name() const { return storage_->name; }
  const void *rawPtr() const { return static_cast<const void *>(storage_); }
};

// MLIRContext：相当于“类型户口本”，集中拥有所有 TypeStorage 的生命周期
class MLIRContext {
  std::vector<std::unique_ptr<TypeStorage>> pool_;
  std::unordered_map<std::string, Type> cache_;

 public:
  Type get(const std::string &typeName) {
    auto it = cache_.find(typeName);
    if (it != cache_.end()) {
      return it->second;  // 命中缓存：直接返回指向同一份实体的句柄
    }
    pool_.push_back(std::make_unique<TypeStorage>(TypeStorage{typeName}));
    Type handle{pool_.back().get()};
    cache_.emplace(typeName, handle);
    return handle;
  }

  std::size_t uniqueCount() const { return pool_.size(); }
};

}  // namespace toy_type

int main() {
  std::cout << "== (A) isa / dyn_cast / cast ==\n";
  {
    using namespace toy_rtti;

    AddOp add(3, 4);
    ConstantOp cst(42);

    // 用基类指针统一存放不同操作
    Operation *op1 = &add;
    Operation *op2 = &cst;

    if (isa<AddOp>(op1)) {
      auto *a = cast<AddOp>(op1);
      std::cout << "  isa<AddOp>(op1) -> 命中: " << a->name << "(" << a->lhs
                << ", " << a->rhs << ")\n";
    }

    // 规范用法：不要先 isa 再 cast，不确定类型时直接 dyn_cast！
    if (auto *c = dyn_cast<ConstantOp>(op1)) {
      std::cout << "  dyn_cast<ConstantOp>(op1) -> 命中，值 = " << c->value
                << "\n";
    } else {
      std::cout << "  dyn_cast<ConstantOp>(op1) -> 未命中，返回 nullptr\n";
    }

    if (auto *c = dyn_cast<ConstantOp>(op2)) {
      std::cout << "  dyn_cast<ConstantOp>(op2) -> 命中，值 = " << c->value
                << "\n";
    }
  }

  std::cout << "\n== (B) 类型唯一化：指针相等就是类型相等 ==\n";
  {
    using namespace toy_type;

    MLIRContext ctx;
    Type i32a = ctx.get("i32");
    Type i32b = ctx.get("i32");
    Type f32 = ctx.get("f32");

    std::cout << "  get() 三次调用后，池中实体数量 = " << ctx.uniqueCount()
              << "  (i32 只存了一份)\n";
    std::cout << "  i32a == i32b ? " << std::boolalpha << (i32a == i32b)
              << "   (比较的只是一个指针，O(1))\n";
    std::cout << "  i32a == f32  ? " << (i32a == f32) << "\n";
    std::cout << "  sizeof(Type) = " << sizeof(Type)
              << " 字节 (值传递拷贝成本极低)\n";
  }

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L4 MLIR 设计模式](../04-l4-mlir-patterns)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L4_01_rtti_and_interning.cpp`（位于仓库 `examples/L4_01_rtti_and_interning.cpp`）
- 上一示例：[L3_01_llvm_utils_demo.cpp](./l3-01-llvm-utils-demo)
- 下一示例：[L4_02_walk_and_rewrite.cpp](./l4-02-walk-and-rewrite)
