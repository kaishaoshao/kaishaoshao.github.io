---
title: "L1_07_minimal_ir.cpp"
description: "L1.7 综合实战：只用最基础的 C++ 搭出一个最小 SSA IR"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1.7 综合实战：只用最基础的 C++ 搭出一个最小 SSA IR
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_07_minimal_ir.cpp -o L1_07_minimal_ir && ./L1_07_minimal_ir
```

## 完整源码

```cpp
// L1_07_minimal_ir.cpp —— L1.7 综合实战：只用最基础的 C++ 搭出一个最小 SSA IR
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_07_minimal_ir.cpp -o L1_07_minimal_ir && ./L1_07_minimal_ir

#include <iostream>
#include <string>
#include <utility>  // std::move
#include <vector>

// 1. 命名空间（namespace）：相当于给代码加“姓氏”，MLIR 上游所有东西都在 mlir:: 下
namespace toy {

// 2. 值（Value）：SSA 世界里每个值都有唯一编号和类型，例如 %0 : i32
struct Value {
  unsigned id;
  std::string type;

  // 静态成员：整个程序共享一份，用来统计 Value 一共被拷贝了多少次
  static int copy_count;

  // 普通构造函数（使用“成员初始化列表”，比在函数体里赋值更高效）
  Value(unsigned id, std::string type) : id(id), type(std::move(type)) {}

  // 拷贝构造函数：每当发生“复印一份 Value”时，自动执行这里
  Value(const Value &other) : id(other.id), type(other.type) {
    ++copy_count;
  }

  // 移动构造函数：直接“搬走”资源，不增加拷贝次数
  Value(Value &&other) noexcept : id(other.id), type(std::move(other.type)) {}
};

// 静态成员变量需要在类外定义并初始化
int Value::copy_count = 0;

// 3. 操作（Operation）：由“名字 + 操作数列表 + 结果列表”组成
struct Operation {
  std::string name;
  std::vector<Value> operands;  // 值语义：直接把 Value 存进来
  std::vector<Value> results;

  Operation(std::string name, std::vector<Value> ops, std::vector<Value> res)
      : name(std::move(name)),
        operands(std::move(ops)),
        results(std::move(res)) {}
};

// 4. 基本块（Block）：按顺序排列的一串操作
struct Block {
  std::vector<Operation> ops;

  // 把操作“移动”进 vector，避免额外拷贝整个 Operation
  void push(Operation op) { ops.push_back(std::move(op)); }
};

// 打印函数：注意参数是 const &（常量引用），只读不拷贝！
void printDemoFunction(const std::vector<Value> &args, const Block &block) {
  std::cout << "func.func @demo(";
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) std::cout << ", ";
    std::cout << "%" << args[i].id << ": " << args[i].type;
  }
  const Value &retVal = block.ops.back().results.front();
  std::cout << ") -> " << retVal.type << " {\n";

  for (const Operation &op : block.ops) {
    std::cout << "  ";
    if (!op.results.empty()) {
      std::cout << "%" << op.results[0].id << " = ";
    }
    std::cout << "\"" << op.name << "\"(";
    for (std::size_t i = 0; i < op.operands.size(); ++i) {
      if (i > 0) std::cout << ", ";
      std::cout << "%" << op.operands[i].id;
    }
    std::cout << ") : (";
    for (std::size_t i = 0; i < op.operands.size(); ++i) {
      if (i > 0) std::cout << ", ";
      std::cout << op.operands[i].type;
    }
    std::cout << ") -> " << op.results[0].type << "\n";
  }

  std::cout << "  return %" << retVal.id << " : " << retVal.type << "\n";
  std::cout << "}\n";
}

}  // namespace toy

int main() {
  using namespace toy;

  // 定义两个函数参数：%0: i32, %1: i32
  Value arg0{0, "i32"};
  Value arg1{1, "i32"};

  // 拼装两条 IR 指令：
  //   %2 = arith.addi %0, %1
  //   %3 = arith.muli %2, %1
  Block block;
  block.push(Operation("arith.addi", {arg0, arg1}, {Value{2, "i32"}}));
  block.push(Operation("arith.muli", {Value{2, "i32"}, arg1}, {Value{3, "i32"}}));

  // 打印 IR（注意：这里用初始化列表传 args 也会拷贝 arg0/arg1，为了纯粹统计 IR 构造开销，先记录拷贝数）
  int ir_build_copies = Value::copy_count;

  printDemoFunction({arg0, arg1}, block);

  std::cout << "\n[统计] 构造这两条 IR 期间，Value 对象共被拷贝 "
            << ir_build_copies << " 次\n";
  std::cout << "[统计] 加上打印传参后，累计拷贝 " << Value::copy_count << " 次\n";
  std::cout << "[统计] 基本块里存了 " << block.ops.size()
            << " 个 Operation，每个 Operation 都揣着自己的 Value 副本\n";
  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_07_minimal_ir.cpp`（位于仓库 `examples/L1_07_minimal_ir.cpp`）
- 上一示例：[L1_06_unique_ptr_raii.cpp](./l1-06-unique-ptr-raii)
- 下一示例：[L1_08_lambda_and_virtual.cpp](./l1-08-lambda-and-virtual)
