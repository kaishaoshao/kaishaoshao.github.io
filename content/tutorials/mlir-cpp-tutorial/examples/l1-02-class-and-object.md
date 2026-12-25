---
title: "L1_02_class_and_object.cpp"
description: "L1 语言基础：类与对象、构造/析构、初始化列表、static 与访问控制"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 语言基础：类与对象、构造/析构、初始化列表、static 与访问控制
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_02_class_and_object.cpp -o L1_02_class_and_object && ./L1_02_class_and_object
```

## 完整源码

```cpp
// L1_02_class_and_object.cpp —— L1 语言基础：类与对象、构造/析构、初始化列表、static 与访问控制
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_02_class_and_object.cpp -o L1_02_class_and_object && ./L1_02_class_and_object

#include <iostream>
#include <string>

// 1. struct：默认成员全部 public（公开），常用于简单的数据包
struct ValueInfo {
  unsigned id;
  std::string typeName;
};

// 2. class：默认成员全部 private（私有），用来封装数据和保护内部状态
class MiniOp {
 private:
  // 成员变量（习惯在末尾加下划线 _ 区分局部变量）
  std::string name_;
  int numOperands_;

  // static 静态成员：属于整个“类”，所有对象共享同一份计数器
  static int aliveCount_;

 public:
  // 构造函数：对象诞生时自动调用
  // 冒号后面是“成员初始化列表”：直接用初值构造每个成员，比在 {} 里赋值更高效
  MiniOp(std::string name, int numOperands)
      : name_(std::move(name)), numOperands_(numOperands) {
    ++aliveCount_;
    std::cout << "  [构造] 创建操作 " << name_
              << "（当前存活对象数 = " << aliveCount_ << "）\n";
  }

  // 析构函数：对象离开作用域 {} 被销毁时自动调用，名字固定是 ~类名
  ~MiniOp() {
    --aliveCount_;
    std::cout << "  [析构] 销毁操作 " << name_
              << "（当前存活对象数 = " << aliveCount_ << "）\n";
  }

  // 成员函数末尾的 const 表示“只读承诺”：这个函数绝不会修改对象内部数据
  const std::string &getName() const { return name_; }
  int getNumOperands() const { return numOperands_; }

  // 静态成员函数：不依赖具体对象，可以直接 MiniOp::getAliveCount() 调用
  static int getAliveCount() { return aliveCount_; }
};

// 静态成员变量必须在类外部定义一次
int MiniOp::aliveCount_ = 0;

int main() {
  // 使用 struct
  ValueInfo v{0, "i32"};
  std::cout << "struct ValueInfo: %" << v.id << " : " << v.typeName << "\n\n";

  std::cout << "进入作用域前，存活对象数 = " << MiniOp::getAliveCount() << "\n";
  {
    // 在栈上创建两个对象（object）
    MiniOp op1("arith.addi", 2);
    MiniOp op2("arith.constant", 0);

    std::cout << "  读取 op1: name=" << op1.getName()
              << ", operands=" << op1.getNumOperands() << "\n";
    std::cout << "  读取 op2: name=" << op2.getName()
              << ", operands=" << op2.getNumOperands() << "\n";
    // 即将离开大括号：C++ 保证按“先构造、后析构”的逆序自动销毁 op2，再销毁 op1
  }
  std::cout << "离开作用域后，存活对象数 = " << MiniOp::getAliveCount() << "\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_02_class_and_object.cpp`（位于仓库 `examples/L1_02_class_and_object.cpp`）
- 上一示例：[L1_01_namespace.cpp](./l1-01-namespace)
- 下一示例：[L1_03_const_ref_and_pointer.cpp](./l1-03-const-ref-and-pointer)
