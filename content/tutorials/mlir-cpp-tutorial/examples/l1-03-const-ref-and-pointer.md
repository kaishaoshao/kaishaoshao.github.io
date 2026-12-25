---
title: "L1_03_const_ref_and_pointer.cpp"
description: "L1 语言基础：值传递 vs 指针(*) vs 引用(&) vs 零拷贝借用(const &)"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 语言基础：值传递 vs 指针(*) vs 引用(&) vs 零拷贝借用(const &)
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_03_const_ref_and_pointer.cpp -o L1_03_const_ref_and_pointer && ./L1_03_const_ref_and_pointer
```

## 完整源码

```cpp
// L1_03_const_ref_and_pointer.cpp —— L1 语言基础：值传递 vs 指针(*) vs 引用(&) vs 零拷贝借用(const &)
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_03_const_ref_and_pointer.cpp -o L1_03_const_ref_and_pointer && ./L1_03_const_ref_and_pointer

#include <iostream>
#include <string>

// 一个“能记录自己被拷贝了几次”的小结构体
struct BigIRNode {
  std::string name;
  static int copyCount;

  explicit BigIRNode(std::string n) : name(std::move(n)) {}

  // 拷贝构造函数：每复印一次，copyCount 加 1
  BigIRNode(const BigIRNode &other) : name(other.name) {
    ++copyCount;
    std::cout << "    [警告] 触发了一次拷贝！node=" << name << "\n";
  }
};
int BigIRNode::copyCount = 0;

// 方式 1：按值传递（Pass by Value）—— 会把整个对象完整复印一份
void readByValue(BigIRNode node) {
  std::cout << "  readByValue    看到: " << node.name
            << " (副本地址=" << &node << ")\n";
}

// 方式 2：按常量引用传递（const &）—— MLIR 最常用的“零拷贝只读借用”！
void readByConstRef(const BigIRNode &node) {
  std::cout << "  readByConstRef 看到: " << node.name
            << " (原件地址=" << &node << ")\n";
  // node.name = "hack";  // <-- 取消注释会编译报错：const 禁止修改！
}

// 方式 3：按非常量引用传递（&）—— 不拷贝，且允许直接修改原件
void renameByRef(BigIRNode &node, const std::string &newName) {
  node.name = newName;
}

// 方式 4：按指针传递（*）—— 不拷贝，且允许传 nullptr（表示“可能没有这个对象”）
void inspectByPointer(const BigIRNode *ptr) {
  if (ptr == nullptr) {
    std::cout << "  inspectByPointer: 收到空指针 (nullptr)，安全跳过\n";
    return;
  }
  // 指针访问成员用箭头 ->，对象和引用访问成员用点 .
  std::cout << "  inspectByPointer 看到: " << ptr->name
            << " (地址=" << ptr << ")\n";
}

int main() {
  BigIRNode op("arith.muli");
  std::cout << "原对象 op 的内存地址 = " << &op << "\n\n";

  std::cout << "== 1. 按值传递（会复印）==\n";
  readByValue(op);
  std::cout << "  当前累计拷贝次数 = " << BigIRNode::copyCount << "\n\n";

  std::cout << "== 2. const & 零拷贝只读借用（地址相同，0 拷贝）==\n";
  readByConstRef(op);
  std::cout << "  当前累计拷贝次数 = " << BigIRNode::copyCount << "\n\n";

  std::cout << "== 3. 非 const 引用修改原件 ==\n";
  renameByRef(op, "arith.addi");
  std::cout << "  修改后 op.name = " << op.name << "\n\n";

  std::cout << "== 4. 指针传递（可以指向对象，也可以为空 nullptr）==\n";
  inspectByPointer(&op);      // &op 表示“取 op 的内存地址”
  inspectByPointer(nullptr);  // 表示“没有对象”

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_03_const_ref_and_pointer.cpp`（位于仓库 `examples/L1_03_const_ref_and_pointer.cpp`）
- 上一示例：[L1_02_class_and_object.cpp](./l1-02-class-and-object)
- 下一示例：[L1_04_templates.cpp](./l1-04-templates)
