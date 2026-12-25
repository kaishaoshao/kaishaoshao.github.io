---
title: "L1_05_move_semantics.cpp"
description: "L1 语言基础：移动语义（std::move、拷贝构造 vs 移动构造）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 语言基础：移动语义（std::move、拷贝构造 vs 移动构造）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_05_move_semantics.cpp -o L1_05_move_semantics && ./L1_05_move_semantics
```

## 完整源码

```cpp
// L1_05_move_semantics.cpp —— L1 语言基础：移动语义（std::move、拷贝构造 vs 移动构造）
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_05_move_semantics.cpp -o L1_05_move_semantics && ./L1_05_move_semantics

#include <iostream>
#include <string>
#include <utility>  // std::move
#include <vector>

class OpPayload {
 public:
  std::string name;
  std::vector<int> operands;

  static int copyCount;
  static int moveCount;

  OpPayload(std::string n, std::vector<int> ops)
      : name(std::move(n)), operands(std::move(ops)) {}

  // 拷贝构造（参数是 const &）：老老实实把字符串和数组全部重新分配并复制一遍
  OpPayload(const OpPayload &other)
      : name(other.name), operands(other.operands) {
    ++copyCount;
    std::cout << "  [拷贝构造] 复印了一份 \"" << name << "\"\n";
  }

  // 移动构造（参数是 &&，右值引用）：直接把对方的内部指针“过户”过来，几乎零开销！
  OpPayload(OpPayload &&other) noexcept
      : name(std::move(other.name)), operands(std::move(other.operands)) {
    ++moveCount;
    std::cout << "  [移动构造] 直接搬走了 \"" << name << "\" 的内部资源\n";
  }
};

int OpPayload::copyCount = 0;
int OpPayload::moveCount = 0;

int main() {
  OpPayload original("linalg.matmul", {0, 1, 2});

  std::cout << "== 1. 拷贝：original 保持完好，但多花了一份内存 ==\n";
  OpPayload copied = original;  // 触发拷贝构造
  std::cout << "  拷贝后 original.name = \"" << original.name
            << "\", operands.size() = " << original.operands.size() << "\n";
  std::cout << "  拷贝后 copied.name   = \"" << copied.name
            << "\", operands.size() = " << copied.operands.size() << "\n\n";

  std::cout << "== 2. 移动：用 std::move 声明“original 我不要了，请直接搬走” ==\n";
  // 注意：std::move 本身不搬数据，它只是把左值 original 标记成“可以被搬走的右值”
  OpPayload moved = std::move(original);  // 触发移动构造
  std::cout << "  移动后 original.name = \"" << original.name
            << "\", operands.size() = " << original.operands.size()
            << "  (已被掏空)\n";
  std::cout << "  移动后 moved.name    = \"" << moved.name
            << "\", operands.size() = " << moved.operands.size() << "\n\n";

  std::cout << "统计：拷贝次数 = " << OpPayload::copyCount
            << "，移动次数 = " << OpPayload::moveCount << "\n";
  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_05_move_semantics.cpp`（位于仓库 `examples/L1_05_move_semantics.cpp`）
- 上一示例：[L1_04_templates.cpp](./l1-04-templates)
- 下一示例：[L1_06_unique_ptr_raii.cpp](./l1-06-unique-ptr-raii)
