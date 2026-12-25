---
title: "L1_06_unique_ptr_raii.cpp"
description: "L1 语言基础：std::unique_ptr 与 RAII 生命周期管理"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l1
---

> [!info] L1 示例：L1 语言基础：std::unique_ptr 与 RAII 生命周期管理
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L1 语言基础](../01-l1-cpp-basics)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L1_06_unique_ptr_raii.cpp -o L1_06_unique_ptr_raii && ./L1_06_unique_ptr_raii
```

## 完整源码

```cpp
// L1_06_unique_ptr_raii.cpp —— L1 语言基础：std::unique_ptr 与 RAII 生命周期管理
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L1_06_unique_ptr_raii.cpp -o L1_06_unique_ptr_raii && ./L1_06_unique_ptr_raii

#include <iostream>
#include <memory>   // std::unique_ptr, std::make_unique
#include <string>
#include <utility>  // std::move

struct IRBlock {
  std::string label;

  explicit IRBlock(std::string l) : label(std::move(l)) {
    std::cout << "  [堆上分配] 创建基本块 " << label << "\n";
  }

  ~IRBlock() {
    std::cout << "  [自动释放] 销毁基本块 " << label << "（无需手写 delete）\n";
  }
};

// 只想借用查看，不需要所有权 -> 传 const & 或普通指针 *
void printBlock(const IRBlock &blk) {
  std::cout << "  借用查看: ^" << blk.label << "\n";
}

// 要接管所有权 -> 参数直接收 std::unique_ptr<IRBlock>
void takeOwnership(std::unique_ptr<IRBlock> owner) {
  std::cout << "  takeOwnership 接管了 ^" << owner->label << "\n";
  // 函数结束时，owner 离开作用域，自动销毁 ^entry！
}

int main() {
  std::cout << "== 1. std::make_unique 创建独占智能指针 ==\n";
  {
    std::unique_ptr<IRBlock> blk = std::make_unique<IRBlock>("bb0");
    printBlock(*blk);  // *blk 解引用，以 const & 零拷贝借给函数用
    // 离开大括号时，blk 自动释放堆上的 IRBlock("bb0")
  }
  std::cout << "  已离开第 1 个作用域，bb0 已被自动清理\n\n";

  std::cout << "== 2. 所有权禁止拷贝，只能用 std::move 移交 ==\n";
  {
    auto entry = std::make_unique<IRBlock>("entry");
    // auto copy = entry;  // <-- 取消注释会编译报错：unique_ptr 禁止拷贝！

    std::cout << "  移交前 entry 是否为空: "
              << (entry == nullptr ? "是" : "否") << "\n";
    takeOwnership(std::move(entry));  // 显式交出所有权
    std::cout << "  移交后 entry 是否为空: "
              << (entry == nullptr ? "是" : "否") << "\n";
  }

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L1 语言基础](../01-l1-cpp-basics)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L1_06_unique_ptr_raii.cpp`（位于仓库 `examples/L1_06_unique_ptr_raii.cpp`）
- 上一示例：[L1_05_move_semantics.cpp](./l1-05-move-semantics)
- 下一示例：[L1_07_minimal_ir.cpp](./l1-07-minimal-ir)
