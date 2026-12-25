---
title: "L4_02_walk_and_rewrite.cpp"
description: "L4.6：遍历（walk）与贪心模式重写（RewritePattern）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l4
---

> [!info] L4 示例：L4.6：遍历（walk）与贪心模式重写（RewritePattern）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L4 MLIR 设计模式](../04-l4-mlir-patterns)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L4_02_walk_and_rewrite.cpp -o L4_02_walk_and_rewrite && ./L4_02_walk_and_rewrite
```

## 完整源码

```cpp
// L4_02_walk_and_rewrite.cpp —— L4.6：遍历（walk）与贪心模式重写（RewritePattern）
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L4_02_walk_and_rewrite.cpp -o L4_02_walk_and_rewrite && ./L4_02_walk_and_rewrite

#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace toy_rewrite {

// MLIR 风格的返回值：不用异常，用 Success / Failure 表达“是否成功匹配并重写”
enum class LogicalResult { Success, Failure };

struct Operation {
  int result;        // 结果编号，例如 %2 对应 2
  std::string name;  // "const", "add", "mul"
  int lhs = -1;      // 左操作数编号
  int rhs = -1;      // 右操作数编号
  int constVal = 0;  // 仅当 name == "const" 时有效
  bool erased = false;
};

using Block = std::vector<Operation>;

// 遍历助手：对基本块里每个“未被删除”的操作执行回调 fn（常配合 Lambda 使用）
template <typename Func>
void walk(Block &block, Func fn) {
  for (Operation &op : block) {
    if (!op.erased) {
      fn(op);
    }
  }
}

// 辅助查询：如果编号为 id 的值是一个常量，返回它的整数值；否则返回 std::nullopt
std::optional<int> findConst(const Block &block, int id) {
  for (const Operation &op : block) {
    if (!op.erased && op.result == id && op.name == "const") {
      return op.constVal;
    }
  }
  return std::nullopt;
}

// 重写模式接口（类似 MLIR 的 mlir::RewritePattern）
struct RewritePattern {
  virtual ~RewritePattern() = default;
  virtual const char *patternName() const = 0;
  virtual LogicalResult matchAndRewrite(Block &block, Operation &op) = 0;
};

// 模式 1：x + 0 -> x  或  0 + x -> x
struct AddZeroFold : RewritePattern {
  const char *patternName() const override { return "add-zero-fold"; }

  LogicalResult matchAndRewrite(Block &block, Operation &op) override {
    if (op.name != "add") return LogicalResult::Failure;

    int keep = -1;
    if (findConst(block, op.rhs) == 0) {
      keep = op.lhs;
    } else if (findConst(block, op.lhs) == 0) {
      keep = op.rhs;
    } else {
      return LogicalResult::Failure;
    }

    // 用 walk + Lambda，把后续所有引用了 op.result 的地方替换成 keep
    walk(block, [&](Operation &user) {
      if (user.lhs == op.result) user.lhs = keep;
      if (user.rhs == op.result) user.rhs = keep;
    });
    op.erased = true;
    return LogicalResult::Success;
  }
};

// 模式 2：x * 1 -> x  或  1 * x -> x
struct MulOneFold : RewritePattern {
  const char *patternName() const override { return "mul-one-fold"; }

  LogicalResult matchAndRewrite(Block &block, Operation &op) override {
    if (op.name != "mul") return LogicalResult::Failure;

    int keep = -1;
    if (findConst(block, op.rhs) == 1) {
      keep = op.lhs;
    } else if (findConst(block, op.lhs) == 1) {
      keep = op.rhs;
    } else {
      return LogicalResult::Failure;
    }

    walk(block, [&](Operation &user) {
      if (user.lhs == op.result) user.lhs = keep;
      if (user.rhs == op.result) user.rhs = keep;
    });
    op.erased = true;
    return LogicalResult::Success;
  }
};

// 贪心驱动器（类似 MLIR 的 applyPatternsAndFoldGreedily）：反复运行直到不动点
int applyGreedy(Block &block,
                const std::vector<std::unique_ptr<RewritePattern>> &patterns) {
  int totalFolds = 0;
  int round = 0;
  bool changed = true;

  while (changed) {
    changed = false;
    ++round;
    for (const auto &p : patterns) {
      for (Operation &op : block) {
        if (!op.erased &&
            p->matchAndRewrite(block, op) == LogicalResult::Success) {
          std::cout << "  第 " << round << " 轮: 模式 " << p->patternName()
                    << " 命中 %" << op.result << " -> 已折叠\n";
          changed = true;
          ++totalFolds;
        }
      }
    }
  }
  return totalFolds;
}

void printBlock(const Block &block) {
  for (const Operation &op : block) {
    if (op.erased) continue;
    if (op.name == "const") {
      std::cout << "  %" << op.result << " = const " << op.constVal << "\n";
    } else {
      std::cout << "  %" << op.result << " = " << op.name << " %" << op.lhs
                << ", %" << op.rhs << "\n";
    }
  }
}

int countAlive(const Block &block) {
  int count = 0;
  for (const Operation &op : block) {
    if (!op.erased) ++count;
  }
  return count;
}

}  // namespace toy_rewrite

int main() {
  using namespace toy_rewrite;

  // 构造一段待优化的 IR：
  //   %0 = const 0
  //   %1 = const 7
  //   %2 = add %1, %0     <-- 可折叠为 %1
  //   %3 = mul %2, %1     <-- %2 被替换为 %1，变成 mul %1, %1
  //   %4 = const 1
  //   %5 = mul %3, %4     <-- 可折叠为 %3
  Block block = {
      {0, "const", -1, -1, 0, false},
      {1, "const", -1, -1, 7, false},
      {2, "add", 1, 0, 0, false},
      {3, "mul", 2, 1, 0, false},
      {4, "const", -1, -1, 1, false},
      {5, "mul", 3, 4, 0, false},
  };

  int beforeCount = countAlive(block);
  std::cout << "== 优化前 ==\n";
  printBlock(block);

  std::vector<std::unique_ptr<RewritePattern>> patterns;
  patterns.push_back(std::make_unique<AddZeroFold>());
  patterns.push_back(std::make_unique<MulOneFold>());

  std::cout << "\n== 模式重写（跑到不动点）==\n";
  int folds = applyGreedy(block, patterns);

  int afterCount = countAlive(block);
  std::cout << "\n== 优化后 ==\n";
  printBlock(block);

  std::cout << "\n共折叠 " << folds << " 次；IR 从 " << beforeCount
            << " 个操作缩减到 " << afterCount << " 个。\n";
  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L4 MLIR 设计模式](../04-l4-mlir-patterns)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L4_02_walk_and_rewrite.cpp`（位于仓库 `examples/L4_02_walk_and_rewrite.cpp`）
- 上一示例：[L4_01_rtti_and_interning.cpp](./l4-01-rtti-and-interning)
- 下一示例：[L4_03_ownership_and_error.cpp](./l4-03-ownership-and-error)
