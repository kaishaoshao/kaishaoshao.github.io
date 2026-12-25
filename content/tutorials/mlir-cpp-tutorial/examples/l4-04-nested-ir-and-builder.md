---
title: "L4_04_nested_ir_and_builder.cpp"
description: "L4 设计思路补强："
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l4
---

> [!info] L4 示例：L4 设计思路补强：
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L4 MLIR 设计模式](../04-l4-mlir-patterns)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L4_04_nested_ir_and_builder.cpp -o L4_04_nested_ir_and_builder && ./L4_04_nested_ir_and_builder
```

## 完整源码

```cpp
// L4_04_nested_ir_and_builder.cpp —— L4 设计思路补强：
//   1. MLIR 的五层嵌套 IR（Operation -> Region -> Block -> Operation）
//   2. Operand（SSA 动态值）vs Attribute（编译期静态属性）+ Location（源码位置）
//   3. OpBuilder（维护插入点 + create 创建操作）
//   4. 递归 walk() 与 Def-Use 链（replaceAllUsesWith / RAUW）
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L4_04_nested_ir_and_builder.cpp -o L4_04_nested_ir_and_builder && ./L4_04_nested_ir_and_builder

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace toy_mlir {

// 1. Location：源码位置（真实 MLIR 里几乎每次 builder.create<Op>(loc, ...) 都要传它）
struct Location {
  std::string file;
  int line;
  std::string str() const { return file + ":" + std::to_string(line); }
};

struct Operation;
struct Block;
struct Region;

// 2. Value + Def-Use 链：每个值记录“谁定义了我”以及“哪些操作使用了我”
struct ValueImpl {
  unsigned id;
  std::string type;
  // Use 列表：记录 (使用者 Operation*, 第几个操作数槽位)
  std::vector<std::pair<Operation *, std::size_t>> uses;
};

struct Value {
  ValueImpl *impl = nullptr;
  unsigned id() const { return impl->id; }
  const std::string &type() const { return impl->type; }
};

// 3. Operation：既可以有 Operands（运行期 SSA 值）和 Attributes（编译期静态属性），
//               还可以嵌套自己的 Regions（例如 func.func、scf.for、scf.if）！
struct Operation {
  std::string name;
  Location loc;
  std::vector<Value> operands;                  // 动态 SSA 输入
  std::map<std::string, std::string> attrs;     // 编译期静态属性（如常量值、步长、函数名）
  std::vector<Value> results;                   // 产生的 SSA 结果
  std::vector<std::unique_ptr<Region>> regions; // 嵌套子区域！

  Operation(std::string n, Location l) : name(std::move(n)), loc(std::move(l)) {}

  // 添加一个操作数，并自动把自己登记到该 Value 的 Def-Use 链上
  void addOperand(Value v) {
    std::size_t slot = operands.size();
    operands.push_back(v);
    v.impl->uses.push_back({this, slot});
  }

  void setAttr(const std::string &key, const std::string &val) {
    attrs[key] = val;
  }

  Region &addRegion();
};

// 4. Block：基本块，按顺序持有一串 Operation
struct Block {
  std::vector<std::unique_ptr<Operation>> ops;
};

// 5. Region：区域，持有若干 Block（最常见是 1 个 Block）
struct Region {
  std::vector<std::unique_ptr<Block>> blocks;

  Block &addBlock() {
    blocks.push_back(std::make_unique<Block>());
    return *blocks.back();
  }
};

inline Region &Operation::addRegion() {
  regions.push_back(std::make_unique<Region>());
  return *regions.back();
}

// 6. RAUW（replaceAllUsesWith）：顺着 Def-Use 链直接修改所有使用者，不需要全局扫描！
void replaceAllUsesWith(Value oldVal, Value newVal) {
  for (auto [userOp, slot] : oldVal.impl->uses) {
    userOp->operands[slot] = newVal;
    newVal.impl->uses.push_back({userOp, slot});
  }
  oldVal.impl->uses.clear();
}

// 7. 递归 walk：因为 Operation 可以嵌套 Region -> Block -> Operation，
//    用 walk 可以自动走完任意深度的嵌套树！
template <typename Func>
void walk(Operation &op, Func &&fn) {
  for (auto &region : op.regions) {
    for (auto &block : region->blocks) {
      for (auto &nestedOp : block->ops) {
        walk(*nestedOp, fn);  // 后序遍历（先子后父），这也是 MLIR walk 默认顺序
      }
    }
  }
  fn(op);
}

// 8. OpBuilder：MLIR 的“组装工人”，维护插入点并负责创建 Operation
class OpBuilder {
  Block *insertBlock_ = nullptr;
  std::vector<std::unique_ptr<ValueImpl>> valuePool_;
  unsigned nextId_ = 0;

 public:
  void setInsertionPointToEnd(Block *blk) { insertBlock_ = blk; }

  Operation *create(Location loc, std::string opName,
                    const std::vector<Value> &operands = {},
                    const std::vector<std::string> &resultTypes = {},
                    const std::map<std::string, std::string> &attrs = {}) {
    auto op = std::make_unique<Operation>(std::move(opName), std::move(loc));
    for (Value v : operands) op->addOperand(v);
    for (const auto &[k, v] : attrs) op->setAttr(k, v);
    for (const std::string &ty : resultTypes) {
      valuePool_.push_back(std::make_unique<ValueImpl>(ValueImpl{nextId_++, ty, {}}));
      op->results.push_back(Value{valuePool_.back().get()});
    }
    Operation *raw = op.get();
    if (insertBlock_) {
      insertBlock_->ops.push_back(std::move(op));
    }
    return raw;
  }
};

// 递归打印嵌套 IR
void printOp(const Operation &op, int indent = 0) {
  std::string pad(indent, ' ');
  std::cout << pad;
  if (!op.results.empty()) {
    std::cout << "%" << op.results[0].id() << " = ";
  }
  std::cout << op.name;
  if (!op.operands.empty()) {
    std::cout << "(";
    for (std::size_t i = 0; i < op.operands.size(); ++i) {
      if (i > 0) std::cout << ", ";
      std::cout << "%" << op.operands[i].id();
    }
    std::cout << ")";
  }
  if (!op.attrs.empty()) {
    std::cout << " {";
    bool first = true;
    for (const auto &[k, v] : op.attrs) {
      if (!first) std::cout << ", ";
      std::cout << k << " = " << v;
      first = false;
    }
    std::cout << "}";
  }
  if (!op.results.empty()) {
    std::cout << " : " << op.results[0].type();
  }
  std::cout << "  // loc(" << op.loc.str() << ")";

  if (op.regions.empty()) {
    std::cout << "\n";
    return;
  }

  std::cout << " {\n";
  for (const auto &region : op.regions) {
    for (const auto &block : region->blocks) {
      for (const auto &nested : block->ops) {
        printOp(*nested, indent + 2);
      }
    }
  }
  std::cout << pad << "}\n";
}

}  // namespace toy_mlir

int main() {
  using namespace toy_mlir;

  OpBuilder builder;

  // 顶层 Operation：func.func（在 MLIR 里，函数本身也是一个带 Region 的 Operation！）
  Operation funcOp("func.func", {"demo.py", 1});
  funcOp.setAttr("sym_name", "@loop_demo");
  Block &funcBody = funcOp.addRegion().addBlock();

  // 用 OpBuilder 在函数体末尾依次插入指令
  builder.setInsertionPointToEnd(&funcBody);
  Operation *c1 = builder.create({"demo.py", 2}, "arith.constant", {}, {"i32"},
                                 {{"value", "1"}});
  Operation *c2 = builder.create({"demo.py", 3}, "arith.constant", {}, {"i32"},
                                 {{"value", "2"}});
  Operation *c99 = builder.create({"demo.py", 4}, "arith.constant", {}, {"i32"},
                                  {{"value", "99"}});

  // 嵌套 Operation：scf.for（循环也是 Operation，内部再嵌一个 Region -> Block！）
  Operation *forOp = builder.create({"demo.py", 5}, "scf.for", {}, {},
                                    {{"lower", "0"}, {"upper", "4"}, {"step", "1"}});
  Block &loopBody = forOp->addRegion().addBlock();

  // 把 OpBuilder 的插入点切换到循环体内部
  builder.setInsertionPointToEnd(&loopBody);
  builder.create({"demo.py", 6}, "arith.addi",
                 {c1->results[0], c2->results[0]}, {"i32"});

  std::cout << "== 1. OpBuilder 构建出的嵌套 IR（注意 Attribute vs Operand 与 loc）==\n";
  printOp(funcOp);

  std::cout << "\n== 2. 递归 walk（后序遍历：自动深入 scf.for 内部，无需手写递归）==\n";
  walk(funcOp, [](Operation &op) {
    std::cout << "  visit: " << op.name << " @ " << op.loc.str() << "\n";
  });

  std::cout << "\n== 3. Def-Use 链 RAUW：把所有用到 %0 的地方 O(uses) 直接替换成 %2 ==\n";
  std::cout << "  替换前 %0 的使用者数量 = " << c1->results[0].impl->uses.size()
            << "\n";
  replaceAllUsesWith(c1->results[0], c99->results[0]);
  std::cout << "  替换后 %0 的使用者数量 = " << c1->results[0].impl->uses.size()
            << "，%2 的使用者数量 = " << c99->results[0].impl->uses.size() << "\n";
  printOp(funcOp);

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L4 MLIR 设计模式](../04-l4-mlir-patterns)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L4_04_nested_ir_and_builder.cpp`（位于仓库 `examples/L4_04_nested_ir_and_builder.cpp`）
- 上一示例：[L4_03_ownership_and_error.cpp](./l4-03-ownership-and-error)
- 下一示例：[L5_01_progressive_lowering.cpp](./l5-01-progressive-lowering)
