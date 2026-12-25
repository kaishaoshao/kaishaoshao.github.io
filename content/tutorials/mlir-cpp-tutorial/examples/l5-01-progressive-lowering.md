---
title: "L5_01_progressive_lowering.cpp"
description: "L5 核心实战：迷你渐进式降级（Progressive Lowering）与 Dialect Conversion 引擎"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l5
---

> [!info] L5 示例：L5 核心实战：迷你渐进式降级（Progressive Lowering）与 Dialect Conversion 引擎
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L5 渐进式降级](../05-l5-progressive-lowering)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L5_01_progressive_lowering.cpp -o L5_01_progressive_lowering && ./L5_01_progressive_lowering
```

## 完整源码

```cpp
// L5_01_progressive_lowering.cpp —— L5 核心实战：迷你渐进式降级（Progressive Lowering）与 Dialect Conversion 引擎
// 零依赖模拟 MLIR 降级四大件：
//   1. ConversionTarget（Legal / Illegal / DynamicallyLegal 合法性声明）
//   2. TypeConverter（跨层类型转换：vec<4xi32> -> memref<4xi32> -> !llvm.ptr）
//   3. OpConversionPattern + OpAdaptor（从 adaptor 拿转换后的新类型操作数！）
//   4. Partial / Full Conversion + builtin.unrealized_conversion_cast + reconcileUnrealizedCasts
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L5_01_progressive_lowering.cpp -o L5_01_progressive_lowering && ./L5_01_progressive_lowering

#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace toy_lowering {

enum class LogicalResult { Success, Failure };
inline bool succeeded(LogicalResult r) { return r == LogicalResult::Success; }
inline bool failed(LogicalResult r) { return r == LogicalResult::Failure; }

struct Value {
  std::string name;  // 如 "%0"
  std::string type;  // 如 "vec<4xi32>" / "memref<4xi32>" / "!llvm.ptr"
};

struct Operation {
  std::string dialect;  // 如 "high", "mid", "low", "func", "builtin"
  std::string opName;   // 如 "const", "vec_add", "loop_add", "llvm_add", "return"
  std::vector<Value> operands;
  std::vector<Value> results;

  std::string fullName() const { return dialect + "." + opName; }
};

using Block = std::vector<Operation>;

void printBlock(const Block &block) {
  for (const auto &op : block) {
    std::cout << "  ";
    if (!op.results.empty()) {
      std::cout << op.results[0].name << " = ";
    }
    std::cout << op.fullName() << "(";
    for (std::size_t i = 0; i < op.operands.size(); ++i) {
      if (i > 0) std::cout << ", ";
      std::cout << op.operands[i].name << " : " << op.operands[i].type;
    }
    std::cout << ")";
    if (!op.results.empty()) {
      std::cout << " -> " << op.results[0].type;
    }
    std::cout << "\n";
  }
}

// ============================================================================
// 1. TypeConverter：负责把旧方言类型映射成新方言类型
// ============================================================================
class TypeConverter {
  std::map<std::string, std::string> rules_;

 public:
  void addConversion(std::string fromType, std::string toType) {
    rules_[std::move(fromType)] = std::move(toType);
  }

  std::string convertType(const std::string &ty) const {
    auto it = rules_.find(ty);
    return (it != rules_.end()) ? it->second : ty;
  }

  bool isLegalType(const std::string &ty) const {
    return rules_.find(ty) == rules_.end();
  }
};

// ============================================================================
// 2. ConversionTarget：声明哪些方言合法、哪些非法、哪些按条件动态合法
// ============================================================================
class ConversionTarget {
  std::set<std::string> legalDialects_;
  std::set<std::string> illegalDialects_;
  std::map<std::string, std::function<bool(const Operation &)>> dynamicLegality_;

 public:
  void addLegalDialect(std::string d) { legalDialects_.insert(std::move(d)); }
  void addIllegalDialect(std::string d) { illegalDialects_.insert(std::move(d)); }
  void addDynamicallyLegalOp(std::string fullOpName,
                             std::function<bool(const Operation &)> pred) {
    dynamicLegality_[std::move(fullOpName)] = std::move(pred);
  }

  bool isLegal(const Operation &op) const {
    // 胶水转换操作在局部降级期间允许暂时存在
    if (op.fullName() == "builtin.unrealized_conversion_cast") return true;
    auto dynIt = dynamicLegality_.find(op.fullName());
    if (dynIt != dynamicLegality_.end()) {
      return dynIt->second(op);
    }
    if (illegalDialects_.count(op.dialect)) return false;
    if (legalDialects_.count(op.dialect)) return true;
    return false;
  }
};

// ============================================================================
// 3. OpAdaptor & OpConversionPattern：
//    关键设计：matchAndRewrite 收到的是 adaptor（已转换好类型的新操作数），
//    而不是直接去读旧 op.operands！
// ============================================================================
struct OpAdaptor {
  std::vector<Value> convertedOperands;
  const std::vector<Value> &getOperands() const { return convertedOperands; }
};

class ConversionRewriter {
  Block &outBlock_;
  int &castCounter_;

 public:
  ConversionRewriter(Block &out, int &counter)
      : outBlock_(out), castCounter_(counter) {}

  void emitOp(Operation op) { outBlock_.push_back(std::move(op)); }

  // 当新旧方言混用、类型暂时衔接不上时，自动插一个 unrealized_conversion_cast 胶水
  Value materializeCast(const Value &input, const std::string &targetType) {
    Value out{"%cast" + std::to_string(castCounter_++), targetType};
    outBlock_.push_back(
        Operation{"builtin", "unrealized_conversion_cast", {input}, {out}});
    return out;
  }
};

struct OpConversionPattern {
  virtual ~OpConversionPattern() = default;
  virtual std::string targetOpName() const = 0;
  virtual LogicalResult matchAndRewrite(const Operation &op,
                                        const OpAdaptor &adaptor,
                                        const TypeConverter &converter,
                                        ConversionRewriter &rewriter) const = 0;
};

// 通用一对一降级模板：演示 L1 模板 + L4 OpConversionPattern 的结合！
struct SimpleOpLowering : OpConversionPattern {
  std::string fromFullName;
  std::string toDialect;
  std::string toOpName;

  SimpleOpLowering(std::string from, std::string d, std::string n)
      : fromFullName(std::move(from)),
        toDialect(std::move(d)),
        toOpName(std::move(n)) {}

  std::string targetOpName() const override { return fromFullName; }

  LogicalResult matchAndRewrite(const Operation &op, const OpAdaptor &adaptor,
                                const TypeConverter &converter,
                                ConversionRewriter &rewriter) const override {
    std::vector<Value> newResults;
    for (const auto &r : op.results) {
      newResults.push_back({r.name, converter.convertType(r.type)});
    }
    // 核心：用 adaptor.getOperands()（类型已转换），而不是旧的 op.operands！
    rewriter.emitOp(
        Operation{toDialect, toOpName, adaptor.getOperands(), newResults});
    return LogicalResult::Success;
  }
};

// ============================================================================
// 4. 驱动器：applyConversion（支持 Partial / Full 两种模式）
// ============================================================================
LogicalResult applyConversion(
    Block &block, const ConversionTarget &target, const TypeConverter &converter,
    const std::vector<std::unique_ptr<OpConversionPattern>> &patterns,
    bool fullConversion, int &globalCastId) {
  Block nextBlock;
  ConversionRewriter rewriter(nextBlock, globalCastId);

  // 记录每个 SSA 值经过本趟转换后变成的新 Value（含新类型）
  std::map<std::string, Value> valueMapping;

  for (const auto &op : block) {
    if (target.isLegal(op)) {
      // 合法操作保留；但若它的输入已经被上游降级成新类型，
      // 局部降级（Partial）会自动插入 unrealized_conversion_cast 胶水！
      Operation kept = op;
      for (auto &operand : kept.operands) {
        auto it = valueMapping.find(operand.name);
        if (it != valueMapping.end() && it->second.type != operand.type) {
          operand = rewriter.materializeCast(it->second, operand.type);
        }
      }
      nextBlock.push_back(std::move(kept));
      continue;
    }

    // 非法操作：先为它准备 OpAdaptor（把输入转换成新类型，需要时插胶水）
    OpAdaptor adaptor;
    for (const auto &operand : op.operands) {
      Value cur = operand;
      auto it = valueMapping.find(operand.name);
      if (it != valueMapping.end()) cur = it->second;

      std::string desiredTy = converter.convertType(cur.type);
      if (cur.type != desiredTy) {
        cur = rewriter.materializeCast(cur, desiredTy);
      }
      adaptor.convertedOperands.push_back(cur);
    }

    bool rewritten = false;
    for (const auto &pat : patterns) {
      if (pat->targetOpName() == op.fullName() &&
          succeeded(pat->matchAndRewrite(op, adaptor, converter, rewriter))) {
        rewritten = true;
        if (!op.results.empty()) {
          const auto &emitted = nextBlock.back();
          if (!emitted.results.empty()) {
            valueMapping[op.results[0].name] = emitted.results[0];
          }
        }
        break;
      }
    }

    if (!rewritten) {
      if (fullConversion) {
        std::cout << "  [转换失败] FullConversion 发现无法降级的非法操作: "
                  << op.fullName() << "\n";
        return LogicalResult::Failure;
      }
      nextBlock.push_back(op);
    }
  }

  block = std::move(nextBlock);
  return LogicalResult::Success;
}

// ============================================================================
// 5. 模拟 --reconcile-unrealized-casts：
//    追踪整条 cast 链，如果绕了一圈又回到原始类型（如 !llvm.ptr -> memref -> vec -> !llvm.ptr），
//    直接绕过整条链复用源值，并删除所有不再被使用的死胶水 cast！
// ============================================================================
int reconcileUnrealizedCasts(Block &block) {
  // 1. 记录每个 cast 输出 -> 它的输入 Value
  std::map<std::string, Value> castSource;
  for (const auto &op : block) {
    if (op.fullName() == "builtin.unrealized_conversion_cast") {
      castSource[op.results[0].name] = op.operands[0];
    }
  }

  // 2. 沿链回溯：如果某个 cast 的最终源值与自己类型完全一致，则可以直接跳过整条链
  std::map<std::string, Value> shortcut;
  for (const auto &op : block) {
    if (op.fullName() != "builtin.unrealized_conversion_cast") continue;
    const Value &out = op.results[0];
    Value cur = op.operands[0];
    while (castSource.count(cur.name)) {
      cur = castSource[cur.name];
    }
    if (cur.type == out.type) {
      shortcut[out.name] = cur;
    }
  }

  // 3. 把非 cast 操作里用到可抵消 cast 的地方直接改成源值
  for (auto &op : block) {
    if (op.fullName() == "builtin.unrealized_conversion_cast") continue;
    for (auto &operand : op.operands) {
      auto it = shortcut.find(operand.name);
      if (it != shortcut.end()) {
        operand = it->second;
      }
    }
  }

  // 4. 反复清理没有任何非死操作使用的 unrealized_conversion_cast（死代码消除）
  int removed = 0;
  bool changed = true;
  while (changed) {
    changed = false;
    std::set<std::string> usedNames;
    for (const auto &op : block) {
      for (const auto &operand : op.operands) usedNames.insert(operand.name);
    }
    Block next;
    for (auto &op : block) {
      if (op.fullName() == "builtin.unrealized_conversion_cast" &&
          !usedNames.count(op.results[0].name)) {
        ++removed;
        changed = true;
        continue;
      }
      next.push_back(std::move(op));
    }
    block = std::move(next);
  }
  return removed;
}

}  // namespace toy_lowering

int main() {
  using namespace toy_lowering;

  int globalCastId = 0;

  // 初始高层 IR：全部在 high 方言，类型为 vec<4xi32>
  Block ir = {
      {"high", "const", {}, {{"%0", "vec<4xi32>"}}},
      {"high", "const", {}, {{"%1", "vec<4xi32>"}}},
      {"high", "vec_add", {{"%0", "vec<4xi32>"}, {"%1", "vec<4xi32>"}}, {{"%2", "vec<4xi32>"}}},
      {"func", "return", {{"%2", "vec<4xi32>"}}, {}},
  };

  std::cout << "== 0. 初始高层 IR（high 方言，操作 vec<4xi32>）==\n";
  printBlock(ir);

  // --------------------------------------------------------------------------
  // 第 1 趟：Partial Conversion（high -> mid；func.return 暂时保持 vec<4xi32>）
  // 观察框架自动在 mid 和 func.return 之间插入 1 个 unrealized_conversion_cast 胶水！
  // --------------------------------------------------------------------------
  TypeConverter stage1Conv;
  stage1Conv.addConversion("vec<4xi32>", "memref<4xi32>");

  ConversionTarget stage1Target;
  stage1Target.addIllegalDialect("high");
  stage1Target.addLegalDialect("mid");
  stage1Target.addLegalDialect("func");  // 第 1 趟暂时保留 func.return 原样

  std::vector<std::unique_ptr<OpConversionPattern>> stage1Patterns;
  stage1Patterns.push_back(
      std::make_unique<SimpleOpLowering>("high.const", "mid", "alloc_const"));
  stage1Patterns.push_back(
      std::make_unique<SimpleOpLowering>("high.vec_add", "mid", "loop_add"));

  applyConversion(ir, stage1Target, stage1Conv, stage1Patterns,
                  /*full=*/false, globalCastId);
  std::cout << "\n== 1. 第 1 趟局部降级后（high -> mid；自动插入胶水 cast 衔接 func.return）==\n";
  printBlock(ir);

  // --------------------------------------------------------------------------
  // 第 2 趟：Full Conversion（mid -> low + 动态合法性驱动 func.return 降级到 !llvm.ptr）
  // --------------------------------------------------------------------------
  TypeConverter stage2Conv;
  stage2Conv.addConversion("vec<4xi32>", "!llvm.ptr");
  stage2Conv.addConversion("memref<4xi32>", "!llvm.ptr");

  ConversionTarget stage2Target;
  stage2Target.addIllegalDialect("mid");
  stage2Target.addLegalDialect("low");
  // DynamicallyLegal：func.return 只有当所有操作数类型合法（已是 !llvm.ptr）时才合法！
  stage2Target.addDynamicallyLegalOp("func.return", [&](const Operation &op) {
    for (const auto &v : op.operands) {
      if (!stage2Conv.isLegalType(v.type)) return false;
    }
    return true;
  });

  std::vector<std::unique_ptr<OpConversionPattern>> stage2Patterns;
  stage2Patterns.push_back(
      std::make_unique<SimpleOpLowering>("mid.alloc_const", "low", "llvm_const"));
  stage2Patterns.push_back(
      std::make_unique<SimpleOpLowering>("mid.loop_add", "low", "llvm_add"));
  stage2Patterns.push_back(
      std::make_unique<SimpleOpLowering>("func.return", "func", "return"));

  applyConversion(ir, stage2Target, stage2Conv, stage2Patterns,
                  /*full=*/true, globalCastId);
  std::cout << "\n== 2. 第 2 趟全量降级后（mid -> low；出现可首尾抵消的胶水 cast 链）==\n";
  printBlock(ir);

  // --------------------------------------------------------------------------
  // 第 3 步：--reconcile-unrealized-casts 撕掉所有互逆胶水，得到纯净底层 IR！
  // --------------------------------------------------------------------------
  int removed = reconcileUnrealizedCasts(ir);
  std::cout << "\n== 3. 运行 reconcile-unrealized-casts 后（成功消除 "
            << removed << " 个胶水 cast！）==\n";
  printBlock(ir);

  // --------------------------------------------------------------------------
  // 第 4 步（反例演示）：漏写降级 Pattern 时，FullConversion 严格拦截报错！
  // --------------------------------------------------------------------------
  std::cout << "\n== 4. 反例：故意漏写降级规则时，FullConversion 自动拦截 ==\n";
  Block badIR = {
      {"high", "unknown_op", {{"%x", "vec<4xi32>"}}, {{"%y", "vec<4xi32>"}}},
  };
  auto res = applyConversion(badIR, stage1Target, stage1Conv, stage1Patterns,
                             /*full=*/true, globalCastId);
  std::cout << "  applyFullConversion 结果: "
            << (failed(res) ? "Failure (成功拦住漏降级的非法操作!)" : "Success")
            << "\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L5 渐进式降级](../05-l5-progressive-lowering)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L5_01_progressive_lowering.cpp`（位于仓库 `examples/L5_01_progressive_lowering.cpp`）
- 上一示例：[L4_04_nested_ir_and_builder.cpp](./l4-04-nested-ir-and-builder)
- 下一示例：[ops.td](./ops-td)
