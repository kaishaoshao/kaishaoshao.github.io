---
title: "L3_01_llvm_utils_demo.cpp"
description: "L3 LLVM 工具库核心思想演示（纯 C++17 零依赖模拟）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l3
---

> [!info] L3 示例：L3 LLVM 工具库核心思想演示（纯 C++17 零依赖模拟）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L3 LLVM 工具库](../03-l3-llvm-utils)对照讲解阅读。

## 编译运行命令

```bash
g++ -std=c++17 -O2 -Wall -Wextra L3_01_llvm_utils_demo.cpp -o L3_01_llvm_utils_demo && ./L3_01_llvm_utils_demo
```

## 完整源码

```cpp
// L3_01_llvm_utils_demo.cpp —— L3 LLVM 工具库核心思想演示（纯 C++17 零依赖模拟）
// 让你不装 LLVM 也能看懂 StringRef / ArrayRef / SmallVector / LogicalResult 的原理
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra L3_01_llvm_utils_demo.cpp -o L3_01_llvm_utils_demo && ./L3_01_llvm_utils_demo

#include <cstddef>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace toy_llvm {

// 1. 模拟 llvm::StringRef（本质就是 C++17 的 std::string_view：指针 + 长度，不拷贝、不拥有内存）
using StringRef = std::string_view;

// 2. 模拟 llvm::ArrayRef<T>（只读数组视图：指针 + 元素个数）
//    不管是 std::vector 还是 C 风格数组，传给它都是零拷贝！
template <typename T>
class ArrayRef {
  const T *data_ = nullptr;
  std::size_t size_ = 0;

 public:
  ArrayRef() = default;
  ArrayRef(const std::vector<T> &vec) : data_(vec.data()), size_(vec.size()) {}

  template <std::size_t N>
  ArrayRef(const T (&arr)[N]) : data_(arr), size_(N) {}

  std::size_t size() const { return size_; }
  const T *begin() const { return data_; }
  const T *end() const { return data_ + size_; }
};

// 3. 模拟 llvm::SmallVector<T, N>（小数据放栈上，超过 N 才转堆上）
template <typename T, std::size_t InlineCap>
class SmallVector {
  T inlineBuf_[InlineCap];
  std::size_t inlineSize_ = 0;
  std::vector<T> heapBuf_;
  bool onHeap_ = false;

 public:
  void push_back(const T &val) {
    if (!onHeap_) {
      if (inlineSize_ < InlineCap) {
        inlineBuf_[inlineSize_++] = val;
        return;
      }
      // 超过栈内容量，一次性迁移到堆上
      heapBuf_.assign(inlineBuf_, inlineBuf_ + inlineSize_);
      onHeap_ = true;
    }
    heapBuf_.push_back(val);
  }

  bool isOnStack() const { return !onHeap_; }
  std::size_t size() const { return onHeap_ ? heapBuf_.size() : inlineSize_; }
};

// 4. 模拟 mlir::LogicalResult 与 mlir::FailureOr<T>
struct LogicalResult {
  bool succeeded;
  static LogicalResult success() { return {true}; }
  static LogicalResult failure() { return {false}; }
};

inline bool succeeded(LogicalResult r) { return r.succeeded; }
inline bool failed(LogicalResult r) { return !r.succeeded; }

// 带值的成功/失败（类似 mlir::FailureOr<T>）
template <typename T>
using FailureOr = std::optional<T>;

}  // namespace toy_llvm

using namespace toy_llvm;

// 函数签名对比真实 MLIR：参数是 StringRef 和 ArrayRef，按值传递但完全零拷贝！
LogicalResult printOpSignature(StringRef opName, ArrayRef<int> shape) {
  if (opName.empty()) return LogicalResult::failure();
  std::cout << "  op=\"" << opName << "\", shape=[";
  bool first = true;
  for (int dim : shape) {
    if (!first) std::cout << "x";
    std::cout << dim;
    first = false;
  }
  std::cout << "]\n";
  return LogicalResult::success();
}

FailureOr<int> parsePositiveBitWidth(int bits) {
  if (bits <= 0) return std::nullopt;
  return bits;
}

int main() {
  std::cout << "== 1. StringRef + ArrayRef（统一接收 vector / C 数组，零拷贝）==\n";
  std::vector<int> vecShape = {1, 3, 224, 224};
  int cArrayShape[] = {16, 64};

  if (succeeded(printOpSignature("tosa.conv2d", vecShape))) {
    std::cout << "    -> LogicalResult: success()\n";
  }
  if (succeeded(printOpSignature("linalg.matmul", cArrayShape))) {
    std::cout << "    -> LogicalResult: success()\n";
  }
  if (failed(printOpSignature("", vecShape))) {
    std::cout << "  空名字校验 -> LogicalResult: failure()\n";
  }

  std::cout << "\n== 2. SmallVector<int, 4>（<=4 在栈上，>4 自动升堆）==\n";
  SmallVector<int, 4> dims;
  dims.push_back(1);
  dims.push_back(3);
  dims.push_back(224);
  std::cout << "  放入 3 个元素: size=" << dims.size()
            << ", 是否还在栈上=" << std::boolalpha << dims.isOnStack() << "\n";
  dims.push_back(224);
  dims.push_back(8);  // 第 5 个元素触发升堆
  std::cout << "  放入 5 个元素: size=" << dims.size()
            << ", 是否还在栈上=" << dims.isOnStack() << "\n";

  std::cout << "\n== 3. FailureOr<int> / std::optional（不用异常表达“可能失败”）==\n";
  auto ok = parsePositiveBitWidth(32);
  auto bad = parsePositiveBitWidth(-8);
  std::cout << "  parse(32) -> has_value=" << ok.has_value()
            << ", value=" << *ok << "\n";
  std::cout << "  parse(-8) -> has_value=" << bad.has_value() << "\n";

  return 0;
}
```

---

## 快捷导航

- 返回对应章节：[L3 LLVM 工具库](../03-l3-llvm-utils)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`L3_01_llvm_utils_demo.cpp`（位于仓库 `examples/L3_01_llvm_utils_demo.cpp`）
- 上一示例：[L2_02_crtp_and_traits.cpp](./l2-02-crtp-and-traits)
- 下一示例：[L4_01_rtti_and_interning.cpp](./l4-01-rtti-and-interning)
