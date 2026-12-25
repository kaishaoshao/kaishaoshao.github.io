---
title: "零基础学 MLIR 的 C++ 基础与降级实战教程（L0 ~ L5）"
description: "面向编程小白的分层 MLIR C++ 实战教程，含 16 个零依赖可运行 C++17 示例、TableGen 示例与独立交互式网页版。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - tutorial
  - compiler
---

> [!tip] 推荐体验：独立交互式网页版
> 你也可以直接打开 [MLIR × C++ 交互式网页版（含深浅色主题、内联 SVG 架构图与 17 份代码实验室）](/static/mlir-cpp-tutorial/index.html)，或浏览下方 Quartz 原生章节。

> **出处与致谢**：本教程参考知乎作者 **Arthur** 的文章《[读 MLIR 前的 C++ 功力地图](https://zhuanlan.zhihu.com/p/2089533579743314113)》（来源：知乎，非商业用途整理与教学扩充；著作权归原作者所有）。  
> 针对**编程小白**，本教程系统补齐了 **L0 名词扫盲（20 词）**、**L1 全部必会 C++ 基础与报错避坑**、**L4 嵌套 IR / `OpBuilder` / Def-Use 链设计思路**，以及 **L5 渐进式降级（Progressive Lowering）与 Dialect Conversion 完整实战 + 真实上游源码逐行破译**。  
> 全套共 **16 个零依赖 `.cpp` 实战程序 + 1 个 `.td` 示例 + 一键 `Makefile` + 离线网页版**，均已通过 `g++ -std=c++17 -O2 -Wall -Wextra` 零警告实测。
>
> 🌐 **网页版阅读**：直接双击打开 [`web/index.html`](/static/mlir-cpp-tutorial/index.html) 即可离线阅读（支持深浅色主题、内联 SVG 架构图、右侧大纲、点击任意源码文件弹窗高亮预览与 17 份代码实验室）；修改 Markdown 或源码后运行 `make web` 即可重新生成。

---

## 一、分层学习地图与投入优先级

读懂并上手写 MLIR 不需要一口气啃完几千页 C++ 百科全书。按下面这张表的**投入优先级**逐层推进，效率最高：

| 层级 | 核心内容 | 在 MLIR 中的落点 | 投入优先级 | 对应章节 |
| --- | --- | --- | --- | --- |
| **L0 名词扫盲** | 源文件/头文件、编译期/运行期、栈/堆、指针、Lambda、Region/Attribute/Location/RAUW/Lowering | 扫清所有基础黑话障碍 | **先读一遍** | [00_glossary.md](./00-glossary) |
| **L1 语言基础** | 命名空间、类与对象、`const &`、模板入门、`std::unique_ptr`、`std::move`、Lambda、虚函数多态与报错避坑 | 函数签名、生命周期、零拷贝借用与回调 | **必会** | [01_L1_cpp_basics.md](./01-l1-cpp-basics) |
| **L2 现代惯用法** | CRTP、空标签类（Traits）、模板特化、编译期分支、Trait vs Interface | `mlir::Op`、`OpTrait`、`OpInterface` | **读懂即可** | [02_L2_modern_idioms.md](./02-l2-modern-idioms) |
| **L3 LLVM 工具库** | `StringRef`、`ArrayRef`、`SmallVector`、`DenseMap`、`LogicalResult`、`FailureOr` | 几乎所有 Pass / Builder / Pattern 签名 | **高频查表** | [03_L3_llvm_utils.md](./03-l3-llvm-utils) |
| **L4 MLIR 专有模式与设计思路** | 嵌套 IR、`OpBuilder`、Def-Use/RAUW、句柄+唯一化、`classof` 三件套、TableGen、同层重写 | IR 实体、类型校验、自动生成代码与优化 Pass | **核心重点** | [04_L4_mlir_patterns.md](./04-l4-mlir-patterns) |
| **L5 MLIR 渐进式降级思路** | Progressive Lowering、`ConversionTarget`、`TypeConverter`、`OpAdaptor`、`unrealized_conversion_cast`、上游源码破译与 JIT | 跨方言降级 Pass（`arith`/`linalg` → `llvm`） | **核心重点** | [05_L5_progressive_lowering.md](./05-l5-progressive-lowering) |

```mermaid
flowchart LR
  L0["L0 名词扫盲<br/>先读一遍"] --> L1["L1 语言基础<br/>必会 (8个例子)"]
  L1 --> L2["L2 现代惯用法<br/>读懂即可 (2个例子)"]
  L2 --> L3["L3 LLVM 工具库<br/>高频查表 (1个模拟)"]
  L3 --> L4["L4 MLIR 设计模式<br/>核心重点 (4个例子+ODS)"]
  L4 --> L5["L5 渐进式降级<br/>核心重点 (降级引擎+源码破译+JIT)"]
```

---

## 二、小白怎么一键编译运行全部示例？

### 方式 1：使用根目录 `Makefile` 一键运行（推荐，Linux / WSL / macOS）
```bash
make run     # 一次编译并运行全部 16 个 C++ 示例
make L1      # 只运行 L1 全部示例（同样支持 make L2 / L3 / L4 / L5）
make clean   # 清理 build/ 目录
```

> **Windows 用户提示**：如果你在 Windows 上，建议打开 **WSL** 终端进入本目录后直接运行 `make run`（例如 `cd /mnt/d/app/google/project/libc/mlir-cpp-tutorial && make run`）。

### 方式 2：手动单独编译任意一个 `.cpp` 文件
每个 `.cpp` 都是**单文件、零外部依赖**的：
```bash
cd examples
g++ -std=c++17 -O2 -Wall -Wextra L1_01_namespace.cpp -o L1_01_namespace
./L1_01_namespace
```
- `-std=c++17`：使用 C++17 标准（LLVM 16+ / MLIR 官方基线）；
- `-O2`：开启常规编译优化；
- `-Wall -Wextra`：打开常见警告，帮小白提前抓出潜在 Bug。

---

## 三、全套 16 个可运行代码示例清单（按 L1 ~ L5 排列）

### L1 语言基础（必会）
| 文件 | 讲解的核心语法 |
| --- | --- |
| [`examples/L1_01_namespace.cpp`](/static/mlir-cpp-tutorial/examples/L1_01_namespace.cpp) | 命名空间 `namespace`、`::` 限定符、嵌套命名空间、局部 `using` |
| [`examples/L1_02_class_and_object.cpp`](/static/mlir-cpp-tutorial/examples/L1_02_class_and_object.cpp) | `struct`/`class`、初始化列表、构造与逆序析构、`const` 方法、`static` |
| [`examples/L1_03_const_ref_and_pointer.cpp`](/static/mlir-cpp-tutorial/examples/L1_03_const_ref_and_pointer.cpp) | 值传递 vs 指针 `*` vs 引用 `&` vs 零拷贝借用 `const &`（打印地址与拷贝次数） |
| [`examples/L1_04_templates.cpp`](/static/mlir-cpp-tutorial/examples/L1_04_templates.cpp) | 函数模板、类模板、带整数容量 `N` 的类模板 |
| [`examples/L1_05_move_semantics.cpp`](/static/mlir-cpp-tutorial/examples/L1_05_move_semantics.cpp) | 拷贝构造 vs 移动构造、`std::move` 与右值引用 `&&` |
| [`examples/L1_06_unique_ptr_raii.cpp`](/static/mlir-cpp-tutorial/examples/L1_06_unique_ptr_raii.cpp) | `std::unique_ptr`、`std::make_unique`、RAII 自动释放、禁止拷贝与移交所有权 |
| [`examples/L1_07_minimal_ir.cpp`](/static/mlir-cpp-tutorial/examples/L1_07_minimal_ir.cpp) | L1 综合实战：搭出最小 SSA IR（Value / Operation / Block）并暴露 9 次拷贝问题 |
| [`examples/L1_08_lambda_and_virtual.cpp`](/static/mlir-cpp-tutorial/examples/L1_08_lambda_and_virtual.cpp) | Lambda 捕获、`virtual`/`override`/虚表代价（16 字节），以及 `auto`/`enum class`/`std::optional` |

### L2 现代惯用法（读懂即可）
| 文件 | 讲解的核心语法 |
| --- | --- |
| [`examples/L2_01_template_specialization.cpp`](/static/mlir-cpp-tutorial/examples/L2_01_template_specialization.cpp) | 模板全特化 / 偏特化、`if constexpr` 与 `std::enable_if` 编译期分支 |
| [`examples/L2_02_crtp_and_traits.cpp`](/static/mlir-cpp-tutorial/examples/L2_02_crtp_and_traits.cpp) | CRTP、Traits 空标签类、对比 L1.8 验证零虚表开销（8 字节） |

### L3 LLVM 工具库（高频查表）
| 文件 | 讲解的核心内容 |
| --- | --- |
| [`examples/L3_01_llvm_utils_demo.cpp`](/static/mlir-cpp-tutorial/examples/L3_01_llvm_utils_demo.cpp) | 纯 C++ 模拟 `StringRef` / `ArrayRef` / `SmallVector` / `LogicalResult` / `FailureOr` |

### L4 MLIR 专有模式与设计思路（核心重点）
| 文件 | 讲解的核心内容 |
| --- | --- |
| [`examples/L4_01_rtti_and_interning.cpp`](/static/mlir-cpp-tutorial/examples/L4_01_rtti_and_interning.cpp) | `classof` + `isa`/`dyn_cast`/`cast` 三件套 + `MLIRContext` 类型唯一化（$O(1)$ 指针比较） |
| [`examples/ops.td`](/static/mlir-cpp-tutorial/examples/ops.td) | TableGen (ODS) 21 行操作定义示例（使用标准半角 `$`） |
| [`examples/L4_02_walk_and_rewrite.cpp`](/static/mlir-cpp-tutorial/examples/L4_02_walk_and_rewrite.cpp) | `walk` + Lambda 遍历、`RewritePattern` 与不动点贪心重写 |
| [`examples/L4_03_ownership_and_error.cpp`](/static/mlir-cpp-tutorial/examples/L4_03_ownership_and_error.cpp) | 树状 RAII 级联析构、禁用拷贝的 `std::move`、无异常 `Result<T>` 错误处理 |
| [`examples/L4_04_nested_ir_and_builder.cpp`](/static/mlir-cpp-tutorial/examples/L4_04_nested_ir_and_builder.cpp) | 五层嵌套 IR（Region/Block/Op）、Operand vs Attribute、Location、`OpBuilder` 与 Def-Use 链（RAUW） |

### L5 MLIR 渐进式降级思路（核心重点）
| 文件 | 讲解的核心内容 |
| --- | --- |
| [`examples/L5_01_progressive_lowering.cpp`](/static/mlir-cpp-tutorial/examples/L5_01_progressive_lowering.cpp) | 迷你渐进式降级引擎：`ConversionTarget`、`TypeConverter`、`OpAdaptor`、`unrealized_conversion_cast` 与 `reconcile` 消除 |

---

👉 **现在就开始第 1 步**：打开 [L0：编程小白名词扫盲词典](./00-glossary)
