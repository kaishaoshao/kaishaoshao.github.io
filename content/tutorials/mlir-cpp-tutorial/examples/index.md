---
title: "全部 17 份示例源码（Code Lab）"
description: "MLIR C++ L0~L5 教程配套的 16 个零依赖 C++17 程序与 1 个 TableGen 示例，均为原生高亮代码页。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
---

> [!tip] 所有代码均为单文件零依赖 C++17
> 点击任意文件名即可在博客框架内直接查看语法高亮源码与编译命令；也可以打开[独立交互式网页版](/static/mlir-cpp-tutorial/examples.html)按层级筛选。

| 层级 | 示例文件（点击查看高亮源码） | 核心主题 |
| --- | --- | --- |
| L1 | [L1_01_namespace.cpp](./l1-01-namespace) | L1 语言基础：命名空间（namespace）与 :: 作用域解析符 |
| L1 | [L1_02_class_and_object.cpp](./l1-02-class-and-object) | L1 语言基础：类与对象、构造/析构、初始化列表、static 与访问控制 |
| L1 | [L1_03_const_ref_and_pointer.cpp](./l1-03-const-ref-and-pointer) | L1 语言基础：值传递 vs 指针(*) vs 引用(&) vs 零拷贝借用(const &) |
| L1 | [L1_04_templates.cpp](./l1-04-templates) | L1 语言基础：模板入门（函数模板与类模板） |
| L1 | [L1_05_move_semantics.cpp](./l1-05-move-semantics) | L1 语言基础：移动语义（std::move、拷贝构造 vs 移动构造） |
| L1 | [L1_06_unique_ptr_raii.cpp](./l1-06-unique-ptr-raii) | L1 语言基础：std::unique_ptr 与 RAII 生命周期管理 |
| L1 | [L1_07_minimal_ir.cpp](./l1-07-minimal-ir) | L1.7 综合实战：只用最基础的 C++ 搭出一个最小 SSA IR |
| L1 | [L1_08_lambda_and_virtual.cpp](./l1-08-lambda-and-virtual) | L1 补齐高频基础：Lambda、传统虚函数多态，以及 auto/enum class/std::optional |
| L2 | [L2_01_template_specialization.cpp](./l2-01-template-specialization) | L2 现代惯用法：模板特化 + 编译期分支（if constexpr / enable_if） |
| L2 | [L2_02_crtp_and_traits.cpp](./l2-02-crtp-and-traits) | L2.3：CRTP 与 Traits，MLIR 的零开销抽象灵魂 |
| L3 | [L3_01_llvm_utils_demo.cpp](./l3-01-llvm-utils-demo) | L3 LLVM 工具库核心思想演示（纯 C++17 零依赖模拟） |
| L4 | [L4_01_rtti_and_interning.cpp](./l4-01-rtti-and-interning) | L4.2 & L4.3：MLIR 的两个“反常识”设计 |
| L4 | [L4_02_walk_and_rewrite.cpp](./l4-02-walk-and-rewrite) | L4.6：遍历（walk）与贪心模式重写（RewritePattern） |
| L4 | [L4_03_ownership_and_error.cpp](./l4-03-ownership-and-error) | L4.7：编译器代码的两条红线（RAII 所有权 + 无异常错误处理） |
| L4 | [L4_04_nested_ir_and_builder.cpp](./l4-04-nested-ir-and-builder) | L4 设计思路补强： |
| L5 | [L5_01_progressive_lowering.cpp](./l5-01-progressive-lowering) | L5 核心实战：迷你渐进式降级（Progressive Lowering）与 Dialect Conversion 引擎 |
| L4 | [ops.td](./ops-td) | L4.5：TableGen (ODS) 示例（注意使用半角美元符 $） |

---

返回：[MLIR × C++ 教程总览](../index)
