---
title: "MLIR × C++ 零基础分层实战教程（独立交互式网页）"
description: "从最基础的 C++ 语法出发，一路打通 MLIR 嵌套 IR 设计思路与渐进式降级（Progressive Lowering），含 16 个零依赖可运行 C++17 示例与独立交互式网页。"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - tutorial
  - compiler
---

> [!tip] 这是一套独立定制的交互式教程站点
> 为保证最佳的阅读与看代码体验（暖纸浅色 / 护眼深色双主题、内联 SVG 架构图、弹窗高亮源码查看、右侧随滚动高亮大纲与 17 份代码实验室），本教程以**独立页面**形式发布，不套用默认博客排版。

<div style="margin: 24px 0; display: flex; flex-wrap: wrap; gap: 12px;">
  <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/" target="_blank" rel="noopener noreferrer" style="display:inline-flex;align-items:center;gap:8px;padding:12px 22px;border-radius:10px;background:#d95221;color:#fff;font-weight:700;text-decoration:none;">
    🚀 打开独立教程站点（L0 ~ L5）↗
  </a>
  <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/examples.html" target="_blank" rel="noopener noreferrer" style="display:inline-flex;align-items:center;gap:8px;padding:12px 22px;border-radius:10px;border:1px solid var(--lightgray);font-weight:700;text-decoration:none;">
    💻 直接进入 17 份代码实验室 ↗
  </a>
</div>

## 章节速览

| 层级 | 内容 | 投入优先级 | 直达链接 |
| --- | --- | --- | --- |
| **L0** | 20 个 C++ 与 MLIR 基础名词大白话扫盲 | 先读一遍 | <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/L0.html" target="_blank" rel="noopener noreferrer">L0 名词扫盲 ↗</a> |
| **L1** | 命名空间、类与对象、`const &`、模板、`move`、`unique_ptr`、Lambda 与报错避坑 | **必会** | <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/L1.html" target="_blank" rel="noopener noreferrer">L1 语言基础 ↗</a> |
| **L2** | CRTP、Traits 空标签类、模板特化、`if constexpr`、Trait vs Interface | 读懂即可 | <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/L2.html" target="_blank" rel="noopener noreferrer">L2 现代惯用法 ↗</a> |
| **L3** | `StringRef`、`ArrayRef`、`SmallVector`、`DenseMap`、`LogicalResult` | 高频查表 | <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/L3.html" target="_blank" rel="noopener noreferrer">L3 LLVM 工具库 ↗</a> |
| **L4** | 五层嵌套 IR、`OpBuilder`、Def-Use/RAUW、唯一化、`classof` 三件套与 TableGen | **核心重点** | <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/L4.html" target="_blank" rel="noopener noreferrer">L4 MLIR 设计模式 ↗</a> |
| **L5** | Progressive Lowering、`ConversionTarget`、`TypeConverter`、`OpAdaptor` 与源码破译 | **核心重点** | <a href="https://kaishaoshao.github.io/mlir-cpp-tutorial/L5.html" target="_blank" rel="noopener noreferrer">L5 渐进式降级 ↗</a> |
