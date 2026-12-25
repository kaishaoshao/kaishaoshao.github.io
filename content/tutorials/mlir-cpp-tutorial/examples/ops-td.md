---
title: "ops.td"
description: "L4.5：TableGen (ODS) 示例（注意使用半角美元符 $）"
date: 2026-12-25
tags:
  - mlir
  - cpp
  - example
  - l4
---

> [!info] L4 示例：L4.5：TableGen (ODS) 示例（注意使用半角美元符 $）
> 本页为 Quartz 原生高亮代码页，可直接复制或返回[L4 MLIR 设计模式](../04-l4-mlir-patterns)对照讲解阅读。

## 编译运行命令

```bash
mlir-tblgen -gen-op-decls ops.td -I <mlir-include-dir> -o Ops.h.inc
mlir-tblgen -gen-op-defs  ops.td -I <mlir-include-dir> -o Ops.cpp.inc
```

## 完整源码

```tablegen
// ops.td —— L4.5：TableGen (ODS) 示例（注意使用半角美元符 $）
// 在安装有 mlir-tblgen 的环境下可运行：
//   mlir-tblgen -gen-op-decls ops.td -I <mlir-include-dir> -o Ops.h.inc
//   mlir-tblgen -gen-op-defs  ops.td -I <mlir-include-dir> -o Ops.cpp.inc

include "mlir/IR/OpBase.td"

def My_Dialect : Dialect {
  let name = "my";
  let cppNamespace = "::my";
}

class My_Op<string mnemonic, list<Trait> traits = []>
    : Op<My_Dialect, mnemonic, traits>;

def My_AddOp : My_Op<"add", []> {
  let summary = "add two integers";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
}

def My_ConstantOp : My_Op<"constant", []> {
  let summary = "integer constant";
  let arguments = (ins I32Attr:$value);
  let results = (outs I32:$result);
}
```

---

## 快捷导航

- 返回对应章节：[L4 MLIR 设计模式](../04-l4-mlir-patterns)
- 教程总览：[MLIR × C++ 教程首页](../index)
- 下载原始文件：`ops.td`（位于仓库 `examples/ops.td`）
- 上一示例：[L5_01_progressive_lowering.cpp](./l5-01-progressive-lowering)
