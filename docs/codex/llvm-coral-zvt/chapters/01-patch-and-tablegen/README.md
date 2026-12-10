# 第 1 章 补丁解剖与 TableGen `.inc` 内部机制

> **本章立意**：不要把 824 行 Zvt 补丁当成“黑盒模板”去背诵。本章把补丁的 9 个文件拆开，并且**直接打开 `llvm-tblgen` 生成的 4 份 `.inc` C++ 文件**，让你看懂 TableGen 的每一行定义最终变成了什么机器码表、解码状态机和子目标位图；同时修复补丁里的两个隐蔽隐患（`Zve32f` 依赖过宽、`RISCVDisassembler` 漏注册），并亲手复现补丁里一个真实的 **GVN 静默错编漏洞**。

## 本章目录

- [L01.1 补丁 9 文件地图与 `llvm-tblgen` 生成的 4 份 `.inc` 源码解剖](01-patch-map-and-inc-internals.md) `[已验证]`
- [L01.2 8 个 Zvt Feature、`Zve32f` 依赖过宽争议与 `Zve32x` 拆分](02-features-and-zve32x-split.md) `[已验证]`
- [L01.3 位域编码、`nf` 复用、`alt` 位与 `RISCVDisassembler` 反汇编注册](03-instructions-encoding-and-disasm.md) `[已验证]`
- [L01.4 Intrinsic 内存属性、Chain 与实战复现 `vtmv.v.t` 的 GVN 静默错编漏洞](04-intrinsics-side-effects-and-gvn-lab.md) `[已验证]`

## 进入本章时

- 已读完第 0 章，熟悉 Zvt 状态机与 `examples/gemm_int8_16x16.ll`；
- 手头有 `llvm-project-0001-add-zvt-support.patch` 与可增量构建的 `out/llvm-zvt/build`。

## 离开本章时

- 能画出补丁 9 个文件与 4 份核心 `.inc` 的双向映射；
- 完成 `Zvtbase -> Zve32x` 的依赖重构与 `DecoderTableZvt32` 反汇编挂接；
- 亲眼复现并理解 `int_riscv_zvt_vtmv_v_t` 的 GVN 静默错误消除漏洞及修复方案。

## 上一章 / 下一章

- 上一章：[第 0 章 背景、Zvt 硬件与贯穿全书的 GEMM 微核](../00-background/README.md)
- 下一章：[第 2 章 Target 身份、`-mcpu=coral-rv32` 与 Clang Driver 全链路](../02-mcpu-and-driver/README.md)
- 全书目录：[tutorial.md](../../tutorial.md)
