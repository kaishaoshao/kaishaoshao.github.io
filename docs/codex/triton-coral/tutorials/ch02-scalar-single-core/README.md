# 第 2 章：标量语法降级与单核 AOT 执行闭环（阶段 S1）

在 C++ MLIR Pass 中打通标量 TTIR 到 RV32 LLVM IR 的降级，链接静态 RV32 ELF、打包 AOT 镜像并在 core0 完成第一份端到端实测闭环。

> **本章定位**：正式后端主线实现：直接修改 `TritonCoralToLLVM.cpp` 与 `backend/compiler.py`、`backend/runtime/`。

## 本章小节目录

- [2.1 节：空 Kernel LLVM 降级 Pass 与流水线接入](01-empty-kernel-pass.md) `[当前实施]`：在 make_llir 转换函数签名、指针和空返回，导出 RV32 LLVM IR。
- [2.2 节：标量访存：无掩码 i32 load/store 转换](02-scalar-load-store.md) `[待工程落地]`：将无掩码 i32 拷贝降为 LLVM 访存。
- [2.3 节：标量算术：constexpr 常量与整数加法](03-scalar-arithmetic.md) `[待工程落地]`：接入 constexpr 常量和 i32 加法，沿用第一批的 LLVM IR 导出。
- [2.4 节：运行时入口包装与 ABI v2 绑定](04-runtime-wrapper.md) `[待工程落地]`：让入口按 v2 解析参数、调用 kernel 并发布完成。
- [2.5 节：生成可检查的静态 RV32 ELF](05-static-elf.md) `[待工程落地]`：用锁定 SDK 静态链接 `_start`、`entry.c` 与 kernel，生成可检查的 RV32 ELF。
- [2.6 节：从加载段打包 AOT 镜像与装载清单](06-aot-packager.md) `[待工程落地]`：解析 ELF LOAD 段并打包为设备可装载的 AOT 镜像与清单。
- [2.7 节：启动 core0 并关联每次加载与完成](07-core0-execution.md) `[待工程落地]`：由控制端装载镜像、写入参数帧、启动 core0 并核对完成字与读回。
- [2.8 节：完成第一份真实单核闭环报告](08-scalar-report.md) `[待工程落地]`：汇总 O0/O2 五项 S1 AOT 用例的完整追溯证据与闭环报告。

## 导航

- 上一章：[第 1 章：验证 Triton 后端发现与 C++ 插件骨架](../ch01-skeleton/README.md)
- 下一章：[第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/README.md)
- 返回：[全书总目录](../../README.md) · [总览与设计](../../tutorial.md) · [分节索引](../README.md)
