# 第 1 章：验证 Triton 后端发现与 C++ 插件骨架（阶段 S0）

验证固定 LLVM 24 工具链、Triton 后端插件发现机制与 C++ 扩展骨架，核对 RV32 ABI v2 参数帧并接入正式 CoralOptions 与 TTIR 生成。

> **本章定位**：正式后端主线实现：所有改动直接落入 `triton-coral/third_party/coral/`。

## 本章小节目录

- [1.1 节：确认工具链、后端发现与 C++ 扩展](01-toolchain-discovery.md) `[已验证]`：按八步复现后端骨架，包含完整源码、CMake 与 Python 注册链、缓存实测和排错。
- [1.2 节：约定 RV32 v2 参数与地址约定](02-abi-contract.md) `[已验证]`：沿实际固件调用核对 v2 参数帧，用 RV32 对象和宿主打包器逐字节对照。
- [1.3 节：补齐 CoralOptions 正式选项与 TTIR 生成](03-frontend-options.md) `[本地已验证]`：让拷贝和加法通过正式 CoralOptions，并拒绝未知目标。

## 导航

- 上一章：[第 0 章：前置知识全景与学习路线](../ch00-triton-ir/README.md)
- 下一章：[第 2 章：标量语法降级与单核 AOT 执行闭环](../ch02-scalar-single-core/README.md)
- 返回：[全书总目录](../../README.md) · [总览与设计](../../tutorial.md) · [分节索引](../README.md)
