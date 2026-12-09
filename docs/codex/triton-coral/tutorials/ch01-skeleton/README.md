# 第 1 章：验证 Triton 后端发现与 C++ 插件骨架（阶段 S0）

验证固定 LLVM 24 工具链、Triton 后端插件发现机制与 C++ 扩展骨架，核对 RV32 ABI v2 参数帧并接入正式 CoralOptions 与 TTIR 生成。

> **可运行性**：本章没有独立的 `examples/` 参考套件；按正文在 `triton-coral` 主线操作，只需要 1.1 构建的 LLVM/Triton 环境，不需要 Coral 硬件。
>
> **本章定位**：正式后端主线实现：所有改动直接落入 `triton-coral/third_party/coral/`。

## 本章小节目录

- [1.1 节：从零接入 Triton Coral 后端骨架](01-toolchain-discovery.md) `[已验证]`：按八步复现后端骨架，包含完整源码、CMake 与 Python 注册链、缓存实测和排错。
- [1.2 节：Coral RV32 v2 参数帧与设备入口](02-abi-contract.md) `[已验证]`：沿实际固件调用核对 v2 参数帧，用 RV32 对象和宿主打包器逐字节对照。
- [1.3 节：让正式 Coral 前端生成整数加法 TTIR](03-frontend-options.md) `[本地已验证]`：让拷贝和加法通过正式 CoralOptions，并拒绝未知目标。

## 导航

- 上一章：[第 0 章：前置知识全景与学习路线](../ch00-triton-ir/README.md)
- 下一章：[第 2 章：完整标量语法降级与单核 ELF 执行闭环](../ch02-scalar-single-core/README.md)
- 返回：[全书总目录](../../README.md)
