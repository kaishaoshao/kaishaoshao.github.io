# 第 2 章：完整标量语法降级与单核 ELF 执行闭环（阶段 S1）

Coral 计算核执行 RV32 标量指令。本章实现 Triton 标量语法到这些指令的编译路径。先按最小步长打通空函数、无掩码 `i32` 访存和 `i32` 常量加法（2.1–2.3），再在 2.4 节增加多类型指针、`tt.addptr`、带掩码访存、标量算术、部分数学操作和动态控制流，接着在 2.5 节接通裸机入口与静态 RV32 ELF，最后在 2.6 节用独立仿真器（`coral-rtl-sim` / `qemu-riscv32`）完成闭环验证。

> **可运行性**：`examples/ch02/` 提供 ABI 打包、RV32 对象与设备检查脚本；2.1–2.4 的主机检查不需要硬件，2.5–2.6 的 ELF 执行验证需要 SDK 与 `qemu-riscv32` 或 `coral-rtl-sim`。
>
> **本章边界说明**：
> - 正式后端主线实现：所有改动直接落入 `triton-coral/third_party/coral/`。
> - ELF32 `PT_LOAD` 段解析器放在 [第 4 章 4.1 节](../ch04-jit-runtime/01-driver-dispatch.md) 随运行时装载器一起实现；单核多级存储与后续多核队列放在 [第 9 章](../ch09-single-core-memory/README.md) 与 [第 10 章](../ch10-multicore-rt/README.md)。

## 本章小节目录

- [2.1 节：空 Kernel 的 LLVM 降级 Pass 与流水线接入](01-empty-kernel-pass.md) `[已验证]`：建好 TableGen、C++ Pass、CMake、nanobind 绑定与 `make_llir()`，导出首份 RV32 LLVM IR。
- [2.2 节：标量访存：无掩码 i32 load/store 转换](02-scalar-load-store.md) `[已验证]`：在已有 Pass 中加入全局 `*i32` 指针校验和无掩码 `tt.load`/`tt.store` 降级。
- [2.3 节：标量算术：constexpr 常量与 i32 整数加法](03-scalar-arithmetic.md) `[已验证]`：接入 `arith` 预检与上游 `ArithToLLVM`，实现 `constexpr` 常量与无溢出承诺的 `i32` 加法。
- [2.4 节：多类型标量访存、掩码与 SCF 控制流](04-full-scalar-and-scf.md) `[已验证]`：用 FP32 掩码拷贝、i32 动态循环和 FP32 平方根检查 lowering，并用转换日志定位 pattern 失败。
- [2.5 节：裸机入口包装、ABI v2 绑定与静态 RV32 ELF](05-runtime-wrapper-and-elf.md) `[当前实施]`：编写 `_start`、`entry_codegen.py`、`link.ld` 并接通 `make_elf()`，按函数签名动态生成 ABI v2 入口并输出静态 RV32 ELF。
- [2.6 节：单核标量执行验证闭环（RTL 仿真器 / QEMU）](06-single-core-execution.md) `[待工程落地]`：用 `coral-rtl-sim` 或 `qemu-riscv32` 直跑生成产物，端到端回归拷贝、加法回绕、FP32、掩码防越界与循环。

## 导航

- 上一章：[第 1 章：验证 Triton 后端发现与 C++ 插件骨架](../ch01-skeleton/README.md)
- 下一章：[第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/README.md)
- 返回：[全书总目录与总览](../../README.md)
