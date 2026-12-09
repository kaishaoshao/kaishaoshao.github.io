# 第 4 章：JIT 运行时与动态特化（阶段 S3）

接通标准 `kernel[grid](...)` JIT 分派、设备 Buffer 生命周期管理、支持多运行参数的 ABI v3 帧以及可复现的 JIT 特化缓存。

> **可运行性**：`examples/ch04/` 的 11 项 QEMU 参考可直接运行；G3 的正式验收需要适配器与 Coral 设备/RTL。
>
> **本章定位**：正式后端单核 JIT 练习与独立参考原型：`examples/ch04/` 提供独立可运行的 Python 受限 TTIR→C 参考编译器与 QEMU 测试，便于提前核对 driver/ABI/缓存契约。

先完成第 3 章的 C++ lowering 和静态 ELF。按 4.1–4.3 保存完整源码后，4.4 直接运行正式后端，在 QEMU 上核对同一 kernel 对象的结果。

## 本章小节目录

- [4.1 节：接通 Coral driver 与 launcher 的真实分派](01-driver-dispatch.md) `[待工程落地]`：实现 `CoralUtils` 与 `CoralLauncher`，打通 Triton JIT 调用链。
- [4.2 节：实现 buffer 生命周期和 v3 六运行参数](02-buffer-lifecycle-v3-abi.md) `[待工程落地]`：引入 `DeviceBuffer` 分配与 128 字节 ABI v3（8 指针 + 12 标量）。
- [4.3 节：实现可复现的 JIT 特化和缓存](03-jit-cache.md) `[待工程落地]`：补齐 `CoralOptions` 与后端哈希键，验证进程内和磁盘缓存命中行为。
- [4.4 节：用标准 JIT 验收单核基础能力](04-jit-acceptance.md) `[待工程落地]`：先跑 QEMU 参考测试，再通过协议 2 适配器完成 G3 设备门禁。

## 导航

- 上一章：[第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/README.md)
- 下一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 返回：[全书总目录](../../README.md)
