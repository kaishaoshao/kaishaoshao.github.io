# 第 4 章：JIT 运行时与动态特化（阶段 S3）

> **状态**：`[待工程落地]`（尚未通过真实设备/RTL 阶段门禁；当前提供设计约束、核心代码片段与主机侧工具检查）。
>
> **可运行性**：本章直接复用 2.5 的唯一静态 RV32 ELF 与 `Core0RtlTransport`，在真实 Coral 单核 RTL（`coral-rvv-sim`）上完成标准 `kernel[grid](...)` JIT 闭环，无需额外的 Linux/QEMU 启动脚本。
>
> **本章定位**：正式后端单核 JIT 实施主线：完成 `driver.py`、`runtime_elf.py`、`runtime_abi.py`、`rtl_transport.py` 与 ABI v2/v3 动态缓存，直接通过标准 Triton JIT 入口驱动真实单核 RTL 并读回结果与硬件 `core_cycles`。

先完成第 3 章的 C++ lowering 和静态 ELF。按 4.1–4.3 保存完整源码后，4.4 直接运行正式后端，在 Coral 单核 RTL 上核对同一 kernel 对象的结果、缓存与硬件周期。

> **动手边界（初学者必看）**：
> - **你要写进 `triton-coral/` 的主线代码**：`third_party/coral/backend/{driver.py, compiler.py, runtime_elf.py, runtime_abi.py, rtl_transport.py}`；
> - **仅供对照/独立验证的 `examples/ch04/`**：完整可运行的 Python 参照驱动与 `rtl_transport.py`（其中 `run.py` 是提前验证 ABI/缓存的受限原型，无需照抄到 C++ 编译主线）。

## 本章小节目录

- [4.1 节：接通 Coral driver 与 launcher 的真实分派](01-driver-dispatch.md) `[待工程落地]`：实现 `CoralDriver`、`CoralLauncher`、`runtime_elf.py` 与 `Core0RtlTransport`。
- [4.2 节：管理设备 buffer 生命周期与 v3 变长参数表](02-buffer-lifecycle-v3-abi.md) `[待工程落地]`：引入 v3 帧与 buffer 生命周期，隔离多核/跨会话状态。
- [4.3 节：实现可复现的 JIT 特化和缓存](03-jit-cache.md) `[待工程落地]`：复用 2.5 唯一裸机 ELF，升级 `compiler.py` 支持 ABI v2/v3 与完整缓存身份。
- [4.4 节：用标准 JIT 验收单核基础能力](04-jit-acceptance.md) `[待工程落地]`：用 `kernel[grid](...)` 在 Coral 单核 RTL 上实跑并通过协议 2 适配器完成 G3 门禁。

## 导航

- 上一章：[第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/README.md)
- 下一章：[第 5 章：接入结构化 IR（TTS、SCF、Linalg 与 MemRef）](../ch05-structured-tts/README.md)
- 返回目录：[全书总目录](../../README.md)
