# 第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid（阶段 S2）

将单核标量路径扩展到一维规则 Block、显式 Mask / `other` 防越界语义，以及在 core0 上顺序执行一至三维逻辑 Grid。

> **可运行性**：本章收口为 **3 节（3.0–3.2）**——3.0 和 3.1 一次性完成全部 C++ 编译器实现（`ContextFieldLowering` + `BlockLowering.cpp`），3.2 直接复用 2.6 的 `backend/rtl_transport.py` 与 2.5 唯一裸机 ELF，在真实 Coral 单核 RTL（`coral-rvv-sim`）上验完 Mask 防越界、1D/3D Grid 与编译期/启动期边界。

## 本章小节目录

- [3.0 节：在 core0 接通运行时参数与逻辑坐标](00-abi-v2-program-context.md) `[待工程落地]`：按形参顺序生成 v2 入口并追加隐藏 context 参数读取逻辑坐标。
- [3.1 节：将规则 block、算术与选择降低成有界循环](01-vector-add-loop.md) `[待工程落地]`：一次性写完 `BlockLowering.cpp`（一维标量化 + `1 <= BLOCK <= 1024` 2 的幂编译期校验）。
- [3.2 节：Mask 防越界、逻辑 Grid 边界与 Coral RTL 验收（G2 收口）](02-mask-grid-and-boundary.md) `[待工程落地]`：`scf.if` 防越界原理、`block_launch.py` 启动期校验、一套完整 Coral RTL 验收脚本与 G2 门禁。

## 导航

- 上一章：[第 2 章：标量语法降级与单核 AOT 执行闭环](../ch02-scalar-single-core/README.md)
- 下一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 返回：[全书总目录](../../README.md)
