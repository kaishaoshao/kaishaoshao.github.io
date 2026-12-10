# 第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid（阶段 S2）

将单核标量路径扩展到一维规则 Block、显式 Mask / `other` 防越界语义，以及在 core0 上顺序执行一至三维逻辑 Grid。

> **可运行性**：`examples/ch03/` 提供 C++ `BlockLowering` 与 RV32 启动/坐标检查；3.2～3.3 直接复用 2.5 静态 ELF 在真实 Coral 单核 RTL（`coral-rvv-sim`）上验证；G2 完整阶段门禁接入协议 2 适配器。
>
> **本章定位**：正式后端主线设计 + 独立参考校验：正文给出 C++ 构造器与入口生成方案，3.4 可用参考 runner 验证数值与边界。

先完成 2.5 的静态 RV32 ELF。按 3.0 到 3.4 顺序动手，各节正文列出文件、插入点、源码和测试命令。3.1 正文包含两个完整 C++ 文件，3.2～3.3 用前两节生成的 LLVM IR 在 QEMU 中核对访存和 Grid 数值。

逻辑 Grid 的每个坐标都依次交给同一个物理计算核 `core0`。驱动逐次更新 ABI 帧，Coral 执行 kernel。第 10 章再把逻辑 program 分派给多个 Coral 计算核。

## 本章小节目录

- [3.0 节：在 core0 接通运行时参数与逻辑坐标](00-abi-v2-program-context.md) `[待工程落地]`：按形参顺序生成 v2 入口并追加隐藏 context 参数读取逻辑坐标。
- [3.1 节：将规则 block、算术与选择降低成有界循环](01-vector-add-loop.md) `[待工程落地]`：将一维规则 block 运算与选择转换为 `scf.for` 循环。
- [3.2 节：Block 按 Lane 掩码防越界与显式 other 语义](02-mask-guard.md) `[待工程落地]`：用 `scf.if` 保护访存，确保屏蔽 lane 不触发越界读并正确返回 `other`。
- [3.3 节：让 core0 顺序执行一至三维逻辑 Grid](03-sequential-multi-program.md) `[待工程落地]`：在控制端循环更新 `program_id` 并顺序驱动一至三维逻辑 Grid。
- [3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界](04-block-boundary.md) `[待工程落地]`：回归空长度、尾块、精确原地别名与非法边界，完成 G2 分层验证。

## 导航

- 上一章：[第 2 章：标量语法降级与单核 AOT 执行闭环](../ch02-scalar-single-core/README.md)
- 下一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 返回：[全书总目录](../../README.md)
