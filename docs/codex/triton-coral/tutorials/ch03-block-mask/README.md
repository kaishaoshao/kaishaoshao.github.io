# 第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid（阶段 S2）

将单核标量路径扩展到一维规则 Block、显式 Mask / `other` 防越界语义，以及在 core0 上顺序执行一至三维逻辑 Grid。

> **可运行性**：`examples/ch03/` 提供 C++ `BlockLowering` 与 RV32 启动/坐标检查；3.2～3.3 直接复用 2.5 静态 ELF 在真实 Coral 单核 RTL（`coral-rvv-sim`）上验证；G2 完整阶段门禁接入协议 2 适配器。
>
> **本章分工一览**：
> - **编译器主线（C++ Pass）**：3.0 接入隐藏 ABI context 参数与 `program_id`/`num_programs` 降级；3.1 实现 `BlockLowering.cpp` 一维张量标量化；3.4 在 `BlockLowering.cpp` 补齐编译期形状/上界校验与 `constexpr` 分支验证。
> - **运行时与硬件验证（Python + Coral RTL）**：3.2 验证按 lane 掩码防越界；3.3 编写宿主 `grid.py` 并在单核 RTL 顺序驱动 1D/3D Grid（直接复用 3.0 产出的 Grid 无关 ELF）；3.4 编写启动期边界检查 `block_launch.py` 完成 G2 收口。

先完成 2.5 的静态 RV32 ELF。按 3.0 到 3.4 顺序动手，逻辑 Grid 的每个坐标都依次交给同一个物理计算核 `core0`（第 10 章再扩展到多核并发分派）。

## 本章小节目录

- [3.0 节：在 core0 接通运行时参数与逻辑坐标](00-abi-v2-program-context.md) `[待工程落地]`：按形参顺序生成 v2 入口并追加隐藏 context 参数读取逻辑坐标。
- [3.1 节：将规则 block、算术与选择降低成有界循环](01-vector-add-loop.md) `[待工程落地]`：实现 `BlockLowering.cpp`，将一维规则 block 运算与选择转换为 `scf.for` 循环。
- [3.2 节：Block 按 Lane 掩码防越界与显式 other 语义](02-mask-guard.md) `[待工程落地]`：核对 `scf.if` 防越界读语义，在 Coral RTL 上实跑尾块与全假掩码。
- [3.3 节：让 core0 顺序执行一至三维逻辑 Grid](03-sequential-multi-program.md) `[待工程落地]`：核对 3.0 产出的 Grid 无关 3D 坐标 LLVM IR，编写宿主 `grid.py` 并在 Coral RTL 顺序执行 1D/3D Grid。
- [3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界](04-block-boundary.md) `[待工程落地]`：在 `BlockLowering.cpp` 补齐编译期形状/上界约束，编写启动期 `block_launch.py` 别名与越界拦截，完成 G2 收口。

## 导航

- 上一章：[第 2 章：标量语法降级与单核 AOT 执行闭环](../ch02-scalar-single-core/README.md)
- 下一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 返回：[全书总目录](../../README.md)
