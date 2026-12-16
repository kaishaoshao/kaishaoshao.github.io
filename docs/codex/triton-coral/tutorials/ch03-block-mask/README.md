# 第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid（阶段 S2）

一句话概括：**第 2 章让 Coral 能算“1 个标量数”，第 3 章让 Coral 真正能算“一整条数组（标准 Triton `vector_add`）”**——将单核标量路径扩展到一维规则 Block、显式 Mask / `other` 防越界语义，以及在 core0 上顺序执行一至三维逻辑 Grid。

> **可运行性**：本章收口为 **3 节（3.0–3.2）**——3.0 和 3.1 一次性完成全部 C++ 编译器实现（`ContextFieldLowering` + `BlockLowering.cpp`），3.2 直接复用 2.6 的 `backend/rtl_transport.py` 与 2.5 唯一裸机 ELF，在真实 Coral 单核 RTL（`coral-rvv-sim`）上验完 Mask 防越界、1D/3D Grid 与编译期/启动期边界。

---

## 一、先搞懂核心概念：什么是 `Grid`、`Program` 和 `BLOCK`？

假设有两个长度为 **`N = 37`** 的数组 `X`、`Y`，要计算 `Z = X + Y`。标准 Triton Kernel 的写法是：

```python
@triton.jit
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                      # 我是第几号分身？(0, 1, 2)
    offs = pid * BLOCK + tl.arange(0, BLOCK)    # 我负责的 16 个下标
    mask = offs < N                             # 防越界：只处理 < 37 的有效元素
    x = tl.load(X + offs, mask=mask, other=0)
    y = tl.load(Y + offs, mask=mask, other=0)
    tl.store(Z + offs, x + y, mask=mask)
```

可以把它想象成**切蛋糕 / 流水线分拣**：

```text
数组总长度 N = 37，约定每人一次处理 BLOCK = 16 个元素  ==>  需要 ceil(37 / 16) = 3 个分身，即 Grid = (3, 1, 1)

下标:   0 .............. 15 | 16 ............. 31 | 32 ... 36 | 37 ... 47
        └──── Program 0 ────┘ └──── Program 1 ────┘ └─ Prog 2 ─┘ (mask=False, 绝不读写!)
            pid = (0,0,0)         pid = (1,0,0)      pid=(2,0,0)
```

- **`BLOCK`（块大小）**：每个逻辑实例一次处理的编译期固定元素数（如 `16`）；`tl.arange(0, 16)` 表达 `[0, 1, ..., 15]`。
- **`Program`（逻辑分身）**：执行同一份 Kernel 的一个逻辑实例，通过 `tl.program_id(axis)` 拿到自己的“工号” `pid`，据此算出负责的数据区间。
- **`Grid`（网格规模）**：总共要启动多少个逻辑分身，支持三维 `(gx, gy, gz)`——1D 向量只用 1 维 `(3, 1, 1)`，矩阵乘天然用 2 维 `(M块数, N块数, 1)`，带 Batch 的算子用第 3 维 `z`。

> **单核 CoralNPU vs GPU 的关键区别**：
> - **`program_id` 是逻辑工号，`core_id` 才是物理核号，二者彻底解耦！**
> - 在 GPU 上，`Grid = (3, 1, 1)` 通常由多个物理核并行执行；
> - 在官方单核 CoralNPU（只有 1 个 `core0`）上，宿主机只需用一层循环把 `program_id = (0,0,0)`、`(1,0,0)`、`(2,0,0)` 依次填入 ABI v2 参数帧（`task_abi.h` 中早已预留 `program_id[3]` 与 `grid[3]`），用**同一份 ELF** 在 core0 上顺序执行 3 次，最终数值结果与 GPU / 多核完全一致。

---

## 二、本章 3 节课分别做什么（相对第 2 章的增量）

| 小节 | 解决的核心问题 | 本节主要改动 |
| --- | --- | --- |
| **[3.0 节](00-abi-v2-program-context.md)** | 第 2 章 `entry.c` 未把 `args` 传给 Kernel，Kernel 看不到 `program_id` / `grid` | `entry_codegen.py` 追加隐藏参数 `const NcKernelArgs *args`；C++ Pass 将 `tt.get_program_id` / `tt.get_num_programs` 降级为从 `args` 偏移 `8` / `20` 处读取。 |
| **[3.1 节](01-vector-add-loop.md)** | 第 2 章 Pass 只认识标量，遇到 `tl.arange`、`tt.splat` 与 `tensor<16xi32>` 会失败 | 新增 `BlockLowering.cpp`，把 1D 规则 Block 算术与访存统一展开为有界标量循环 `for (i = 0; i < BLOCK; ++i)`，并校验 `1 <= BLOCK <= 1024` 且为 2 的幂。 |
| **[3.2 节](02-mask-grid-and-boundary.md)** | 验证尾块绝不越界、零长度/空指针安全以及多 program 拼接正确 | 复用 2.6 的 `rtl_transport.py` 在真实 `coral-rvv-sim` 上跑通 `N=37, BLOCK=16` 哨兵保护、非法指针 `mask=0` 零异常以及 3D Grid `(3, 5, 5)` 75 个坐标不重不漏。 |

> **为什么第 3 章先降成“标量循环”，而不是直接上 Linalg 或 RVV？**
> 这是教程刻意的阶梯设计：第 3 章先用最简标量循环把 **1D Block 语义、Mask 防越界与 1D/3D Grid 调度**在真实 RTL 上锁死；第 4 章包成标准 `kernel[grid](...)` JIT；第 5–6 章再把循环升级为 `tts → Linalg → RVV 1.0` 真硬件向量指令，并直接拿本章用例当数值回归基线。

---

## 本章小节目录

- [3.0 节：在 core0 接通运行时参数与逻辑坐标](00-abi-v2-program-context.md) `[待工程落地]`：按形参顺序生成 v2 入口并追加隐藏 context 参数读取逻辑坐标。
- [3.1 节：将规则 block、算术与选择降低成有界循环](01-vector-add-loop.md) `[待工程落地]`：一次性写完 `BlockLowering.cpp`（一维标量化 + `1 <= BLOCK <= 1024` 2 的幂编译期校验）。
- [3.2 节：Mask 防越界、逻辑 Grid 边界与 Coral RTL 验收（G2 收口）](02-mask-grid-and-boundary.md) `[待工程落地]`：`scf.if` 防越界原理、`block_launch.py` 启动期校验、一套完整 Coral RTL 验收脚本与 G2 门禁。

## 导航

- 上一章：[第 2 章：标量语法降级与单核 AOT 执行闭环](../ch02-scalar-single-core/README.md)
- 下一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 返回：[全书总目录](../../README.md)
