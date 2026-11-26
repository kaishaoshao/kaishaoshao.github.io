# 第 6 章 地址空间、LMEM 共享内存、屏障与原子

> 本章立意：**GPU 算子从“单线程独立计算”跨越到“块内数据复用与多线程竞争”，在编译器端对应三项硬工程**：① 在单地址空间的 `RISCV` 后端里引入 `addrspace(3)` 并降低到 Vortex 硬件 `VX_CSR_CTA_LMEM_ADDR (0xCDF)`；② 把 `__syncthreads()` 降低到带 `mayLoad/mayStore/IntrConvergent` 约束的 `vx_bar (0xCD0, 0xCD2)`；③ 严格按两套配置管理 A 扩展 `atomicrmw` 与 `__device__` 全局变量。

## 这一章解决什么问题

| 机制 | LLVM 23 + Vortex 落点 | 没做对的典型表现 |
|---|---|---|
| 静态/动态 `__shared__` | `VortexAddrSpaceMap`（`addrspace(3)`）+ `RISCVVortexLowerSharedMemPass`（读 `0xCDF`） | 跨 block 串数据、动态区越界重叠、超 LMEM 容量静默截断 |
| `__syncthreads()` | `VX_BAR`（`mayLoad=1, mayStore=1, hasSideEffects=1`）+ `0xCD0`/`0xCD2` | O0 对 O2 错（访存跨屏障重排）、多 CTA 同 core 撞在同一个 `bar_id` |
| `atomicAdd` 与内存序 | `atomicrmw` → A 扩展 `amoadd.w(.aq/.rl)` + 独立 A-enabled SimX 构建 | 默认配置报缺 `__atomic_fetch_add_4` 或 SimX 非法指令 |

## 这一章不解决什么

不重复展开大段 CUDA 算子算法教学（reduction、SGEMM、histogram、scan 的压测验收统一归入[第 8 章](../08-verification-and-porting/01-operator-verification-suite.md)）。本章聚焦编译器内存模型与同步原语实现。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 4～5 章的 SIMT 分歧与控制流基础设施 | 完整 `VortexAddrSpaceMap` + `RISCVVortexLowerSharedMemPass.cpp` 与 IR 对照 |
| 核对过的 `VX_CSR_CTA_{ID,SIZE,LMEM_ADDR}` | `VX_BAR` 三层语义建模与 O2 防重排 `lit` 测试 |
| — | `xvortex-atomics.ll`（`+a` vs 默认 `-a`）与双配置验收规范 |

## 本章目录

- [L06.1 VortexAddrSpaceMap（addrspace(3)）与 RISCVVortexLowerSharedMemPass](01-shared-mem-and-addrspace.md)
- [L06.2 块内屏障 vx_bar（0xCD0/0xCD2）的三层语义与防重排建模](02-barrier-and-memory-order.md)
- [L06.3 A 扩展 atomicrmw 降级、内存序与 __device__ 全局符号](03-atomics-and-globals.md)

## 开始前

核对 `vortex/VX_config.toml`：`VX_CFG_LMEM_ENABLE = true`、`VX_CFG_NUM_BARRIERS = 8`、`VX_CFG_EXT_A_ENABLE = false`（原子需独立构建目录开启 A）。

## 完成这一章

- **通过条件** 含静态与动态 `__shared__` 的 IR 经 `RISCVVortexLowerSharedMemPass` 后全部 `addrspace(3)` 归零到 `csrr(0xCDF) + offset` 并通过 `opt -passes=verify`；`-O2` 下 `vx_bar` 前后访存顺序不被重排；`+a` 生成 `amoadd.w`、默认配置不静默生成非法原子指令。
- **交付产物** 地址空间映射、LMEM 降低 Pass、屏障与原子 `lit` 回归集。

---

[上一章](../05-simt-isel-and-mir/README.md) · [全书目录](../../tutorial.md) · [下一章](../07-driver-and-runtime/README.md)
