# L06.3 A 扩展 atomicrmw 降级、内存序与 __device__ 全局符号

原子操作与设备全局变量是正则 map/reduction 之外（如 histogram、工作队列）的两项核心机制。在 LLVM `RISCV` 后端里，标准 A 扩展的指令选择已经完全成熟，真正的工程难点在于**配置双轨隔离**、**内存序映射**以及 **`__device__` 全局符号的宿主访问契约**。

## 一、双轨配置：默认关 A vs 独立 A-enabled 构建

核对本机 `vortex/VX_config.toml`：`VX_CFG_EXT_A_ENABLE = false`（而参考 `common.mk` 历史性地写了 `-march=rv64imafd`）。因此原子能力必须分两套独立配置管理：

| 维度 | 默认配置（主线基线） | A-enabled 独立配置 |
|---|---|---|
| 编译选项 | `-mcpu=vortex`（无 `+a`） | `-mcpu=vortex -mattr=+a` / `-march=rv64imafd_...` |
| `VX_config.toml` | `VX_CFG_EXT_A_ENABLE = false` | `VX_CFG_EXT_A_ENABLE = true`（独立 `build64-atomic` 目录） |
| `llvm-readelf -A` | 不含 `a2p1` | 含 `a2p1` |
| 遇到 `atomicAdd` 时 | 降为 `__atomic_fetch_add_4` libcall（或前端诊断拒绝） | 生成原生 `amoadd.w` / `amoadd.w.rl` / `amoadd.w.aqrl` |

## 二、LLVM 23 原子降级与内存序 `lit` 回归

设备头文件将 HIP 原子直接映射到 Clang 内建原子：
```cpp
__device__ inline int atomicAdd(int* addr, int val) {
  return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
__device__ inline int atomicCAS(int* addr, int cmp, int val) {
  __atomic_compare_exchange_n(addr, &cmp, val, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
  return cmp; // 注：无 Zacas 时 LLVM 会把 cmpxchg 降级为 lr.w / sc.w 循环！
}
```

新建 `llvm/test/CodeGen/RISCV/xvortex-atomics.ll` 锁定三条关键行为：

```llvm
; RUN: llc -mtriple=riscv64 -mcpu=vortex -mattr=+a < %s | FileCheck %s --check-prefix=WITH-A
; RUN: llc -mtriple=riscv64 -mcpu=vortex < %s | FileCheck %s --check-prefix=NO-A

define i32 @hist_add(ptr %bin) "vortex-hip-kernel" {
; WITH-A-LABEL: hist_add:
; WITH-A:       amoadd.w a0, a1, (a0)
; NO-A-LABEL:   hist_add:
; NO-A:         call __atomic_fetch_add_4
  %old = atomicrmw add ptr %bin, i32 1 monotonic, align 4
  ret i32 %old
}

define i32 @release_publish(ptr %flag) "vortex-hip-kernel" {
; WITH-A-LABEL: release_publish:
; WITH-A:       amoadd.w.rl a0, a1, (a0)
  %old = atomicrmw add ptr %flag, i32 1 release, align 4
  ret i32 %old
}

define i32 @cas_word(ptr %p, i32 %cmp, i32 %val) "vortex-hip-kernel" {
; WITH-A-LABEL: cas_word:
; WITH-A:       lr.w.aqrl
; WITH-A:       sc.w.rl
  %res = cmpxchg ptr %p, i32 %cmp, i32 %val acq_rel monotonic
  %old = extractvalue { i32, i1 } %res, 0
  ret i32 %old
}
```

**特别提醒 `lr.w / sc.w`（LL/SC）与 SIMT 死锁风险**：
- 当同一 warp 内多个 lane 同时对**同一个地址**执行 `cmpxchg`（`lr.w`/`sc.w` 循环）时，若某条 lane 成功导致其余 lane 失败重来，且分支循环未正确处理分歧掩码，极易活锁！
- 因此：单指令 `amoadd.w` / `amomax.w` / `amoand.w` 远比 `lr/sc` 循环更安全；若需要原生无循环 CAS，需同步开启 `VX_CFG_EXT_ZACAS_ENABLE = true` 与 `-mattr=+a,+zacas` 生成单条 `amocas.w`！

## 三、`__device__` 全局变量（如 `__device__ int g_counter;`）的处理契约

HIP 程序中常见两类跨 kernel 共享状态：
1. **推荐主线（显式设备指针参数）**：由 host 用 `hipMalloc` 申请并在每次 launch 前 `hipMemset` 清零，通过普通参数区传指针——零额外符号协议，最易验证；
2. **`__device__` 静态全局变量**：编译后落在设备 ELF 的 `.bss`/`.data` 段，若要在 host 侧读写它，必须在打包阶段把非 `__vx_kentry_*` 的设备全局变量地址写入扩展符号表，并在 runtime 实现 `hipGetSymbolAddress` / `hipMemcpyToSymbol`（在初版 runtime 未实现该接口前，明确标为“未做”而非静默失败）。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 默认关 A 配置下跑原子测试 | 报链接缺符号或 SimX 非法指令，容易误判成环境故障 |
| 只测 4096 竞争计数（`monotonic`）就宣称内存序也通过 | 计数守恒证明不了 `release`/`acquire` 跨线程数据发布可见性 |
| 未评估 LMEM 是否支持硬件 AMO 就直接对 `__shared__` 调 `atomicAdd` | 需实测目标 SimX/RTL 对 LMEM 地址段的 AMO 行为并写进支持矩阵 |

## 这一节的产出

- `xvortex-atomics.ll`（覆盖 `amoadd.w`、`amoadd.w.rl`、`lr/sc` 与默认 `-a` 负例）以及双轨配置与 LL/SC 边界说明。

---

[上一节 · L06.2](02-barrier-and-memory-order.md) · [本章目录](README.md) · [下一节 · L07.1](../07-driver-and-runtime/01-clang-driver-and-offload.md)
