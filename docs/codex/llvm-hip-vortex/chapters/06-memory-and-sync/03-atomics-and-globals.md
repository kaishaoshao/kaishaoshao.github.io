# L06.3 A 扩展 atomicrmw 降级、内存序与 __device__ 全局符号

原子操作与设备全局变量是正则 map/reduction 之外（如 histogram、工作队列）的两项核心机制。在 LLVM `RISCV` 后端里，标准 A 扩展的指令选择已经完全成熟，真正的工程难点在于**配置双轨隔离**、**LL/SC 与 SIMT 的活锁陷阱**以及 **`__device__` 全局符号的宿主访问契约**。

## 一、双轨配置：默认关 A vs 独立 A-enabled 构建

核对本机 `vortex/VX_config.toml`：`VX_CFG_EXT_A_ENABLE = false`（而参考 `common.mk` 历史性地写了 `-march=rv64imafd`）。因此原子能力必须分两套独立配置管理，**绝不可偷偷改掉默认构建目录**：

| 维度 | 默认配置（主线基线） | A-enabled 独立配置 |
|---|---|---|
| 编译选项 | `-mcpu=vortex`（无 `+a`） | `-mcpu=vortex -mattr=+a` / `-march=rv64imafd_zicsr_zifencei_zicond_xvortex1p0` |
| `VX_config.toml` | `VX_CFG_EXT_A_ENABLE = false` | 独立目录 `build64-atomic`（设置 `VX_CFG_EXT_A_ENABLE = true`） |
| `llvm-readelf -A` | 不含 `a2p1` | 含 `a2p1` |
| 遇到 `atomicAdd` 时 | 降为 `__atomic_fetch_add_4` libcall（或前端诊断拒绝） | 生成原生 `amoadd.w` / `amoadd.w.rl` / `amoadd.w.aqrl` |

独立 A-enabled SimX 构建命令模式（不影响默认 `build64`）：

```bash
mkdir -p /home/kaikai/vortex-word/vortex/build64-atomic
cd /home/kaikai/vortex-word/vortex/build64-atomic
# 在独立配置中打开 VX_CFG_EXT_A_ENABLE=true 后构建 simx 与 runtime
../configure --xlen=64 --tooldir=/home/kaikai/vortex-word/tools
# 修改生成的配置开启 EXT_A 后 make -C sim/simx && make -C sw/runtime
```

## 二、LLVM 23 原子降级、内存序映射与 `lit` 回归

设备头文件（[`examples/include/vortex_hip_device_runtime.h`](../../examples/include/vortex_hip_device_runtime.h)）将 HIP 原子直接映射到 Clang 内建原子：

```cpp
__device__ inline int atomicAdd(int* addr, int val) {
  return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
__device__ inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
  return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
__device__ inline int atomicExch(int* addr, int val) {
  return __atomic_exchange_n(addr, val, __ATOMIC_RELAXED);
}
__device__ inline int atomicMin(int* addr, int val) {
  return __atomic_fetch_min(addr, val, __ATOMIC_RELAXED);
}
__device__ inline int atomicMax(int* addr, int val) {
  return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED);
}
__device__ inline int atomicCAS(int* addr, int cmp, int val) {
  __atomic_compare_exchange_n(addr, &cmp, val, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
  return cmp; // 注：无 Zacas 时 LLVM 会把 cmpxchg 降级为 lr.w / sc.w 循环！
}
```

### 内存序到 RISC-V A 扩展指令后缀的精确映射

| C++ / LLVM 内存序 | `atomicrmw add i32` 生成指令 | 典型用途 |
|---|---|---|
| `monotonic` (`__ATOMIC_RELAXED`) | `amoadd.w rd, rs2, (rs1)` | `histogram` 无序计数累加 |
| `acquire` (`__ATOMIC_ACQUIRE`) | `amoadd.w.aq rd, rs2, (rs1)` | 消费者读就绪标志 |
| `release` (`__ATOMIC_RELEASE`) | `amoadd.w.rl rd, rs2, (rs1)` | 生产者发布数据完成标志 |
| `acq_rel` / `seq_cst` | `amoadd.w.aqrl rd, rs2, (rs1)` | 双向同步锁 / 工作队列票据 |

配套完整测试见 [`examples/l06/atomics-dual.ll`](../../examples/l06/atomics-dual.ll)，锁定 `+a` 与默认 `-a` 两条轨道：

```llvm
; llvm/test/CodeGen/RISCV/xvortex-atomics.ll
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

## 三、深度警告：`lr.w / sc.w`（LL/SC）在 SIMT 下的活锁与机器层循环陷阱

看看上面 `cas_word` 在 `RISCVExpandAtomicPseudoInsts.cpp`（注意它运行在 `addPreEmitPass2()`，**远晚于** IR 层的 `RISCVVortexDivergencePass`！）展开后的真实汇编：

```asm
.LBB_cas_loop:
  lr.w.aqrl  a3, (a0)
  bne        a3, a1, .LBB_cas_done   # <-- 机器层新生成的条件分支（无 vx_split）！
  sc.w.rl    a4, a2, (a0)
  bnez       a4, .LBB_cas_loop       # <-- 机器层新生成的回边分支（无 vx_split）！
.LBB_cas_done:
```

这里同时藏着**两个 GPU 编译器级深坑**：
1. **机器层隐藏分支**：`RISCVExpandAtomicPseudoInsts` 在发射前凭空插出了 `bne` 和 `bnez` 两个未受 `vx_split` 保护的分支！如果 warp 内 4 条 lane 同时竞争同一个地址，lane 0 成功、lane 1..3 失败，SIMT 锁步下极易互相破坏 reservation set 导致**无限活锁**；
2. **浮点数 `atomicAdd(float*, float)` 同样会走 CAS 循环**：RISC-V 标准 A 扩展没有浮点 `amoadd.s`，通常用 `atomicCAS` 模拟，会直接撞上上面的 LL/SC 活锁！

**工程对策（三级防线）**：
- **优先用单指令 AMO**：整型 `atomicAdd`/`atomicSub`/`atomicMin`/`atomicMax`/`atomicAnd`/`atomicOr`/`atomicXor`/`atomicExch` 都是单条无分支 `amo*.w`，零活锁、零机器分支风险；
- **若需原生无循环 CAS**：同步开启 `VX_CFG_EXT_ZACAS_ENABLE = true` 与 `-mattr=+a,+zacas`，让 LLVM 生成单条无分支 `amocas.w`；
- **未开 `+zacas` 时的 `RISCVVortexVerifySIMTPass` 策略**：若设备函数含 `cmpxchg` 展开出的 `LR_W`/`SC_W` 循环，在支持矩阵中明确标注为“仅限单 lane / uniform 地址（如 `if (threadIdx.x == 0)`）”，避免多 lane 同址 CAS 活锁。

## 四、`__device__` 全局变量（如 `__device__ int g_counter;`）的处理契约

HIP 程序中常见两类跨 kernel 共享状态：

| 方案 | 实现机制 | 适用阶段与边界 |
|---|---|---|
| 1. **推荐主线（显式设备指针参数）** | host 用 `hipMalloc` 申请、`hipMemset` 清零，经普通参数区传给 kernel | 零额外符号协议，全书默认首选 |
| 2. **`__device__` 静态全局变量** | 落在设备 ELF 的 `.data`/`.bss` 段；打包时导出全局符号名与设备 VMA 到只读表 `.vortex_globals`，runtime 提供 `hipGetSymbolAddress(void** devPtr, const void* symbol)` 与 `hipMemcpyToSymbol` | 初版 runtime 若未实现符号表导出，必须返回 `hipErrorInvalidSymbol` 而非静默写错地址 |

`hipGetSymbolAddress` 在 Clang `CGCUDANV.cpp` 中会自动调用 `__hipRegisterVar(fatbinHandle, hostVarAddr, deviceVarName, ext, size, constant, global)` 把宿主影子变量地址与设备符号名绑定——与 [L01.2](../01-hip-frontend/02-host-fatbin-and-stub.md) 的 `__hipRegisterFunction` 机制完全对称！

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 默认关 A 配置下跑原子测试 | 报链接缺符号或 SimX 非法指令，容易误判成环境故障 |
| 只测 4096 竞争计数（`monotonic`）就宣称内存序也通过 | 计数守恒证明不了 `release`/`acquire` 跨线程数据发布可见性 |
| 在同 warp 4 条 lane 上同时对同一地址跑无 Zacas 的 `atomicCAS` | `RISCVExpandAtomicPseudoInsts` 展开的 `lr/sc` 循环在 SIMT 下极易活锁 |
| 未评估 LMEM 是否支持硬件 AMO 就直接对 `__shared__` 调 `atomicAdd` | 需实测目标 SimX/RTL 对 LMEM 地址段的 AMO 行为并写进支持矩阵 |

## 这一节的产出

- `xvortex-atomics.ll`（[`examples/l06/atomics-dual.ll`](../../examples/l06/atomics-dual.ll)）覆盖 `amoadd.w`、`amoadd.w.rl`、`lr/sc` 与默认 `-a` 负例。
- 明确 LL/SC 活锁根因（`RISCVExpandAtomicPseudoInsts` 机器层隐藏循环）与 `__device__` 全局变量的 `__hipRegisterVar` 契约。

---

[上一节 · L06.2](02-barrier-and-memory-order.md) · [本章目录](README.md) · [下一节 · L06.4](04-warp-primitives-and-math.md)
