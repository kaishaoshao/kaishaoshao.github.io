# L06.4 Warp 级原语（VX_VOTE / VX_SHFL）与设备数学库（libm / compiler-rt / TFU）

前面三节解决了共享内存、块内屏障和原子操作，但把真实 HIP 代码搬到 Vortex 上时，立刻还会撞上两堵极常见的墙：
1. **Warp 级协同原语**：`__all` / `__any` / `__ballot` 和 `__shfl_down` / `__shfl_xor`（规约、扫描、Softmax、矩阵转置的高频核心）；
2. **设备侧数学库与编译器运行库**：只要 kernel 里写了一行 `expf(x)`、`sinf(x)`、`sqrtf(x)` 甚至一个简单清零循环，就会牵扯到 `libm.a`、`libclang_rt.builtins-riscv64.a`、`-disable-loop-idiom-all` 和 Vortex 可选的 TFU（超越函数单元）。

这一节全部对照本机 Vortex 硬件源码（`sim/simx/decode.cpp`、`alu_unit.cpp`、`sw/kernel/include/vx_tfu.h`、`tests/hip/common.mk`），把这两块彻底闭环。

## 一、Warp 投票原语：`VX_VOTE_*` → `__all` / `__any` / `__ballot`

核对本机 `vortex/sim/simx/alu_unit.cpp`（第 268～294 行），Vortex 硬件 ALU 已经原生实现了四条投票指令（`CUSTOM0 = 0x0b, funct7 = 1, funct3 = 0..3, rs2 = 0`）：

```cpp
// sim/simx/alu_unit.cpp 硬件真源语义摘录
for (uint32_t t = thread_start; t < num_threads; ++t) {
  if (!tmask.test(t)) continue;     // 只统计当前活跃 lane！
  auto is_pred = rs1_data[t].i & 0x1;
  if (is_pred) { has_vote_true = true; ballot |= (Word(1) << t); }
  else         { has_vote_false = true; }
}
// ALL: !has_vote_false | ANY: has_vote_true | UNI: !has_vote_true || !has_vote_false | BAL: ballot
```

### 1. LLVM 23 Intrinsic + SelectionDAG Pat（拟实现）

在 `llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td` 中补齐四条（**全部必须带 `IntrConvergent`，严禁加 `Const`**）：

```tablegen
let TargetPrefix = "riscv" in {
  class VortexVoteIntrinsic
      : Intrinsic<[llvm_i64_ty], [llvm_i64_ty], [IntrNoMem, IntrConvergent]>;

  def int_riscv_vortex_vote_all    : VortexVoteIntrinsic;
  def int_riscv_vortex_vote_any    : VortexVoteIntrinsic;
  def int_riscv_vortex_vote_uni    : VortexVoteIntrinsic;
  def int_riscv_vortex_vote_ballot : VortexVoteIntrinsic;
}
```

在 `RISCVInstrInfoXVortex.td` 对应 4 条 Pattern：

```tablegen
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_vote_all    GPR:$rs1)), (VX_VOTE_ALL    GPR:$rs1)>;
  def : Pat<(i64 (int_riscv_vortex_vote_any    GPR:$rs1)), (VX_VOTE_ANY    GPR:$rs1)>;
  def : Pat<(i64 (int_riscv_vortex_vote_uni    GPR:$rs1)), (VX_VOTE_UNI    GPR:$rs1)>;
  def : Pat<(i64 (int_riscv_vortex_vote_ballot GPR:$rs1)), (VX_VOTE_BALLOT GPR:$rs1)>;
}
```

### 2. HIP 设备头文件封装与 4-lane `warpSize` 陷阱

在 [`examples/include/vortex_hip_device_runtime.h`](../../examples/include/vortex_hip_device_runtime.h) 中暴露标准 HIP 接口：

```cpp
// 本机 VX_config.toml 基线：VX_CFG_NUM_THREADS = 4（不是 NVIDIA 的 32，也不是 AMD 的 64！）
inline constexpr int warpSize = 4;

__device__ inline int __all(int pred) {
  return static_cast<int>(__builtin_riscv_vortex_vote_all(pred != 0 ? 1ULL : 0ULL));
}
__device__ inline int __any(int pred) {
  return static_cast<int>(__builtin_riscv_vortex_vote_any(pred != 0 ? 1ULL : 0ULL));
}
__device__ inline uint64_t __ballot(int pred) {
  return __builtin_riscv_vortex_vote_ballot(pred != 0 ? 1ULL : 0ULL);
}
```

**特别注意 `pred != 0` 归一化**：看上面 `alu_unit.cpp` 第 275 行 `rs1_data[t].i & 0x1`——硬件**只看最低位 bit 0**！如果 HIP 用户传入 `__any(2)`（C++ 中非零为真，但最低位是 0！），直接把 `2` 塞给 `vx_vote_any` 会得到错误的 `0`！因此在头文件封装里必须先 `pred != 0 ? 1ULL : 0ULL`（编译器会生成一条 `snez`）。

## 二、Warp 内跨 Lane 洗牌：`VX_SHFL_*` → `__shfl_down` / `__shfl_xor`

同样核对本机 `sim/simx/decode.cpp`（第 1061～1077 行）与 `alu_unit.cpp`（第 295～335 行），Vortex 原生支持四条 Shuffle 指令（`CUSTOM0 = 0x0b, funct7 = 1, funct3 = 4..7`）：

| `funct3` | 指令 | 语义 | `rs2` 位段打包规则（核对 `alu_unit.cpp`） |
|---|---|---|---|
| `4` | `vx_shfl_up rd, rs1, rs2` | 从 `lane - delta` 读取 | `bval = rs2[5:0]`（偏移/索引） |
| `5` | `vx_shfl_down rd, rs1, rs2` | 从 `lane + delta` 读取 | `cval = rs2[11:6]`（clamp 边界，默认 `width - 1`） |
| `6` | `vx_shfl_bfly rd, rs1, rs2` | 从 `lane ^ mask` 读取（蝴蝶规约） | `mask = rs2[17:12]`（分段掩码，默认 `0` 表示整 warp） |
| `7` | `vx_shfl_idx rd, rs1, rs2` | 从任意 `src_lane` 广播读取 | `bc = (mask << 12) \| (cval << 6) \| bval` |

> **硬件边界约束（核对 `alu_unit.cpp` 第 296 行注释）**：Vortex 的 permute 网络跨越的是单个 SIMD group（宽度 `VX_CFG_NUM_ALU_LANES`）；在默认 `VX_CFG_NUM_THREADS = 4`、`VX_CFG_NUM_ALU_LANES = 4` 下正好覆盖整个 warp；若未来把 `NUM_THREADS` 调大到超过 `NUM_ALU_LANES`，跨 group 的 `__shfl` 必须退回到 LMEM 共享内存模拟，否则会静默截断到子组内！

### 1. Intrinsic / Pat 与零共享内存 Warp 规约示例

```tablegen
// IntrinsicsRISCVXVortex.td
let TargetPrefix = "riscv" in {
  class VortexShflIntrinsic
      : Intrinsic<[llvm_i64_ty], [llvm_i64_ty, llvm_i64_ty],
                  [IntrNoMem, IntrConvergent]>;
  def int_riscv_vortex_shfl_up   : VortexShflIntrinsic;
  def int_riscv_vortex_shfl_down : VortexShflIntrinsic;
  def int_riscv_vortex_shfl_bfly : VortexShflIntrinsic;
  def int_riscv_vortex_shfl_idx  : VortexShflIntrinsic;
}
```

```cpp
// 设备头文件封装：将 float 按位 bitcast 到 uint64_t 走硬件 VX_SHFL_DOWN
__device__ inline int __shfl_down(int var, unsigned int delta, int width = warpSize) {
  uint64_t cval = static_cast<uint64_t>(width - 1);
  uint64_t mask = static_cast<uint64_t>(warpSize - width);
  uint64_t bc   = (mask << 12) | (cval << 6) | (delta & 0x3Fu);
  return static_cast<int>(__builtin_riscv_vortex_shfl_down(
      static_cast<uint64_t>(static_cast<uint32_t>(var)), bc));
}

// 4-lane 无 LMEM Warp 求和（仅需 2 条 vx_shfl_down + 2 条 add，无需 __syncthreads）
__device__ inline int warp_reduce_sum(int v) {
  for (int offset = warpSize >> 1; offset > 0; offset >>= 1)
    v += __shfl_down(v, offset);
  return v;
}
```

## 三、设备侧数学库、Compiler-RT 与可选 TFU 加速

真实 HIP 算子（Softmax、LayerNorm、RoPE、物理仿真）离不开 `sqrtf`/`expf`/`logf`/`sinf`/`cosf`/`tanhf`。在裸机 `riscv64-unknown-elf` 目标下，必须把数学函数分成三层清晰管理：

| 层级 | 覆盖函数 | 生成指令 / 链接库 | 依赖配置 |
|---|---|---|---|
| **第 1 层：RV64FD 原生指令** | `+ - * /`、`sqrtf`/`sqrt`、`fmaf`、`fabsf`、`fminf`/`fmaxf` | `fadd.s`、`fdiv.s`、`fsqrt.s`、`fmadd.s`、`fsgnjx.s` | 默认 `-mcpu=vortex`（已开 `+f,+d`）直接生成 |
| **第 2 层：裸机 `libm` + `compiler-rt`** | `sinf`/`cosf`/`expf`/`logf`/`powf`/`tanhf`、软浮点/128 位整数辅助 | 链接 `-L$TOOLS/libc64/lib -lm -lc` 与 `libclang_rt.builtins-riscv64.a` | 默认配置即可链接运行（高精度 IEEE 标量实现） |
| **第 3 层（可选快路径）：Vortex TFU** | `__expf`/`__logf`/`__sinf`/`rsqrtf`/`__frcp_rn` | `CUSTOM2 (0x5b)`：`vx_rcpf(0)`/`vx_rsqrtf(1)`/`vx_ex2f(2)`/`vx_lg2f(3)`/`vx_sinpif(4)`/`vx_cospif(5)`/`vx_tanhf(6)` | **默认关**（`VX_CFG_EXT_TFU_ENABLE = false`），仅独立 TFU 构建可用 |

### 三个裸机设备编译必踩陷阱（核对 `vortex/tests/hip/common.mk`）

1. **必须加 `-mllvm -disable-loop-idiom-all`**：
   - 原因：`-O2`/`-O3` 下的 `LoopIdiomRecognize` 会把 `for (int i = 0; i < N; ++i) buf[i] = 0;` 识别并改写成 `call @memset`！
   - 后果：在裸机独立 ELF 或未链接完整 `libc` 时直接报 `undefined symbol: memset`；即便链接了 `libc`，标量 `memset` 内部含未针对 SIMT 裁剪的分支循环，性能与栈深均不可控！
2. **必须加 `-fno-math-errno`（或设备侧默认禁止 `errno`）**：
   - 原因：如果不关 `errno`，Clang 会把 `sqrtf(x)` 编成“若 `x < 0` 调库函数设置全局 `errno`”，生成不必要的 `call sqrtf` 与额外分支，而不是直接发射单条硬件 `fsqrt.s`！
3. **链接 `libm.a` 时的“非内联函数分歧”提醒**：
   - 当设备 kernel 在一个 `if (i < n)` 分歧分支内调用了 `libm.a` 里的 `sinf(x)`，因为 `libm.a` 是**提前用标准标量编译器预编译好的静态库**，其内部 `if/else` 区间归约**没有** `vx_split`/`vx_join`！
   - 应对策略：
     - 要么保证跨线程调用 `libm` 时做全 warp 统一调用（先算完再用 `select` 过滤）；
     - 要么用我们的 `-mcpu=vortex`（开启 `+xvortex` SIMT Pass）**重新编译一份带 SIMT 保护的设备版 `libm`（或小型 header-only `device_math.h`）**，从根源消除预编译静态库里的未保护分歧分支！

## 四、`lit / FileCheck` 回归（[`examples/l06/warp-vote.ll`](../../examples/l06/warp-vote.ll)）

```llvm
; RUN: llc -mtriple=riscv64 -mcpu=vortex -verify-machineinstrs < %s | FileCheck %s

declare i64 @llvm.riscv.vortex.vote.ballot(i64)
declare i64 @llvm.riscv.vortex.shfl.down(i64, i64)

define i64 @test_ballot_and_shfl(i64 %pred, i64 %val) "vortex-hip-kernel" {
; CHECK-LABEL: test_ballot_and_shfl:
; CHECK:       vx_vote_ballot
; CHECK:       vx_shfl_down
; CHECK:       ret
  %b = call i64 @llvm.riscv.vortex.vote.ballot(i64 %pred)
  %s = call i64 @llvm.riscv.vortex.shfl.down(i64 %val, i64 193) ; cval=3(<<6=192) | delta=1
  %r = add i64 %b, %s
  ret i64 %r
}
```

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 直接把原始 `int pred` 传给 `vx_vote_any` 不做 `pred != 0` | 硬件只取 `rs1 & 1`，传入 `2` 或 `4` 会被误判为假 |
| 照搬 CUDA 代码把 `warpSize` 写死为 `32`（或 `0xffffffff`） | 本机 Vortex 为 4-lane warp，规约步长 `16/8/4` 全部越界错算 |
| 漏传 `-fno-math-errno` 或 `-mllvm -disable-loop-idiom-all` | `sqrtf` 退化为库调用；简单清零循环被改写为 `memset` |
| 在分歧分支内直接调用标量预编译 `libm.a` 的 `expf`/`sinf` | 静态库内部分支缺少 `vx_split`/`vx_join`，混合 lane 下静默算错 |

## 这一节的产出

- `VX_VOTE_*` 与 `VX_SHFL_*` 的完整四层打通方案、`rs2` 打包公式与 4-lane Warp 规约代码。
- 裸机设备数学库三层策略（原生 FD / `libm`+`compiler-rt` / 可选 TFU）及 `-fno-math-errno`、`-disable-loop-idiom-all`、预编译 `libm` 分歧风险治理。

---

[上一节 · L06.3](03-atomics-and-globals.md) · [本章目录](README.md) · [下一节 · L07.1](../07-driver-and-runtime/01-clang-driver-and-offload.md)
