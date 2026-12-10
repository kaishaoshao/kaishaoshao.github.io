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
// llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td
// 注：int_riscv_vortex_vote_all 已在 L02.3 定义（带 llvm_anyint_ty 重载），此处补齐其余三条：
let TargetPrefix = "riscv" in {
  class VortexVoteIntrinsic
      : Intrinsic<[llvm_i64_ty], [llvm_i64_ty], [IntrNoMem, IntrConvergent]>;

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
// llvm/include/llvm/IR/IntrinsicsRISCVXVortex.td
let TargetPrefix = "riscv" in {
  class VortexShflIntrinsic
      : Intrinsic<[llvm_i64_ty], [llvm_i64_ty, llvm_i64_ty],
                  [IntrNoMem, IntrConvergent]>;
  def int_riscv_vortex_shfl_up   : VortexShflIntrinsic;
  def int_riscv_vortex_shfl_down : VortexShflIntrinsic;
  def int_riscv_vortex_shfl_bfly : VortexShflIntrinsic;
  def int_riscv_vortex_shfl_idx  : VortexShflIntrinsic;
}

// llvm/lib/Target/RISCV/RISCVInstrInfoXVortex.td（SelectionDAG 模式，缺了会报 Cannot select！）
let Predicates = [HasVendorXVortex, IsRV64] in {
  def : Pat<(i64 (int_riscv_vortex_shfl_up   GPR:$rs1, GPR:$rs2)), (VX_SHFL_UP   GPR:$rs1, GPR:$rs2)>;
  def : Pat<(i64 (int_riscv_vortex_shfl_down GPR:$rs1, GPR:$rs2)), (VX_SHFL_DOWN GPR:$rs1, GPR:$rs2)>;
  def : Pat<(i64 (int_riscv_vortex_shfl_bfly GPR:$rs1, GPR:$rs2)), (VX_SHFL_BFLY GPR:$rs1, GPR:$rs2)>;
  def : Pat<(i64 (int_riscv_vortex_shfl_idx  GPR:$rs1, GPR:$rs2)), (VX_SHFL_IDX  GPR:$rs1, GPR:$rs2)>;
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
3. **链接 `libm.a` 时的“非内联函数分歧”与 SIMT 重编实战**：
   - 当设备 kernel 在一个 `if (i < n)` 分歧分支内调用了 `$TOOLS/libc64/lib/libm.a` 里的 `sinf(x)`/`expf(x)`，因为原版 `libm.a` 是**提前用标准标量编译器预编译好的静态库**，其内部的区间归约 `if/else` **完全没有** `vx_split`/`vx_join`！一旦同 warp 里不同 lane 的输入落在不同区间（如 lane 0 走 `|x| < 1e-4` 泰勒快路径、lane 1 走通用多项式路径），就会静默算错！
   - **完整根治方案（两轨任选或叠加）**：
     - **方案 A（通用完整：用 `-mcpu=vortex` 交叉重编 `libm_vortex.a`）**：用你刚做好的 LLVM 23 编译器（开启 `+xvortex`，使 [L05.2](../05-simt-isel-and-mir/02-token-ra-and-device-calls.md) 的 SIMT Pass 覆盖全部设备函数）重新编译开源单精度数学源码（如 `musl/src/math/*.c` 或 `newlib/libm/math/*.c`），打包成 `libm_vortex.a` 替换链接行里的 `-lm`！
       配套可复用重编与验证脚本见 [`examples/l06/build_simt_libm.sh`](../../examples/l06/build_simt_libm.sh)，核心编译标志如下：
       ```bash
       # 用你的 -mcpu=vortex 编译器逐个编译 musl/newlib 数学源文件
       "$CLANG" --target=riscv64-unknown-elf -mcpu=vortex -mabi=lp64d -mcmodel=medany \
         -O2 -fno-math-errno -fno-trapping-math -ffunction-sections -fdata-sections \
         -mllvm -disable-loop-idiom-all -I"$MATH_SRC/include" -c "$f" -o "$obj"
       "$LLVM_AR" rcs libm_vortex.a "$BUILD_DIR"/*.o

       # 验收：1) readelf 确认含 xvortex1p0 且无意外的 a2p1/c2p0；
       #       2) objdump 确认 expf/sinf 内部条件分支已被保护（带 vx_split/vx_join 或纯 czero）！
       "$LLVM_READELF" -A libm_vortex.a | head -n 20
       "$LLVM_OBJDUMP" -d libm_vortex.a | rg -C 3 '<expf>:|vx_split|vx_join'
       ```
     - **方案 B（轻量零调用开销：纯头文件无分支设备数学函数）**：对深度学习算子最高频的 `expf`/`tanhf`/`rsqrtf`，在设备头文件中直接用无分支区间归约 + 极小极大（minimax）多项式实现，只产生 `fmadd.s` 和 `czero`——**零函数调用、零栈帧、零 `vx_split`、天然 100% SIMT 安全**：
       ```cpp
       // 无分支单精度 fast_expf（Softmax / SiLU / GELU 高频核心，仅依赖 RV64F + Zicond）
       __device__ inline float __vx_fast_expf(float x) {
         // 钳位防溢出：[-88.0, 88.0]
         x = (x < -88.0f) ? -88.0f : ((x > 88.0f) ? 88.0f : x);
         constexpr float kLog2E = 1.4426950408889634f;
         constexpr float kLn2   = 0.6931471805599453f;
         float kf = __builtin_rintf(x * kLog2E);
         int   ki = static_cast<int>(kf);
         float r  = x - kf * kLn2; // |r| <= ln(2)/2
         // 5 阶泰勒/极小极大展开（全部编译成 fmadd.s 流水线）
         float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                   r * (0.04166667f + r * 0.00833333f))));
         // 乘以 2^ki：IEEE-754 指数位构造（零分支！）
         uint32_t scale_bits = static_cast<uint32_t>(ki + 127) << 23;
         float scale;
         __builtin_memcpy(&scale, &scale_bits, sizeof(scale));
         return p * scale;
       }
       ```
       若在 [L07.1](../07-driver-and-runtime/01-clang-driver-and-offload.md) 的 `VortexHIPToolChain::buildLinker()` 中优先链接 `libm_vortex.a`，同时给快路径提供 `__expf` → `__vx_fast_expf`（或开启 TFU 时走 `vx_ex2f`），就同时兼顾了**任意 `libm` 函数的 SIMT 正确性**与**高频算子的极致性能**！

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

下一章 [L07.1 Clang 23 Driver 路由：OffloadArch::VORTEX 与 VortexHIPToolChain](../07-driver-and-runtime/01-clang-driver-and-offload.md)把这些能力接到一条命令的编译与运行链上。

---

[上一节 · L06.3](03-atomics-and-globals.md) · [本章目录](README.md) · [下一节 · L07.1](../07-driver-and-runtime/01-clang-driver-and-offload.md)
