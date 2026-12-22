# 6.2 节：实现归约、向量化并列 argmax/argmin 与整数扫描

## 1. 这节课做什么

`S5-02` 从真实 Triton 源码识别 `tt.reduce` 的 combine region 和 `tt.scan` 的 axis。本节提供两份**可直接编译、无冲突接入主线**的代码：
1. **设备端纯 RVV 叶函数库 [collectives.c](../../examples/ch06/collectives.c)**：默认**不定义 `kernel_entry()`**（可直接放进 `_RUNTIME_EXTRA_SRCS` 与 `entry.o` 链接），补齐 `sum`/`min`/`max`/`umin`/`umax`/`and`/`or`/`xor`、FP32 有序归约（`zve32f`）、**真正向量化的 `vmseq.vx + vfirst.m` 最左并列 `argmax`/`argmin`** 与 `u32` 前缀扫描；
2. **MLIR C++ Pass [CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp)**：把 1D `linalg.reduce`（11 种整型/浮点归约）重写为向量寄存器常驻累加主循环 + 循环外唯一 1 次 `vector.reduction`。

## 2. 主线 MLIR 降级路由与叶函数 API

从第 5 章的结构化主线出发，`tt.reduce` 与 `tt.scan` 按算子语义分两条路径收敛到同一套 RVV 1.0（`Zve32f`）指令：

| Triton 算子 | 推荐主线 MLIR 路径 | 最终 RVV 指令 / 叶函数 |
| --- | --- | --- |
| `tl.sum` / `tl.max` / `tl.min`（整型与 FP32 标准二元结合归约） | `tt.reduce` → `linalg.reduce` → `CoralReduceToRvvPass` / [6.1 节 `RVVVectorizePipeline.cpp`](../../examples/ch06/RVVVectorizePipeline.cpp) | `vredsum.vs` / `vredmax.vs` / `vredmin.vs` / `vredmaxu.vs` / `vredminu.vs` / `vredand.vs` / `vredor.vs` / `vredxor.vs` / `vfredosum.vs` / `vfredmax.vs` / `vfredmin.vs` |
| `tl.argmax` / `tl.argmin`（并列取最左索引） | `tt.reduce` 含 `(val, idx)` 双路状态，标准 `llvm.vector.reduce` 无法表达 | 路由到 `coral_rvv_argmax_i32` / `coral_rvv_argmin_i32`（`vredmax`/`vredmin` 求极值 + **`vmseq.vx` + `vfirst.m`** 定位最左匹配；`n == 0` 返回 `-1`） |
| `tl.cumsum`（整数前缀扫描） | MLIR `vector` 方言无通用 `vector.scan` 直出 `vslideup` | 校验轴与连续性后调用 `coral_rvv_scan_sum_u32`（Hillis-Steele `vslideup.vx` + `vadd.vv` + 跨段 `vslidedown.vx` carry 传递） |

### `collectives.c` 导出的 14 个可链接设备函数

| 函数签名 | 对应核心 RVV 指令 | 扩展要求 | 说明 |
| --- | --- | --- | --- |
| `int32_t coral_rvv_reduce_sum_i32(const int32_t *x, uint32_t n)` | `vredsum.vs` | `Zve32x` | 初值 `0`，每轮按 `vl` 分段累加 |
| `int32_t coral_rvv_reduce_max_i32(const int32_t *x, uint32_t n)` | `vredmax.vs` | `Zve32x` | 初值 `INT32_MIN`，有符号极值 |
| `int32_t coral_rvv_reduce_min_i32(const int32_t *x, uint32_t n)` | `vredmin.vs` | `Zve32x` | 初值 `INT32_MAX`，有符号极值 |
| `uint32_t coral_rvv_reduce_max_u32(const uint32_t *x, uint32_t n)` | `vredmaxu.vs` | `Zve32x` | 初值 `0u`，无符号极值 |
| `uint32_t coral_rvv_reduce_min_u32(const uint32_t *x, uint32_t n)` | `vredminu.vs` | `Zve32x` | 初值 `UINT32_MAX`，无符号极值 |
| `uint32_t coral_rvv_reduce_and_u32(const uint32_t *x, uint32_t n)` | `vredand.vs` | `Zve32x` | 初值 `UINT32_MAX`，按位与归约 |
| `uint32_t coral_rvv_reduce_or_u32(const uint32_t *x, uint32_t n)` | `vredor.vs` | `Zve32x` | 初值 `0u`，按位或归约 |
| `uint32_t coral_rvv_reduce_xor_u32(const uint32_t *x, uint32_t n)` | `vredxor.vs` | `Zve32x` | 初值 `0u`，按位异或归约 |
| `float coral_rvv_reduce_sum_f32(const float *x, uint32_t n)` | `vfredosum.vs` | `Zve32f` | 初值 **`-0.0f`**，严格 IEEE-754 有序求和 |
| `float coral_rvv_reduce_max_f32(const float *x, uint32_t n)` | `vfredmax.vs` | `Zve32f` | 初值 `-Inf` |
| `float coral_rvv_reduce_min_f32(const float *x, uint32_t n)` | `vfredmin.vs` | `Zve32f` | 初值 `+Inf` |
| `int32_t coral_rvv_argmax_i32(const int32_t *x, uint32_t n)` | `vredmax.vs` + `vmseq.vx` + `vfirst.m` | `Zve32x` | 全向量两遍实现，并列取最左；`n==0` 返回 `-1` |
| `int32_t coral_rvv_argmin_i32(const int32_t *x, uint32_t n)` | `vredmin.vs` + `vmseq.vx` + `vfirst.m` | `Zve32x` | 全向量两遍实现，并列取最左；`n==0` 返回 `-1` |
| `void coral_rvv_scan_sum_u32(const uint32_t *x, uint32_t *y, uint32_t n)` | `vslideup.vx` + `vadd.vv` + `vslidedown.vx` | `Zve32x` | 段内 Hillis-Steele 前缀和 + 跨段 `carry` |

> **为什么不再和 `entry.c` 抢 `kernel_entry`？**
> 独立 QEMU 夹具 `examples/ch06/run.py` 会在编译参数里加 `-DCORAL_STANDALONE_FIXTURE` 启用文末的 `kernel_entry`；当你把 `collectives.c` 放进 `triton-coral/third_party/coral/backend/runtime/` 并在 `_RUNTIME_EXTRA_SRCS` 中启用时，**不要定义该宏**，即可与 `entry.o` 无冲突静态链接，并由生成的 LLVM IR 直接调用上面的 `coral_rvv_*` 符号。

## 3. 完整单核 RVV 叶函数源码（`examples/ch06/collectives.c`）

```c
/* collectives.c — CoralNPU RVV 1.0 (RV32IMF_Zve32f_Zvl128b) 设备端归约与扫描叶函数库。
 *
 * 关键修复：
 *   1) 默认不定义 kernel_entry()，可直接放进 triton-coral 的 _RUNTIME_EXTRA_SRCS
 *      与 entry.c 静态链接，彻底消除 `duplicate symbol: kernel_entry` 错误；
 *      仅在独立 QEMU/测试夹具编译时传 -DCORAL_STANDALONE_FIXTURE 启用 kernel_entry。
 *   2) argmax / argmin 第二遍改用真正的 RVV `vmseq.vx` + `vfirst.m` 定位最左匹配，
 *      n == 0 时返回 -1（不再静默写 0）。
 *   3) 补齐 min / umin / umax / and / or / xor 整数归约；当编译器开启 zve32f
 *      （与 coral-rvv-sim 的 -DZVE32F_ON 一致）时额外提供 f32 有序求和与极值归约。
 */
#include <limits.h>
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int32_t coral_rvv_reduce_sum_i32(const int32_t *x, uint32_t n) {
  int32_t acc = 0;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

int32_t coral_rvv_reduce_max_i32(const int32_t *x, uint32_t n) {
  int32_t acc = INT32_MIN;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    vint32m1_t reduced = __riscv_vredmax_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

int32_t coral_rvv_reduce_min_i32(const int32_t *x, uint32_t n) {
  int32_t acc = INT32_MAX;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t data = __riscv_vle32_v_i32m1(x, vl);
    vint32m1_t seed = __riscv_vmv_s_x_i32m1(acc, vl);
    vint32m1_t reduced = __riscv_vredmin_vs_i32m1_i32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_i32m1_i32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_max_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = 0u;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredmaxu_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_min_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = UINT32_MAX;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredminu_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_and_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = UINT32_MAX;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredand_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_or_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = 0u;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredor_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

uint32_t coral_rvv_reduce_xor_u32(const uint32_t *x, uint32_t n) {
  uint32_t acc = 0u;
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t data = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t seed = __riscv_vmv_s_x_u32m1(acc, vl);
    vuint32m1_t reduced = __riscv_vredxor_vs_u32m1_u32m1(data, seed, vl);
    acc = __riscv_vmv_x_s_u32m1_u32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

#if defined(__riscv_zve32f)
/* CoralNPU RTL（rvv_core_mini_axi_sim / coral-rvv-sim）默认开启 -DZVE32F_ON，
 * 支持单精度向量浮点指令与归约（宽化 vfw* 仍非法并会在译码期 trap）。 */
float coral_rvv_reduce_sum_f32(const float *x, uint32_t n) {
  float acc = -0.0f; /* IEEE-754 加法单位元为 -0.0f */
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t data = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t seed = __riscv_vfmv_s_f_f32m1(acc, vl);
    vfloat32m1_t reduced = __riscv_vfredosum_vs_f32m1_f32m1(data, seed, vl);
    acc = __riscv_vfmv_f_s_f32m1_f32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

float coral_rvv_reduce_max_f32(const float *x, uint32_t n) {
  float acc = -__builtin_inff();
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t data = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t seed = __riscv_vfmv_s_f_f32m1(acc, vl);
    vfloat32m1_t reduced = __riscv_vfredmax_vs_f32m1_f32m1(data, seed, vl);
    acc = __riscv_vfmv_f_s_f32m1_f32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}

float coral_rvv_reduce_min_f32(const float *x, uint32_t n) {
  float acc = __builtin_inff();
  while (n != 0) {
    size_t vl = __riscv_vsetvl_e32m1(n);
    vfloat32m1_t data = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t seed = __riscv_vfmv_s_f_f32m1(acc, vl);
    vfloat32m1_t reduced = __riscv_vfredmin_vs_f32m1_f32m1(data, seed, vl);
    acc = __riscv_vfmv_f_s_f32m1_f32(reduced);
    x += vl;
    n -= vl;
  }
  return acc;
}
#endif

static int32_t find_first_i32_rvv(const int32_t *x, uint32_t n, int32_t target) {
  uint32_t base = 0;
  while (base < n) {
    size_t vl = __riscv_vsetvl_e32m1(n - base);
    vint32m1_t data = __riscv_vle32_v_i32m1(x + base, vl);
    vbool32_t match = __riscv_vmseq_vx_i32m1_b32(data, target, vl);
    long idx = __riscv_vfirst_m_b32(match, vl);
    if (idx >= 0)
      return (int32_t)(base + (uint32_t)idx);
    base += (uint32_t)vl;
  }
  return -1;
}

int32_t coral_rvv_argmax_i32(const int32_t *x, uint32_t n) {
  if (n == 0)
    return -1;
  int32_t maximum = coral_rvv_reduce_max_i32(x, n);
  return find_first_i32_rvv(x, n, maximum);
}

int32_t coral_rvv_argmin_i32(const int32_t *x, uint32_t n) {
  if (n == 0)
    return -1;
  int32_t minimum = coral_rvv_reduce_min_i32(x, n);
  return find_first_i32_rvv(x, n, minimum);
}

void coral_rvv_scan_sum_u32(const uint32_t *x, uint32_t *y, uint32_t n) {
  uint32_t carry = 0;
  for (size_t vl; n != 0; x += vl, y += vl, n -= vl) {
    vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t value = __riscv_vle32_v_u32m1(x, vl);
    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
    for (size_t shift = 1; shift < vl; shift *= 2) {
      /* vslideup 低位保留目标寄存器 zero 中的 0。 */
      vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(zero, value, shift, vl);
      value = __riscv_vadd_vv_u32m1(value, shifted, vl);
    }
    value = __riscv_vadd_vx_u32m1(value, carry, vl);
    __riscv_vse32_v_u32m1(y, value, vl);
    vuint32m1_t last = __riscv_vslidedown_vx_u32m1(value, vl - 1, vl);
    carry = __riscv_vmv_x_s_u32m1_u32(last);
  }
}

#ifdef CORAL_STANDALONE_FIXTURE
/* 仅用于 examples/ch06/run.py 独立 QEMU 夹具测试；链接进 triton-coral 主线时
 * 不要定义 CORAL_STANDALONE_FIXTURE，以免与 entry.c 的 kernel_entry 冲突。 */
#include "task_abi.h"

void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2 || args->size != sizeof(*args))
    return;
  const int32_t *x = (const int32_t *)(uintptr_t)args->bindings[0];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[1];
  uint32_t n = args->scalars[0];
  switch (args->scalars[1]) {
    case 0: *y = coral_rvv_reduce_sum_i32(x, n); break;
    case 1: *y = coral_rvv_reduce_max_i32(x, n); break;
    case 2:
      if (n == 0)
        return;
      *y = coral_rvv_argmax_i32(x, n);
      break;
    case 3: coral_rvv_scan_sum_u32((const uint32_t *)x, (uint32_t *)y, n); break;
    default: return;
  }
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
#endif
```

---

## 4. 完整可编译的 C++ 归约向量化 Pass：`CoralReduceToRvvPass.cpp`

[examples/ch06/CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp) 把 1D `memref` 上的 `linalg.reduce`（支持 **11 种归约**：`AddI`/`AddF`/`MinSI`/`MaxSI`/`MinUI`/`MaxUI`/`AndI`/`OrI`/`XorI`/`MinF`/`MaxF`）重写为**向量寄存器常驻累加主循环 + 循环外唯一 1 次 `vector.reduction`**：

### 优化前后 MLIR IR 对照（`VLEN=128`, `LMUL=2`, `SEW=32` → `VLMAX=8`）

```mlir
// 【转换前】：来自 Ch05 的标准 linalg.reduce（尚未向量化）
linalg.reduce ins(%x : memref<?xi32>) outs(%out : memref<i32>) dimensions = [0]
  (%in: i32, %init: i32) {
    %sum = arith.addi %in, %init : i32
    linalg.yield %sum : i32
  }

// 【转换后】：每轮纵向处理 8 个 i32（in_bounds=[false] + pad=neutral 安全保护尾块），出循环后唯一 1 次横向归约
%v0 = arith.constant dense<0> : vector<8xi32>
%vacc = scf.for %i = %c0 to %N step %c8 iter_args(%acc = %v0) -> (vector<8xi32>) {
  %chunk = vector.transfer_read %x[%i], %c0_i32 : memref<?xi32>, vector<8xi32>
  %next = arith.addi %acc, %chunk : vector<8xi32>
  scf.yield %next : vector<8xi32>
}
%red = vector.reduction <add>, %vacc : vector<8xi32> into i32   // -> LLVM -> RVV vredsum.vs
%prev = memref.load %out[] : memref<i32>
%final = arith.addi %prev, %red : i32
memref.store %final, %out[] : memref<i32>
```

> **本次修正要点**：
> 1. `AddF` 单位元修正为 **`-0.0`**（IEEE-754 下 `-0.0 + (-0.0) = -0.0`，而 `+0.0` 会破坏负零符号）；
> 2. `detectReduceKind()` 严格校验 combine Op 的操作数恰好引用 block 参数 `(in, init)` 且由 `linalg.yield` 返回；
> 3. 尾块边界不再错误声称“标量尾循环”——明确靠 `vector.transfer_read` 的 `in_bounds=[false]` + `pad=neutral` 交由 `ConvertVectorToSCFPass` 生成安全保护（若要彻底去掉边界分支，见 [9.2 节](../ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md) 的 `tu` tail-undisturbed 原语写法）。

### 完整 C++ 源码（`examples/ch06/CoralReduceToRvvPass.cpp`）

```cpp
// CoralReduceToRvvPass.cpp — Ch06 完整可编译 MLIR C++ Pass：
// 将 1D memref 上的 `linalg.reduce`（sum/min/max/umin/umax/and/or/xor/fadd/fmin/fmax）
// 按目标 RVV VLEN 与 LMUL 切分为：
//   1) 向量寄存器常驻累加主循环（scf.for + vector.transfer_read + 纵向 vector 算术）；
//      尾块不足 VLMAX 时依赖 vector.transfer_read 默认 in_bounds=[false] 与 pad=neutral，
//      由后续 ConvertVectorToSCFPass 生成安全边界保护（零越界读取）；
//      （若需手写 RVV `tu` tail-undisturbed 原语以消除边界分支，见 9.2 节。）
//   2) 循环外唯一 1 次横向归约（vector.reduction -> LLVM -> RVV vred*/vfred*）。
//
// 本次修正：
//   - AddF 单位元改为 IEEE-754 正确的 -0.0（+0.0 与 -0.0 相加会改变符号位）；
//   - detectReduceKind() 严格校验 combine Op 的两个操作数为 block 参数 (in, init)，
//     且 linalg.yield 返回 combine Op 的结果，防止误匹配非归约体；
//   - 补齐 MinSI / MaxUI / MinUI / AndI / OrI / XorI / MinF，对齐 CoralNPU 实际 RVV 指令集；
//   - 修正注释与代码一致（无额外标量尾循环，尾块由 transfer_read padding + VectorToSCF 保护）。
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

enum class CoralRedKind {
  None,
  AddI,
  AddF,
  MinSI,
  MaxSI,
  MinUI,
  MaxUI,
  AndI,
  OrI,
  XorI,
  MinF,
  MaxF,
};

static CoralRedKind detectReduceKind(linalg::ReduceOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return CoralRedKind::None;
  if (op.getDimensions().size() != 1 || op.getDimensions()[0] != 0)
    return CoralRedKind::None;
  Block *body = op.getBody();
  if (!body || body->getNumArguments() != 2 || body->getOperations().size() != 2)
    return CoralRedKind::None;

  Operation &comb = body->front();
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1 || comb.getNumOperands() != 2 ||
      comb.getNumResults() != 1 || yield.getOperand(0) != comb.getResult(0))
    return CoralRedKind::None;

  Value a0 = body->getArgument(0);
  Value a1 = body->getArgument(1);
  Value lhs = comb.getOperand(0);
  Value rhs = comb.getOperand(1);
  // 下面所有归约算子都满足交换律，允许 (in, init) 或 (init, in)。
  if (!((lhs == a0 && rhs == a1) || (lhs == a1 && rhs == a0)))
    return CoralRedKind::None;

  if (isa<arith::AddIOp>(comb))
    return CoralRedKind::AddI;
  if (isa<arith::AddFOp>(comb))
    return CoralRedKind::AddF;
  if (isa<arith::MinSIOp>(comb))
    return CoralRedKind::MinSI;
  if (isa<arith::MaxSIOp>(comb))
    return CoralRedKind::MaxSI;
  if (isa<arith::MinUIOp>(comb))
    return CoralRedKind::MinUI;
  if (isa<arith::MaxUIOp>(comb))
    return CoralRedKind::MaxUI;
  if (isa<arith::AndIOp>(comb))
    return CoralRedKind::AndI;
  if (isa<arith::OrIOp>(comb))
    return CoralRedKind::OrI;
  if (isa<arith::XOrIOp>(comb))
    return CoralRedKind::XorI;
  if (isa<arith::MinimumFOp>(comb))
    return CoralRedKind::MinF;
  if (isa<arith::MaximumFOp>(comb))
    return CoralRedKind::MaxF;
  return CoralRedKind::None;
}

static TypedAttr makeNeutralAttr(OpBuilder &b, Type elemTy, CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
  case CoralRedKind::OrI:
  case CoralRedKind::XorI:
  case CoralRedKind::MaxUI:
    return b.getIntegerAttr(elemTy, 0);
  case CoralRedKind::AddF: {
    // IEEE-754 浮点加法单位元是 -0.0（-0.0 + (-0.0) = -0.0，-0.0 + (+0.0) = +0.0）。
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getZero(fty.getFloatSemantics(),
                                                      /*Negative=*/true));
  }
  case CoralRedKind::MinSI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getSignedMaxValue(bits));
  }
  case CoralRedKind::MaxSI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getSignedMinValue(bits));
  }
  case CoralRedKind::MinUI:
  case CoralRedKind::AndI: {
    unsigned bits = cast<IntegerType>(elemTy).getWidth();
    return b.getIntegerAttr(elemTy, llvm::APInt::getAllOnes(bits));
  }
  case CoralRedKind::MinF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getInf(fty.getFloatSemantics(),
                                                     /*Negative=*/false));
  }
  case CoralRedKind::MaxF: {
    auto fty = cast<FloatType>(elemTy);
    return b.getFloatAttr(fty, llvm::APFloat::getInf(fty.getFloatSemantics(),
                                                     /*Negative=*/true));
  }
  case CoralRedKind::None:
    return {};
  }
  return {};
}

static Value emitCombine(OpBuilder &b, Location loc, CoralRedKind kind,
                         Value lhs, Value rhs) {
  switch (kind) {
  case CoralRedKind::AddI:
    return arith::AddIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AddF:
    return arith::AddFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinSI:
    return arith::MinSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxSI:
    return arith::MaxSIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinUI:
    return arith::MinUIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxUI:
    return arith::MaxUIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::AndI:
    return arith::AndIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::OrI:
    return arith::OrIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::XorI:
    return arith::XOrIOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MinF:
    return arith::MinimumFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::MaxF:
    return arith::MaximumFOp::create(b, loc, lhs, rhs);
  case CoralRedKind::None:
    return {};
  }
  return {};
}

static vector::CombiningKind toVectorCombiningKind(CoralRedKind kind) {
  switch (kind) {
  case CoralRedKind::AddI:
  case CoralRedKind::AddF:
    return vector::CombiningKind::ADD;
  case CoralRedKind::MinSI:
    return vector::CombiningKind::MINSI;
  case CoralRedKind::MaxSI:
    return vector::CombiningKind::MAXSI;
  case CoralRedKind::MinUI:
    return vector::CombiningKind::MINUI;
  case CoralRedKind::MaxUI:
    return vector::CombiningKind::MAXUI;
  case CoralRedKind::AndI:
    return vector::CombiningKind::AND;
  case CoralRedKind::OrI:
    return vector::CombiningKind::OR;
  case CoralRedKind::XorI:
    return vector::CombiningKind::XOR;
  case CoralRedKind::MinF:
    return vector::CombiningKind::MINIMUMF;
  case CoralRedKind::MaxF:
    return vector::CombiningKind::MAXIMUMF;
  case CoralRedKind::None:
    return vector::CombiningKind::ADD;
  }
  return vector::CombiningKind::ADD;
}

struct Lower1DReduceToRvvVector : OpRewritePattern<linalg::ReduceOp> {
  int64_t vlenBits;
  int64_t lmul;

  Lower1DReduceToRvvVector(MLIRContext *ctx, int64_t vlen, int64_t lmulFactor)
      : OpRewritePattern<linalg::ReduceOp>(ctx), vlenBits(vlen), lmul(lmulFactor) {}

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics())
      return failure();
    CoralRedKind kind = detectReduceKind(op);
    if (kind == CoralRedKind::None)
      return failure();

    Value input = op.getInputs()[0];
    Value init = op.getInits()[0];
    auto inTy = dyn_cast<MemRefType>(input.getType());
    auto outTy = dyn_cast<MemRefType>(init.getType());
    if (!inTy || !outTy || inTy.getRank() != 1 || outTy.getRank() != 0)
      return failure();

    Type elemTy = inTy.getElementType();
    if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() == 0)
      return failure();
    int64_t elemBits = elemTy.getIntOrFloatBitWidth();
    int64_t lanes = (vlenBits / elemBits) * lmul;
    if (lanes <= 0)
      return failure();

    Location loc = op.getLoc();
    auto vecTy = VectorType::get({lanes}, elemTy);
    TypedAttr neutralScalarAttr = makeNeutralAttr(rewriter, elemTy, kind);
    Value neutralScalar = arith::ConstantOp::create(rewriter, loc, elemTy, neutralScalarAttr);
    Value initVec = arith::ConstantOp::create(
        rewriter, loc, vecTy, DenseElementsAttr::get(vecTy, neutralScalarAttr));

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value cStep = arith::ConstantIndexOp::create(rewriter, loc, lanes);
    Value dimN = inTy.isDynamicDim(0)
                     ? Value(memref::DimOp::create(rewriter, loc, input, c0))
                     : Value(arith::ConstantIndexOp::create(rewriter, loc, inTy.getDimSize(0)));

    // 1. 向量寄存器常驻主循环：每次吃掉 VLMAX = (VLEN / SEW) * LMUL 个元素，
    //    尾块不足 VLMAX 时保持默认 in_bounds=[false] 并以 neutral 填充，
    //    后续 ConvertVectorToSCFPass 会自动生成安全边界判断，不越界读取。
    auto vecLoop = scf::ForOp::create(
        rewriter, loc, c0, dimN, cStep, ValueRange{initVec},
        [&](OpBuilder &b, Location bodyLoc, Value iv, ValueRange iterArgs) {
          Value chunk = vector::TransferReadOp::create(
              b, bodyLoc, vecTy, input, ValueRange{iv}, neutralScalar);
          Value nextAcc = emitCombine(b, bodyLoc, kind, iterArgs[0], chunk);
          scf::YieldOp::create(b, bodyLoc, nextAcc);
        });

    // 2. 退出循环后仅执行唯一 1 次横向归约（下沉到 RVV vred*.vs / vfred*.vs）。
    Value prevOut = memref::LoadOp::create(rewriter, loc, init);
    Value reduced = vector::ReductionOp::create(
        rewriter, loc, toVectorCombiningKind(kind), vecLoop.getResult(0));
    Value finalVal = emitCombine(rewriter, loc, kind, prevOut, reduced);
    memref::StoreOp::create(rewriter, loc, finalVal, init);

    rewriter.eraseOp(op);
    return success();
  }
};

struct CoralReduceToRvvPass
    : PassWrapper<CoralReduceToRvvPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralReduceToRvvPass)

  explicit CoralReduceToRvvPass(int64_t vlen = 128, int64_t lmulFactor = 2)
      : vlenBits_(vlen), lmul_(lmulFactor) {}

  StringRef getArgument() const final { return "coral-reduce-to-rvv"; }
  StringRef getDescription() const final {
    return "Lower 1D linalg.reduce into VLEN/LMUL-tiled vector-accumulator loops";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<Lower1DReduceToRvvVector>(&getContext(), vlenBits_, lmul_);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }

private:
  int64_t vlenBits_;
  int64_t lmul_;
};

} // namespace

std::unique_ptr<Pass> createCoralReduceToRvvPass(int64_t vlenBits, int64_t lmul) {
  return std::make_unique<CoralReduceToRvvPass>(vlenBits, lmul);
}

} // namespace mlir::coral
```

## 5. 验证

无需安装 QEMU 7.2，直接运行 [6.3 节 `check_rvv_codegen.py`](03-rvv-instructions.md#c-无需-rvv-qemu-的独立编码链接与-c-编译自检推荐)：

```bash
python3 -B docs/codex/triton-coral/examples/ch06/check_rvv_codegen.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}"
```

它一次验证 **18 条 RVV 指令编码**、`collectives.o + entry_stub.o` 无冲突静态链接、两份 C++ MLIR Pass（`-std=c++20 -Wall -Wextra -Werror`）以及无 `unrealized_conversion_cast` 的 MLIR → RV32V 降级。若已安装 QEMU 7.2+，也可运行 `examples/ch06/run.py`（自动传入 `-DCORAL_STANDALONE_FIXTURE`）完成 `VLEN=128/256` 共 22 项检查。

---

## 导航

- 上一节：[6.1 节：按目标 VLEN 和动态 VL 分段向量化](01-vlen-vectorization.md)
- 下一节：[6.3 节：把设备指令证据与硬件支持矩阵纳入累计验收](03-rvv-instructions.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
