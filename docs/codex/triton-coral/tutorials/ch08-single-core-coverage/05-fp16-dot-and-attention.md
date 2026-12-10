# 8.5 节：补齐 FP16 点积与官方矩阵工作负载

## 1. 这节课做什么

先接官方 `03-matrix-multiplication.py` 的 FP16 输入、FP32 累加及输出转换。再扩展普通指针版 Persistent/Grouped GEMM 和 FP16 Attention。第 7 章的 INT8 Zvt 路径继续使用它的类型和 K 分块契约。FP16 需要本身的目标能力与数值证据。

## 2. 接通前端并限制支持组合

[7.1 节](../ch07-matrix-zvt/01-dot-contract.md) 已经在 `backend/compiler.py` 的 `CoralOptions` 中补齐了 `tl.dot` 所需的 6 个前端字段并注册了 `coral_min_dot_size`。本节只需在同一个 `coral_min_dot_size` 中追加 `tl.float16` 的两行分支（保留原有 INT8 返回 `(16, 16, 32)`）：

```python
def coral_min_dot_size(lhs, rhs):
    if lhs.scalar == tl.int8 and rhs.scalar == tl.int8:
        return (16, 16, 32)
    if lhs.scalar == tl.float16 and rhs.scalar == tl.float16:
        return (16, 16, 16)
    raise ValueError("NC_UNSUPPORTED_DTYPE")
```

这两个下界用于生成合法 TTIR；后端转换还要验证实际 `tt.dot` 的 tile、输入类型、FP32 累加、输出和精度选项。

仅修改 Python 后，从 Triton 根目录直接检查 Coral 前端，看到 `tt.dot`、FP16 输入和 FP32 累加以后再做 LLVM 降级。

```bash
guide="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}"
TRITON_BACKENDS_IN_TREE=1 PYTHONPATH="$guide" .venv/bin/python -B - <<'PY'
from dataclasses import replace
from pathlib import Path
from tutorial_gallery import PROBES, frontend_probe

case = replace(PROBES["matmul.fp16"], frontend="coral")
text = frontend_probe(Path("python/tutorials").resolve(), case)
print(next(line for line in text.splitlines() if " = tt.dot " in line))
PY
```

## 3. 建立 FP16 软件基线

[PortableWorkloadLeaves.c](../../examples/ch08/PortableWorkloadLeaves.c) 给出 `coral_half_to_float` 和 `coral_dot_f16_f32`，可作为 RV32 设备叶函数。结合第 5 章的 tile 和布局，传入裁剪后的 M/N/K 及三组 stride。外层初始化 C，下一段 K 从当前 C 值继续累加。最后再按源程序做激活和舍入写回 FP16。

```c
float acc = c[row * sc + col];
for (uint32_t step = 0; step < k; ++step)
  acc += coral_half_to_float(a[row * sa + step]) *
         coral_half_to_float(b[step * sb + col]);
c[row * sc + col] = acc;
```

设备版先验证地址与 scratch 上界。采用 Zvt FP16 实现时，用相同输入对照软件基线，独立验证该 FP16 配置的指令和结果。

### 选择可静态链接的 FP16 叶函数

7.1 的 [DotToLinalg.cpp](../../examples/ch07/DotToLinalg.cpp) 已支持首个 FP16 转换范围（`16×16×16`、两个 `f16` 输入与 `f32` 累加），7.2 的统一两阶段降级 [LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp) 也已将它经 `coral.tile_mma` 降成标准 MemRef 调用 `@coral_accumulate_f16`（生成 `_mlir_ciface_coral_accumulate_f16`）。只需把 [HalfMatmul.c](../../examples/ch08/HalfMatmul.c) 放入 `backend/runtime/` 并与 `PortableWorkloadLeaves.c` 一起挂入 `compiler.py` 的 `_RUNTIME_EXTRA_SRCS`，即可直接静态链接进设备 ELF。wrapper 以 `uint16_t` 读取 binary16 位模式，算术只使用 f32，因而这一条路径不需要额外 FP16 指令或以 `fpext half` 调用未链接的 helper。

先用 [7.4](../ch07-matrix-zvt/04-single-core-matrix.md) 运行真实 RV32 静态链接，再用本章参考覆盖特殊位模式和 K 尾部。第一个正式设备用例用 `BM=BN=BK=16`，其它 tile 或 attention 的累加与流水规则另行扩展。

## 4. 按工作负载扩展

| 顺序 | 实现和测试 |
| --- | --- |
| FP16 Matmul | 保留 `tt.dot → Linalg/tile` 的精度和布局；测 M/N/K 尾块、K 分段、leaky-ReLU 和输出 padding。 |
| Persistent / Grouped GEMM | 用逻辑 Grid 枚举 tile，验证每个合法 tile 只写一次；指针表要核对设备位宽、leading dimension 和地址范围。 |
| FP16 Attention | 先关闭 warp specialization 与 FP8。普通指针构造 descriptor，保留 shape/stride/padding。测 causal、非 causal、多 head、K/V 尾部、在线归一化，再验收完整反向。 |
| 厂商专用和低精度分支 | FP8、`dot_scaled`、Gluon layout、TMA、GDC 单独登记能力与诊断。 |

复用 [8.4 构建脚本](04-softmax-dropout-layernorm.md#3-编译与测试)。矩阵部分检查 10 种 binary16 位模式和 `16×16×32`、`17×19×35` 两组分段点积。继续跑 [官方 Gallery](02-single-core-acceptance.md#运行新增的官方源码测试) 的 TTIR 和 CPU 参考。正式 Coral 设备以对应的 AOT/JIT、ELF、读回和资源跟踪验收。第 10 章再验证这些已经通过的 kernel 经外存搬运后结果一致。

### 实战拼装：FP16 Dot + `libcoral_math.a` 在线 Softmax 与 8 KiB ITCM 实测

在单核上实现简化版 FlashAttention（`Q @ K^T` → 在线 Softmax `max / expf / sum / div` → `P @ V`）时，FP16 矩阵叶函数（`HalfMatmul.c` + `PortableWorkloadLeaves.c`）与 freestanding 数学归档（`libcoral_math.a` + `ld.lld --gc-sections`）共享同一套静态链接框架。运行零依赖验证脚本 [examples/ch08/check_coral_libm.py](../../examples/ch08/check_coral_libm.py) 可同时验证：
1. `coral_libm.c`（13 个 freestanding 函数，含 `expf`/`exp2f`/`logf`/`log2f`/`tanhf`/`erff`/`sinf`/`cosf`/`asinf`/`floorf`/`ceilf`/`sqrtf`/`__coral_rsqrt_f32`）按 `-ffunction-sections` 打成 `libcoral_math.a` 后，与 `ld.lld --gc-sections` 配合在 8 KiB ITCM 内的实际 `.text` 字节占用；
2. `abi_v4_table.h` 经 RV32 `clang -Wall -Wextra -Werror` 静态断言零告警通过；
3. 在 `qemu-riscv32` 上**真实执行 RV32F ELF**，逐项核对全部 13 个数学函数及 Fused Softmax、GELU、LayerNorm、RoPE 共 27 组浮点结果。

```bash
python3 -B docs/codex/triton-coral/examples/ch08/check_coral_libm.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}" \
  --qemu /usr/bin/qemu-riscv32
```

实测预期输出：

```text
PASS ch08 libcoral_math.a + ABI v4: ITCM --gc-sections (softmax=512B, gelu=768B, rope=768B, layernorm=256B <= 8192B); QEMU-RV32 LIVE 27 checks PASS (max_abs_err=4.63e-05)
```

> **提示**：2.5 节的裸机 `link.ld` 已包含 `KEEP(*(.text.start))`，在 `make_elf()` 中对唯一裸机 ELF 开启 `--gc-sections` 即可自动裁剪未调用的数学函数，保证 8 KiB ITCM 充裕，无需任何额外链接脚本。

## 完整的 FP16 矩阵调用包装

将文件加入第 7 章的设备 runtime，并和 [8.4](04-softmax-dropout-layernorm.md) 的叶函数一起链接。先验证定形 dot 在 core0 的累加和写回，再扩展 attention 的 mask、归一化和尾块。

### `HalfMatmul.c`

```c
#include "../ch07/MatrixDescriptor.h"

void coral_dot_f16_f32(const uint16_t *a, const uint16_t *b, float *c,
                       uint32_t m, uint32_t n, uint32_t k,
                       uint32_t sa, uint32_t sb, uint32_t sc);

// Selection checks static layouts and types. Read f16 storage as raw bits.
// Only f32 values reach arithmetic, so no target f16 instructions are required.
void _mlir_ciface_coral_accumulate_f16(const MatrixDescriptor *a_desc,
                                     const MatrixDescriptor *b_desc,
                                     const MatrixDescriptor *c_desc) {
  const uint16_t *a = (const uint16_t *)a_desc->aligned + a_desc->offset;
  const uint16_t *b = (const uint16_t *)b_desc->aligned + b_desc->offset;
  float *c = (float *)c_desc->aligned + c_desc->offset;
  coral_dot_f16_f32(a, b, c, 16, 16, 16, 16, 16, 16);
}
```

完成单核全部算子与官方工作负载后，进入单核编译器进阶优化总收口（8 大 MLIR 优化 Pass 与零 `entry.c` IR 级入口内联）：[8.6 节：单核编译器进阶优化总览与 IR 级入口内联](06-single-core-optimizations.md)。

---

## 导航

- 上一节：[8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](04-softmax-dropout-layernorm.md)
- 下一节：[8.6 节：单核编译器进阶优化总览与 IR 级入口内联](06-single-core-optimizations.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
