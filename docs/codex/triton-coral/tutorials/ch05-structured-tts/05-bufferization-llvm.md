# 5.5 节：完成 Bufferization、资源检查及 LLVM 降低

## 1. 这节课做什么
- **功能目标**：完成 Bufferization、资源检查及 LLVM 降低。
- **支持语法**：`张量内存化与 LLVM 降级`
- **涉及方言**：bufferization / memref -> LLVM
- **所属章节**：第 5 章（CLI 门禁参数：`--stage S4`）
- **实现注意**：临时 buffer 必须在 DTCM 容量内，并能证明释放或复用。降低后的 LLVM IR 要通过目标 verifier。

## 1.5 Bufferization 前置：`StructuredToMemrefPass` 消除全部 6 个 `tts` 操作

在进入 One-Shot Bufferization 之前，[examples/ch05/StructuredToMemref.cpp](../../examples/ch05/StructuredToMemref.cpp)（`createStructuredToMemrefPass()`）负责将 5.1–5.3 产出的全部 6 个 `tts` 操作一次性降级为标准 MLIR 方言：

| 源 `tts` Op | 降级目标（标准 MLIR） | 边界与安全保障 |
| --- | --- | --- |
| `tts.make_tptr` | `memref.reinterpret_cast` | 线性化多维起点偏移 `sum(offsets[d] * strides[d])`，显式保留动态 `sizes`/`strides` |
| `tts.load`（无 mask） | `bufferization.to_tensor` (`restrict=true`) | 零拷贝视图，直接喂给 `linalg.generic` |
| `tts.load`（带 `mask_dims` + `other`） | `tensor.empty` + `linalg.fill(other)` + `memref.subview` + `to_tensor` + `tensor.insert_slice` | 只对 `[0, mask_dims)` 有效矩形发内存读，尾块零越界 |
| `tts.store`（带 `mask_dims`） | `memref.subview` + `tensor.extract_slice` + `bufferization.materialize_in_destination` | 只写有效矩形，保护尾块外哨兵 |
| `tts.gather` / `tts.scatter` | `scf.for` + `scf.if(mask)` + `memref.load` / `memref.store` | 非规则间接索引安全兜底，屏蔽位零访存 |
| `tts.get_structured_state` | 已在 5.3 由 `resolveLoopStructuredState()` 消解 | 若仍残留则在 `applyPartialConversion` 报非法方言错误 |

## 2. 从 Linalg tensor 跑到 MemRef

本节只用锁定 SDK，就能观察 5.4 的输出怎样进入 5.5。直接复用 [5.4 节第 2 节的 `column-bias.mlir`](04-linalg-tensor.md#2-用索引映射表达列广播) 并保存到 `/tmp/coral-ch05/column-bias.mlir`（保存前执行 `mkdir -p /tmp/coral-ch05`，此处不再重复粘贴 IR）。

从 `triton-coral` 根目录执行。一次只运行一组 pass，将中间结果各自保存。

```bash
tools=../coralnpu-compiler/out/llvm-zvt/install/bin
out=/tmp/coral-ch05

"$tools/mlir-opt" "$out/column-bias.mlir" \
  --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' \
  -o "$out/column-bias-bufferized.mlir"
rg 'linalg.generic|memref<' "$out/column-bias-bufferized.mlir"

"$tools/mlir-opt" "$out/column-bias-bufferized.mlir" \
  --convert-linalg-to-loops -o "$out/column-bias-loops.mlir"
rg 'scf.for|memref.load|memref.store' "$out/column-bias-loops.mlir"
```

第一份输出的 `linalg.generic` 还保留二维迭代域，但 `ins` 和 `outs` 已引用 MemRef。第二份输出的两层循环从输入和 bias 读取标量，再写入输出。这个固定连续数组实验使用 identity layout。5.2 的带 stride 输入需要保留真实布局与 offset。 [One-Shot Bufferize](https://mlir.llvm.org/docs/Bufferization/)

## 3. 审查别名与容量

确认生成的 `linalg.generic` 使用 `memref`，并复用可写的输出缓冲。`outs` 给出候选目标。能否原地复用还取决于别名、可写性以及旧 tensor 值是否继续被读。发生读写冲突时，追踪新增的分配和复制，再检查它们的峰值活跃容量是否进入 DTCM 预算。 [One-Shot Bufferize 与拷贝诊断](https://mlir.llvm.org/docs/Bufferization/)

### 先验证预算，再导出 RV32 LLVM IR

在已有转换组件中，Bufferization 之后检查 `memref.alloc/alloca` 和复制产生的暂存。首版可把同时存活的静态临时区放进同一线性 arena，记录每个对齐后的偏移。动态尺寸要先拿到可验证的上界。下面是计算 arena 偏移的等价宿主参考，不能替代真实 pass 的分配和活跃区分析。

```python
def reserve_static_scratch(requests, budget):
    # requests 按分配顺序保存 (byte_count, alignment)。此版按全体同时存活估算。
    cursor = 0
    offsets = []
    for size, alignment in requests:
        if size < 0 or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("invalid scratch size or alignment")
        start = (cursor + alignment - 1) & -alignment
        if start + size > budget:
            raise ValueError("NC_DTCM_CAPACITY")
        offsets.append(start)
        cursor = start + size
    return offsets


assert reserve_static_scratch([(20, 16), (12, 16)], 44) == [0, 32]
try:
    reserve_static_scratch([(20, 16), (12, 16)], 43)
except ValueError as error:
    assert str(error) == "NC_DTCM_CAPACITY"
else:
    raise AssertionError("scratch exceeded capacity")
```

可用预算先扣除 ABI 参数、栈和已分配的静态 DTCM 范围。需要动态内存或出现 copy 时，先落实设备侧分配、生命周期及预算，避免把宿主 `malloc` 和 `memrefCopy` 直接链接进固件。接下来的练习观察 memref 描述符怎样经过标准 pass 变成 LLVM 参数。列广播可复用输出。转置后展平要求连续内存，默认动态布局的结果可能插入 `alloc/copy`。可用 `rg 'memref\.(alloc|copy)'` 定位，再核对 copy 的来源及大小。对于本课明确连续的静态实验，可另试 `--one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map'`。真实的 stride=11/9 视图仍要保留布局。

```bash
tools=../coralnpu-compiler/out/llvm-zvt/install/bin
out=/tmp/coral-ch05
"$tools/mlir-opt" "$out/column-bias-bufferized.mlir" \
  --convert-linalg-to-loops --convert-scf-to-cf \
  --expand-strided-metadata --lower-affine \
  --finalize-memref-to-llvm='index-bitwidth=32' \
  --convert-arith-to-llvm='index-bitwidth=32' \
  --convert-func-to-llvm='index-bitwidth=32' \
  --convert-cf-to-llvm='index-bitwidth=32' \
  --reconcile-unrealized-casts -o "$out/column-bias-llvm.mlir"
"$tools/mlir-translate" --mlir-to-llvmir "$out/column-bias-llvm.mlir" \
  -o "$out/column-bias.ll"
"$tools/opt" -passes=verify -disable-output "$out/column-bias.ll"
"$tools/llc" -mtriple=riscv32 -filetype=obj "$out/column-bias.ll" \
  -o "$out/column-bias.o"
"$tools/llvm-readelf" -h "$out/column-bias.o"
```

预期得到 `ELF32`、`RISC-V` 目标对象。描述符包含分配指针、访问指针、offset、各维 size 与 stride。正式 kernel 入口仍走第 4 章 ABI，先在内部构造描述符或明确建立同样的调用签名。这个实验中的 memref 函数默认采用标准 MLIR 描述符约定。

## 4. 从 Coral ABI 调用 MemRef 计算（桥接 Ch02–Ch04 裸指针入口）

> **跨章 ABI 桥接要点（非常重要）**：
> - **Ch02–Ch04 直接 LLVM 路径**：`entry_codegen.py` 按 Triton 形参顺序把 `args->bindings[i]` 强转为裸指针（`int32_t *`）直接传给 kernel；
> - **Ch05 结构化 Bufferize 路径**：`OneShotBufferize(bufferizeFunctionBoundaries=true)` 会把每个二维 `memref<?x?xi32, strided<[?, 1], offset: ?>>` 参数在 LLVM 降级时**展开为 7 个标量实参**（`allocated, aligned, offset, size0, size1, stride0, stride1`），一维 `memref<?xi32>` 展开为 5 个标量实参。
> - **设备端 ABI v2/v3 帧本身完全不变**！变化只在设备入口 `kernel_entry()` 调用内部计算函数那一层：通过薄 C 包装（或给 `entry_codegen.py` 增加 `memref_layout` 桥接模板）从 `args->bindings[]` 与 `args->scalars[]` 拼出展开描述符，再调内部计算函数：
>
> ```text
> 宿主 / 控制核 (不变的 ABI v2/v3 帧: bindings[] + scalars[])
>   ──▶ kernel_entry(args) [薄 ABI->MemRef 桥接包装，例如 strided_entry.c]
>   ──▶ strided_bias(x_alloc, x_aligned, 0, M, N, SX, 1,  b_alloc, ...,  y_alloc, ...)
> ```

在 kernel 内调用 `strided_bias` 前，从设备帧拆出指针及 `M/N/SX/SY`，构造内部函数的展开描述符。下面是 [完整 strided_entry.c](../../examples/ch05/strided_entry.c) 的调用。入口先检查帧及尺寸。发起方负责验证分配边界和缓冲不相交。

```c
  // 2D 描述符依次是 allocated/aligned 指针、offset、两维 size、两维 stride。
  // Bias 为 1D，只有一个 size 和一个 stride。
  strided_bias(x, x, 0, m, n, sx, 1, bias, bias, 0, n, 1,
               y, y, 0, m, n, sy, 1, m, n, pid);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
```

`allocated` 与 `aligned` 指针在这个连续分配起点相同，子视图的相对偏移由内部 MemRef 计算。公开入口仍接收 v2 帧，`index` 的描述符字段随 LLVM 降低使用 32 位。`5.6` 的 `--qemu` 测试将同一份计算对象与 wrapper 链接到两个 ELF，分别检查 Coral 装载契约和 RV32 回读。

## 5. 用后端产物复核

对 `S4.stride-broadcast.jit` 查看结构化 IR、bufferized IR、LLVM IR 和 ELF。对照输入行步长 11、输出行步长 9 及 padding 的初值，检查 bufferization 前后逻辑视图与写回位置。再用 `S2.inplace.jit` 回归已有原地路径。每个案例同时核对真实数值和 scratch 预算。 [S4 测试入口](06-converge-structured.md)

手写示例中的静态 shape 只用于观察基本行为。生产 lowering 仍需传递运行时布局和读写范围，并在目标 verifier 与镜像装载前发现容量超限。

## 完整的 Coral ABI 到 MemRef 包装

下方代码用于 5.6 的 stride 回读实验。该实验的内部函数是 `strided_bias`，由 5.6 runner 生成，具有与此包装一致的 MemRef 参数和 void 返回类型。用 runner 生成的 RV32 对象链接，即可验证裸机帧、内部描述符与返回数据。文件依赖第 4 章已验证的 `task_abi.h`。

### `strided_entry.c`

```c
#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "expected RV32 addresses");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected Coral ABI v2");

// These are the flattened MemRef-to-LLVM arguments, in descriptor order.
extern void strided_bias(const int32_t *x_alloc, const int32_t *x_data,
                         int32_t x_offset, int32_t x_rows, int32_t x_cols,
                         int32_t x_row_stride, int32_t x_col_stride,
                         const int32_t *b_alloc, const int32_t *b_data,
                         int32_t b_offset, int32_t b_cols, int32_t b_stride,
                         int32_t *y_alloc, int32_t *y_data, int32_t y_offset,
                         int32_t y_rows, int32_t y_cols, int32_t y_row_stride,
                         int32_t y_col_stride, int32_t m, int32_t n, int32_t pid);

void kernel_entry(const void *frame) {
  const NcKernelArgs *args = frame;
  if (args->abi != 2u || args->size != sizeof(*args) || args->core_id != 0u)
    return;

  const uint32_t m = args->scalars[0], n = args->scalars[1];
  const uint32_t sx = args->scalars[2], sy = args->scalars[3];
  const uint32_t pid = args->program_id[0];
  if (!m || !n || sx < n || sy < n || m > INT32_MAX / sx || m > INT32_MAX / sy
      || pid > INT32_MAX / 4u || !args->done
      || ((args->bindings[0] | args->bindings[1] | args->bindings[2] | args->done) & 3u))
    return;

  // The host verifies allocations, disjoint ranges and buffer lifetimes before launch.
  const int32_t *x = (const int32_t *)(uintptr_t)args->bindings[0];
  const int32_t *bias = (const int32_t *)(uintptr_t)args->bindings[1];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[2];
  strided_bias(x, x, 0, m, n, sx, 1, bias, bias, 0, n, 1,
               y, y, 0, m, n, sy, 1, m, n, pid);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
```

## 可选进阶优化：DTCM 约束 Tiling 与静态内存复用（Pass 2 & Pass 3）

本节基础版 `scratch.py` 采用“全体同时存活”线性累加，复杂算子很容易撞 32 KiB DTCM 红线。可在 Bufferization 前后挂接两个可编译 MLIR C++ Pass：
1. **DTCM 预算驱动自动 Tiling（Bufferization 之前）**：[CoralDTCMTilingPass.cpp](../../examples/ch08/passes/CoralDTCMTilingPass.cpp) 按可用 DTCM（24 KiB 安全上限，双缓冲折半）自动切分 `linalg.matmul` / 大 `linalg.generic`——实测 `128×128×64` INT8 Matmul 工作集从 `81,920 B → 2,048 B`（**−97.5%**），严丝合缝装入 DTCM；
2. **基于存活区间的静态 Arena 复用（Bufferization 之后）**：[CoralStaticMemoryPlanner.cpp](../../examples/ch08/passes/CoralStaticMemoryPlanner.cpp) 用 First-Fit 区间着色把互不重叠的 `memref.alloc` 改写为单一静态 `memref.alloca` + `memref.view`——实测 4 阶段 4 KiB 流水缓冲峰值从 `16,384 B → 8,192 B`（**−50.0%**），**`malloc` 调用 `4 → 0`**，RV32 指令 `90 → 63`（**−30.0%**）。

完整实测 IR 与验证命令见 [8.5 节：单核编译器进阶优化总览](../ch08-single-core-coverage/05-single-core-optimizations.md)。

---

## 导航

- 上一节：[5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md)
- 下一节：[5.6 节：接通结构化编译与 core0 验收](06-converge-structured.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

### 关联验证脚本

- Bufferization 与原生 C++ 校验：[examples/ch05/check_native.py](../../examples/ch05/check_native.py) 与 [examples/ch05/check_tts_dialect.py](../../examples/ch05/check_tts_dialect.py)
- 真实端到端 RTL 融合验证：[examples/ch08/test_structured_pipeline_rtl.py](../../examples/ch08/test_structured_pipeline_rtl.py)

### 完整头文件 `StructuredToMemref.h`

对应 [examples/ch05/StructuredToMemref.h](../../examples/ch05/StructuredToMemref.h)：

```cpp
#ifndef CORAL_STRUCTURED_TO_MEMREF_H
#define CORAL_STRUCTURED_TO_MEMREF_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::tts {

/// Lower all 6 TTS dialect ops (make_tptr, load, store, get_structured_state,
/// gather, scatter) into standard MLIR MemRef + Tensor + Linalg + SCF + Bufferization.
std::unique_ptr<Pass> createStructuredToMemrefPass();

} // namespace mlir::tts

#endif // CORAL_STRUCTURED_TO_MEMREF_H
```
