# 5.5 节：Bufferization、LLVM 降低与结构化主线收口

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

## 4. 正式主线收口：`CORAL_PIPELINE=auto` 自动分派与 Zvt 挂载点

当前 `compiler-1`（`origin/coral-tutorial-v1 @ 579f898286`）已将 5.1–5.5 全部正式 C++ 组件编入 `libtriton.so`，并默认启用 **`CORAL_PIPELINE=auto`** 零噪音预检分派：

1. **`coral.can_run_structured(mod)`**：在 `triton_coral.cc` 暴露的轻量 C++ 预检函数。对**可结构化 1D 仿射核**（含 31 个 `math.*`、`RemFOp`、移位与无符号除余）自动走 `structured` 管线；包含 `tt.reduce`、`scf.for`、`tt.dot` 或 `extern_elementwise` 的核无噪回退至 `direct` 路径，功能 100% 不丢失。
2. **`CoralMidEndSliceFusionPass` + `LowerMemRefCopyToLoopsPass`**（位于 `third_party/coral/lib/Conversion/StructuredToMemref/StandardPipeline.cpp`）：消除中间 `alloca`/`malloc`/`linalg.fill`/`memref.copy`，将 4-op 链从 `linalg.generic 4 → 1` 直接融合写回目标缓冲，使 LLVM 24 `LoopVectorize` 自动发射高效 RVV 指令。
3. **`CoralBarePtrWrapperPass`**：在 LLVM IR 层自动将 memref 描述符入口包装为扁平 `!llvm.ptr` Coral ABI 入口，彻底取代早期手写 `strided_entry.c`。
4. **预留 Zvt 串联挂载点**：`add_coral_structured_pipeline(..., enable_zvt=False)` 在 `addCoralBufferize(pm)` 之后串入 `createLinalgToCoralTilePass()` → `createCoralTileToDeviceCallPass()`；可通过 `CORAL_ENABLE_ZVT=1` 按需开启（详见 [7.3 节](../ch07-matrix-zvt/03-zvt-lowering.md)）。

### 完整头文件 `StructuredToMemref.h`

> **目标路径**：`third_party/coral/include/Conversion/StructuredToMemref/StructuredToMemref.h`（配套实现放 `third_party/coral/lib/Conversion/StructuredToMemref/StructuredToMemref.cpp` 与 `StandardPipeline.cpp`；同步自 [examples/ch05/StructuredToMemref.h](../../examples/ch05/StructuredToMemref.h)）。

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

### 完整头文件 `TritonToStructured.h`

> **目标路径**：`third_party/coral/include/Conversion/TritonToStructured/TritonToStructured.h`（配套实现放 `third_party/coral/lib/Conversion/TritonToStructured/TritonToStructuredPass.cpp`；同步自 [examples/ch05/TritonToStructured.h](../../examples/ch05/TritonToStructured.h)）。

对应 [examples/ch05/TritonToStructured.h](../../examples/ch05/TritonToStructured.h)（`createTritonToStructuredPass` 与 `canRunStructuredPipeline` 预检声明）：

```cpp
#ifndef CORAL_TRITON_TO_STRUCTURED_H
#define CORAL_TRITON_TO_STRUCTURED_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::tts {

/// Convert real 1D Triton TTIR kernels (tt.func, tt.make_range, tt.splat,
/// tt.addptr, tt.load, tt.store, arith/math elementwise ops) into standard
/// func.func + tts.{make_tptr,load,store} + linalg.generic + tensor ops so
/// CoralOpt (Fusion / DTCMTiling / LoopInterchange / StaticMemoryPlanner /
/// SoftwarePipelining) and StandardPipeline lower them end-to-end to RV32V.
std::unique_ptr<Pass> createTritonToStructuredPass();

/// Wrap post-LLVM memref-descriptor kernel funcs with flat !llvm.ptr Coral entry ABI
/// (matches backend/runtime/entry.c.in with alwaysinline zero descriptor overhead).
std::unique_ptr<Pass> createCoralBarePtrWrapperPass();

/// Fast zero-overhead predicate: returns true iff every op inside module
/// is cleanly supported by the optimized 1D structured pipeline.
bool canRunStructuredPipeline(mlir::ModuleOp module);

} // namespace mlir::tts

#endif // CORAL_TRITON_TO_STRUCTURED_H
```

## 5. 运行完整参考测试与 Live RTL 验收

### A. 本地 LLVM 24 严格编译校验（`-Wall -Wextra -Werror`）

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch05/check_tts_dialect.py \
  --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install"
```

### B. 真实 `@triton.jit` Live `coral-rvv-sim` RTL 对比实测（`579f898286`）

```bash
.venv/bin/python3 -B third_party/coral/unittest/L08/test_structured_pipeline_rtl.py
.venv/bin/python3 -B third_party/coral/unittest/L08/test_coral_opt_and_dialects_e2e.py
```

| 真实 `@triton.jit` 算子 | `direct`（手写 RVV） | **`structured`（开 SliceFusion）** | **加速比 / 关键指标** |
| :--- | :---: | :---: | :---: |
| **`vec_add_s`**（`N=37, BLOCK=64`） | `448c / 315i / 5536 B` | **`209c / 119i / 5792 B`** | **`2.14×`**, `err=0.0e+00` |
| **`vec_add_s`**（`N=100, BLOCK=128`） | `819c / 587i / 5536 B` | **`365c / 215i / 5792 B`** | **`2.24×`**, `err=0.0e+00` |
| **`fused_chain_s`**（`N=100, BLOCK=128`） | `1476c / 852i / 5796 B` | **`618c / 294i / 5796 B`** | **`2.39×`**, `linalg.generic 4 → 1` |

`test_coral_opt_and_dialects_e2e.py` 同步 **6/6 PASS**（`CORAL_ENABLE_OPT=1 + CORAL_ENABLE_RVV=1` Live RTL: `cycles=174, insns=108, err=0.0e+00`）。

<details>
<summary>归档：早期 Python/C 模板原型（<code>strided_entry.c</code> / <code>structured.py</code> / <code>run.py</code>）</summary>

早期演示中，[strided_entry.c](../../examples/ch05/strided_entry.c) 用于桥接手写模板 `strided-bias.mlir`，[structured.py](../../examples/ch05/structured.py) 与 [run.py](../../examples/ch05/run.py) 用于串联 Python 模板匹配器跑 7 项参考回归（含可选 QEMU）。正式 `triton-coral` 主线已完全由上述 C++ Pass + `CoralBarePtrWrapperPass` + `unittest/L08/test_structured_pipeline_rtl.py` 替代，完整归档列表见 [examples/ch05/README.md](../../examples/ch05/README.md)。

</details>

## 可选进阶优化：DTCM 约束 Tiling 与静态内存复用（Pass 2 & Pass 3）

本节基础版 `scratch.py` 采用“全体同时存活”线性累加，复杂算子很容易撞 32 KiB DTCM 红线。可在 Bufferization 前后挂接两个可编译 MLIR C++ Pass：
1. **DTCM 预算驱动自动 Tiling（Bufferization 之前）**：[CoralDTCMTilingPass.cpp](../../examples/ch08/passes/CoralDTCMTilingPass.cpp) 按可用 DTCM（24 KiB 安全上限，双缓冲折半）自动切分 `linalg.matmul` / 大 `linalg.generic`——实测 `128×128×64` INT8 Matmul 工作集从 `81,920 B → 2,048 B`（**−97.5%**），严丝合缝装入 DTCM；
2. **基于存活区间的静态 Arena 复用（Bufferization 之后）**：[CoralStaticMemoryPlanner.cpp](../../examples/ch08/passes/CoralStaticMemoryPlanner.cpp) 用 First-Fit 区间着色把互不重叠的 `memref.alloc` 改写为单一静态 `memref.alloca` + `memref.view`——实测 4 阶段 4 KiB 流水缓冲峰值从 `16,384 B → 8,192 B`（**−50.0%**），**`malloc` 调用 `4 → 0`**，RV32 指令 `90 → 63`（**−30.0%**）。

完整实测 IR 与验证命令见 [8.5 节：单核编译器进阶优化总览](../ch08-single-core-coverage/05-single-core-optimizations.md)。

### 关联验证脚本

- 本地 LLVM 24 与原生 C++ 校验：[examples/ch05/check_tts_dialect.py](../../examples/ch05/check_tts_dialect.py)
- 真实端到端 RTL 融合验证：[examples/ch08/test_structured_pipeline_rtl.py](../../examples/ch08/test_structured_pipeline_rtl.py) 与 [examples/ch08/test_coral_opt_and_dialects_e2e.py](../../examples/ch08/test_coral_opt_and_dialects_e2e.py)

---

## 导航

- 上一节：[5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
