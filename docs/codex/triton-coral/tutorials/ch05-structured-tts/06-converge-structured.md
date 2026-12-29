# 5.6 节：接通结构化编译主线与 core0 验收

## 1. 本节完成什么

将 5.1–5.5 的正式 C++ 组件（`TritonStructured`、`PtrAnalysis`、`TritonToStructuredPass`、`StructuredToMemref`、`StandardPipeline`）串联进 `triton-coral` 默认管线 **`CORAL_PIPELINE=auto`**，并通过 **`coral-rvv-sim` Live RTL** 验证结构化路径相对手写 RVV `direct` 路径的真实加速与零误差。

> **代码整理说明**：本节原版包含大量早期 Python 模板串联代码（`structured.py`、`run.py` 与旧版 `compiler.py` 快照），已全部从正文剥离并折叠在下方归档栏中；正式主线文件清单见 **[examples/ch05/README.md](../../examples/ch05/README.md)**。

## 2. 正式主线：`CORAL_PIPELINE=auto` 自动分派与 Zvt 挂载点

当前 `compiler-1`（`origin/coral-tutorial-v1 @ 579f898286`）主线采用**零噪音预检分派**：

1. **`coral.can_run_structured(mod)`**：在 `triton_coral.cc` 暴露的轻量 C++ 预检函数。对**可结构化 1D 仿射核**（含 31 个 `math.*`、`RemFOp`、移位与无符号除余）自动进入 `structured` 管线；包含 `tt.reduce`、`scf.for`、`tt.dot` 或 `extern_elementwise` 的核无噪回退至 `direct` 路径，功能 100% 不丢失。
2. **`CoralMidEndSliceFusionPass` + `LowerMemRefCopyToLoopsPass`**：位于 `StandardPipeline.cpp`，消除中间 `alloca`/`malloc`/`linalg.fill`/`memref.copy`，将 4-op 链从 `linalg.generic 4 → 1` 直接融合写回目标缓冲，使 LLVM 24 `LoopVectorize` 自动发射高效 RVV 指令。
3. **`CoralBarePtrWrapperPass`**：在 LLVM IR 层自动把 memref 描述符入口包装为扁平 `!llvm.ptr` Coral ABI 入口，彻底取代早期手写 `strided_entry.c`。
4. **预留 Zvt 串联挂载点**：`add_coral_structured_pipeline(..., enable_zvt=False)` 在 `addCoralBufferize(pm)` 后串入 `createLinalgToCoralTilePass()` → `createCoralTileToDeviceCallPass()`，可通过 `CORAL_ENABLE_ZVT=1` 按需开启（见 [7.3 节](../ch07-matrix-zvt/03-zvt-lowering.md)）。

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

## 3. 正式 C++ 编译与 Live RTL 验收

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

## 4. 运行完整参考测试

如需复现教程早期的 7 项结构化 IR / 可选 QEMU 参考回归（独立于正式 `triton-coral` 管线），可展开下方归档说明按需运行；正式 `G4` 验收请以上方第 3 节的 C++ 编译与 Live RTL 测试为准，并与 [第 8.5 节](../ch08-single-core-coverage/05-single-core-optimizations.md) 的优化前后对照表交叉核对。

<details>
<summary>归档：早期 Python 模板串联原型（<code>structured.py</code> / <code>run.py</code> / 旧版 <code>compiler.py</code> 快照）</summary>

在 C++ `TritonToStructuredPass.cpp` 与 `StandardPipeline.cpp` 落地前，本节曾内联展示：
- [structured.py](../../examples/ch05/structured.py)：把 `strided_lowering.py`、`loop_lowering.py`、`transpose_lowering.py` 三个 Python 模板匹配器串起来的临时调度脚本；
- [run.py](../../examples/ch05/run.py) / [check_native.py](../../examples/ch05/check_native.py)：宿主 MLIR 与可选 QEMU 7 项参考回归脚本；
- 早期 `compiler.py` 手工挂接快照（现已由主线 `backend/compiler.py` 的 `CORAL_PIPELINE=auto` + `coral.can_run_structured()` 替代）。

这些文件保留在 `examples/ch05/` 供历史对照，**不参与正式 `triton-coral` 编译**，完整对照见 [examples/ch05/README.md](../../examples/ch05/README.md)。

</details>

---

## 导航

- 上一节：[5.5 节：完成 Bufferization、资源检查及 LLVM 降低](05-bufferization-llvm.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
