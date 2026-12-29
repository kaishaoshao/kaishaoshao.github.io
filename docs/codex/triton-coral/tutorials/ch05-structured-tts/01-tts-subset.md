# 5.1 节：实现完整 6-Op `tts` 结构化方言（对标 triton-shared）

## 1. 这节课做什么

只移植单个占位操作 `tts.get_structured_state` 无法表达完整的结构化访存与非规则索引回退。本节直接在 Coral 后端落地**完整 6-Op `tts`（`TritonStructured`）结构化方言**（与 Microsoft `triton-shared` / Triton Ascend 架构对齐，且完全适配锁定 LLVM 24，无需外网拉取旧提交），打通整条结构化编译主线：

```text
TTIR (tt.make_range / tt.splat / tt.addptr / tt.load / tt.store / scf.for)
  │
  ▼  5.2 PtrAnalysis + MaskAnalysis (examples/ch05/PtrAnalysis.{h,cpp})
  │     ├─ 规则仿射指针  -> tts.make_tptr + tts.load / tts.store (带 per-dim mask_dims + other)
  │     ├─ 循环携带指针  -> scf.for iter_args + tts.get_structured_state
  │     └─ 非规则间接索引 -> tts.gather / tts.scatter (零越界回退)
  │
  ▼  5.5 StructuredToMemrefPass (examples/ch05/StructuredToMemref.{h,cpp})
  │     -> memref.reinterpret_cast / memref.subview / linalg.fill / bufferization.to_tensor / scf.for
  │
  ▼  5.5 One-Shot Bufferization + StandardPipeline -> RV32 LLVM IR (或接第 6/7 章 RVV/Zvt)
```

### 完整 6-Op `tts` 方言清单

| Op 名称 | C++ 类 | 核心语义与用途 |
| --- | --- | --- |
| `tts.make_tptr` | `MakeTensorPtrOp` | 用 `base` + 静态/动态 `sizes` / `strides` / `offsets` / `shape` / `order` 构造多维结构化张量指针视图（对应 `tt.addptr` 指针分析结果与 `tt.make_tensor_ptr`）。 |
| `tts.load` | `LoadOp` | 从 `tts.make_tptr` 视图按每维有效长度 `mask_dims` 安全加载张量，超出边界的元素以标量 `other` 填充（不触碰越界内存）。 |
| `tts.store` | `StoreOp` | 按每维有效长度 `mask_dims` 将张量精准写回 `tts.make_tptr` 视图（不破坏尾块外哨兵）。 |
| `tts.get_structured_state` | `GetStructuredStateOp` | 在 `scf.for` / `scf.while` 循环边界传递结构化指针及其动态 `offsets`/`strides`（`AttrSizedResultSegments`），供 5.3 步进改写。 |
| `tts.gather` | `GatherOp` | 当 `PtrAnalysis` 判定某维为非规则间接索引（如 Embedding、`X[idx[i]]`、MoE 路由）时，作为显式偏移张量加载兜底。 |
| `tts.scatter` | `ScatterOp` | 非规则间接索引写回兜底（对应 `tl.store(Y + idx_tensor, val, mask=...)`）。 |

## 2. 完整源码与文件映射

教程仓库已经提供针对锁定 LLVM 24（已移除旧版 `usePropertiesForAttributes`）完整编译通过的 TableGen 与 C++ 源码，在你的 `triton-coral` 仓库中直接按如下路径放入即可：

| 教程参考文件 | `triton-coral` 目标路径 | 职责 |
| --- | --- | --- |
| [TritonStructured.td](../../examples/ch05/TritonStructured.td) | `third_party/coral/include/Dialect/TritonStructured/TritonStructured.td` | 6 个 `tts` Op 完整 TableGen 定义（含 `AttrSizedOperandSegments` / `AttrSizedResultSegments` 与 `hasVerifier = 1`） |
| [TritonStructured.h](../../examples/ch05/TritonStructured.h) | `third_party/coral/include/Dialect/TritonStructured/TritonStructured.h` | 方言与 Op C++ 声明头文件 |
| [TritonStructured.cpp](../../examples/ch05/TritonStructured.cpp) | `third_party/coral/lib/Dialect/TritonStructured/TritonStructured.cpp` | 方言初始化 + 全部 6 个 Op 的静态类型/维度/mask/other Verifier |
| [PtrAnalysis.h](../../examples/ch05/PtrAnalysis.h) · [PtrAnalysis.cpp](../../examples/ch05/PtrAnalysis.cpp) | `third_party/coral/include/Analysis/PtrAnalysis.h` · `third_party/coral/lib/Analysis/PtrAnalysis.cpp` | 5.2 节 `PtrState`（仿射指针分析）与 `MaskState`（前缀掩码分析） |
| [StructuredToMemref.h](../../examples/ch05/StructuredToMemref.h) · [StructuredToMemref.cpp](../../examples/ch05/StructuredToMemref.cpp) | `third_party/coral/include/Conversion/StructuredToMemref/StructuredToMemref.h` · `third_party/coral/lib/Conversion/StructuredToMemref/StructuredToMemref.cpp` | 5.5 节将全部 6 个 `tts` Op 降级为标准 MemRef / Linalg / SCF / Bufferization |

## 3. 注册完整 `tts` 方言（CMake 与 Python 绑定）

### A. TableGen 核心声明节选（完整 6 Op 见 [TritonStructured.td](../../examples/ch05/TritonStructured.td)）

```tablegen
def TritonStructured_Dialect : Dialect {
  let name = "tts";
  let cppNamespace = "::mlir::tts";
}

def TTS_MakeTensorPtrOp : TTS_Op<"make_tptr", [Pure, AttrSizedOperandSegments]> {
  let arguments = (ins AnyMemRef:$base, Variadic<Index>:$sizes,
    Variadic<Index>:$strides, Variadic<Index>:$offsets, Variadic<Index>:$shape,
    DenseI64ArrayAttr:$static_sizes, DenseI64ArrayAttr:$static_strides,
    DenseI64ArrayAttr:$static_offsets, DenseI32ArrayAttr:$order);
  let results = (outs AnyMemRef:$result);
  let hasVerifier = 1;
}

def TTS_LoadOp : TTS_Op<"load", [MemoryEffects<[MemRead]>, AttrSizedOperandSegments]> {
  let arguments = (ins AnyMemRef:$ptr, Variadic<Index>:$mask_dims,
    DenseI64ArrayAttr:$static_mask_dims, Optional<AnyType>:$other);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
// 另含 TTS_StoreOp / TTS_GetStructuredStateOp / TTS_GatherOp / TTS_ScatterOp，全部带 Verifier。
```

### B. 完整头文件 `TritonStructured.h`

在 `third_party/coral/include/Dialect/TritonStructured/TritonStructured.h` 写入完整声明头文件（完整源码同步见 [TritonStructured.h](../../examples/ch05/TritonStructured.h)）：

```cpp
#ifndef CORAL_TRITON_STRUCTURED_H
#define CORAL_TRITON_STRUCTURED_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "TritonStructuredDialect.h.inc"
#define GET_OP_CLASSES
#include "TritonStructuredOps.h.inc"

#endif // CORAL_TRITON_STRUCTURED_H
```

- **前 6 个 MLIR 头文件**：TableGen 生成的 `.h.inc` 会直接引用 `Dialect`、`OpDefinition`、`BytecodeOpInterface`、`SideEffectInterfaces`（`MemoryEffects<[MemRead/MemWrite]>`）以及 `BuiltinAttributes` / `BuiltinTypes`；
- **`TritonStructuredDialect.h.inc`**：由 `mlir-tblgen -gen-dialect-decls -dialect=tts` 生成，声明 `mlir::tts::TritonStructuredDialect`；
- **`#define GET_OP_CLASSES` + `TritonStructuredOps.h.inc`**：由 `-gen-op-decls` 生成，声明 6 个 `tts` Op 类；
- **目录约定**：头文件与 `.td` 必须放在 `third_party/coral/include/Dialect/TritonStructured/`（**无 `IR/` 子目录**，也不要放在 `include/TritonCoralToLLVM/` 下），确保 CMake 生成的 `.h.inc` 能与 `#include "TritonStructured.h"` 正确对应。

### C. `TritonStructured.cpp` 注册骨架

在 `third_party/coral/lib/Dialect/TritonStructured/TritonStructured.cpp` 引入头文件和 TableGen 生成实现（完整 6 个 Op Verifier 见 [TritonStructured.cpp](../../examples/ch05/TritonStructured.cpp)）：

```cpp
#include "TritonStructured.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::tts;

#include "TritonStructuredDialect.cpp.inc"

void TritonStructuredDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TritonStructuredOps.cpp.inc"
      >();
}
// 后续紧接 verifyDynamicCount() 与 6 个 Op 的 ::verify() 实现（见 examples/ch05/TritonStructured.cpp）
```

### D. 在 `third_party/coral/CMakeLists.txt` 与 `triton_coral.cc` 注册方言

在 `third_party/coral/include/Dialect/TritonStructured/CMakeLists.txt` 写入标准 MLIR TableGen 规则：

```cmake
set(LLVM_TARGET_DEFINITIONS TritonStructured.td)
mlir_tablegen(TritonStructuredDialect.h.inc -gen-dialect-decls -dialect=tts)
mlir_tablegen(TritonStructuredDialect.cpp.inc -gen-dialect-defs -dialect=tts)
mlir_tablegen(TritonStructuredOps.h.inc -gen-op-decls -dialect=tts)
mlir_tablegen(TritonStructuredOps.cpp.inc -gen-op-defs -dialect=tts)
add_public_tablegen_target(TritonStructuredIncGen)
```

在 `third_party/coral/lib/Dialect/TritonStructured/CMakeLists.txt` 编译静态库 `TritonStructuredIR`（**LLVM 24 必须加 `-fno-rtti -fno-exceptions`**，否则加载 `libtriton.so` 时会报 `_ZTIN4mlir7DialectE` 未定义符号）：

```cmake
add_library(TritonStructuredIR STATIC
  TritonStructured.cpp
)
add_dependencies(TritonStructuredIR TritonStructuredIncGen)
target_compile_options(TritonStructuredIR PRIVATE -fno-rtti -fno-exceptions)
target_include_directories(TritonStructuredIR PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../../include/Dialect/TritonStructured
  ${CMAKE_CURRENT_BINARY_DIR}/../../../../include/Dialect/TritonStructured
)
target_link_libraries(TritonStructuredIR PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRBytecodeOpInterface
)
```

在 `third_party/coral/CMakeLists.txt` 的 `if(TRITON_BUILD_PYTHON_MODULE)` 中注册子目录并把 `TritonStructuredIR` 链接进 `TritonCoral`，再在 `triton_coral.cc` 暴露加载入口：

```cpp
#include "Dialect/TritonStructured/TritonStructured.h"

m.def("load_structured_dialects", [](mlir::MLIRContext &context) {
  context.loadDialect<mlir::tts::TritonStructuredDialect>();
});
```

在 `third_party/coral/backend/compiler.py` 的 `CoralBackend.load_dialects()` 中调用：

```python
  def load_dialects(self, context):
    coral.load_structured_dialects(context)
```

## 4. 在转换流水线里放在哪里

1. **前端 TTIR → `tts`（5.2–5.3 节）**：`PtrAnalysis` 从 `tt.load`/`tt.store` 逆向追踪 `tt.addptr`、`tt.splat`、`tt.make_range`、`tt.expand_dims`、`tt.broadcast`、`scf.for` 循环迭代指针，构造 `tts.make_tptr` + `tts.load`/`tts.store`；遇到非仿射间接索引（如 `X[idx[i]]`）则保留为 `tts.gather`/`tts.scatter`；循环回边通过 `tts.get_structured_state` 交接并随后由 `resolveLoopStructuredState()` 消解。
2. **`tts` → 标准 MemRef / Tensor / Linalg（5.4–5.5 节）**：`StructuredToMemrefPass` 在进入 One-Shot Bufferization 前将全部 6 个 `tts` Op 消除，产出标准 `memref.reinterpret_cast` / `memref.subview` / `linalg.fill` / `bufferization.to_tensor` / `materialize_in_destination` 以及 `scf.for + scf.if`（gather/scatter）。
3. **验证不变量**：任何合法模块在进入 Bufferization 之前，模块中**不再残留任何 `tts.*` 操作**。

## 5. 测试与验证

### A. 零依赖 LLVM 24 编译与 TableGen 严格验证（`-Wall -Wextra -Werror`）

直接运行 [examples/ch05/check_tts_dialect.py](../../examples/ch05/check_tts_dialect.py)，验证完整 6-Op `TritonStructured.td`（TableGen）与 `TritonStructured.cpp`、`PtrAnalysis.cpp`、`StructuredToMemref.cpp`、`StructuredBuilders.cpp`、`StandardPipeline.cpp` 全部 5 个 C++ 源文件零警告编过：

```bash
python3 -B docs/codex/triton-coral/examples/ch05/check_tts_dialect.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}"
```

实测预期输出：

```text
PASS ch05 full 6-Op TTS dialect + PtrAnalysis + StructuredToMemref (-Werror): TritonStructured.cpp=..., PtrAnalysis.cpp=..., StructuredToMemref.cpp=..., StructuredBuilders.cpp=..., StandardPipeline.cpp=...
```

### B. 在 `triton-coral` 中加载方言并检查 S4 TTIR 输入

```bash
cmake --build build/coral-llvm24 --target triton -j12
.venv/bin/python - <<'PY'
from triton._C.libtriton import coral, ir

context = ir.context()
ir.load_dialects(context)
coral.load_structured_dialects(context)
print("loaded full 6-Op Coral TTS dialect")
PY

"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 \
  --case S4.stride-broadcast --case S4.loop.r3 \
  --output "$CORAL_TEST_OUT/s4-structured-inputs"
```

接下来进入 [5.2 二维指针分析（`PtrAnalysis` 与 `MaskAnalysis`）](02-stride-layout.md)。

---

## 导航

- 上一节：[4.4 节：用标准 JIT 验收单核基础能力](../ch04-jit-runtime/04-jit-acceptance.md)
- 下一节：[5.2 节：分析二维指针的基址、偏移、步长和有效范围](02-stride-layout.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
