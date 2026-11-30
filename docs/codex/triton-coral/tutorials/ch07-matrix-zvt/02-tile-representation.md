# 7.2 节：实现 `coral` 目标计算方言与可验证的 `coral.tile_mma`

## 1. 这节课做什么

任务 `S8-02` 在 `triton-coral/third_party/coral/` 中真正落下一个**自定义 MLIR 计算方言 `coral`**，通过 **`coral.tile_mma`** 在 One-Shot Bufferize 之后、LLVM 降级之前显式承接合法矩阵乘：

```text
TTIR: tt.dot %a, %b, %c
  ──▶ [DotToLinalg.cpp]          linalg.matmul ins(%a, %b) outs(%c)（张量值语义）
  ──▶ [One-Shot Bufferize]       linalg.matmul ins(%a_m, %b_m) outs(%c_m)（memref 缓冲语义）
  ──▶ [LowerCoralTile.cpp 阶段 1] coral.tile_mma %a_m, %b_m, %c_m {lhs_signed = true, rhs_signed = true}
                                  ▲ 在这一层执行 CoralDialect Verifier，校验形状/符号/别名/副作用！
  ──▶ [LowerCoralTile.cpp 阶段 2] func.call @coral_zvt_accumulate_i8(%a_m, %b_m, %c_m)（或未来直降内联 Zvt intrinsic）
```

完整且已通过锁定 LLVM 24 `mlir-tblgen` + `clang++` 编译验证的源码位于：
- [examples/ch07/Coral.td](../../examples/ch07/Coral.td)、[Coral.h](../../examples/ch07/Coral.h)、[Coral.cpp](../../examples/ch07/Coral.cpp)：`coral` 方言与 `coral.tile_mma` Verifier；
- [examples/ch07/LowerCoralTile.h](../../examples/ch07/LowerCoralTile.h)、[LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp)：`linalg.matmul → coral.tile_mma → 设备微内核调用` 两阶段降级；
- [examples/ch07/DotToLinalg.cpp](../../examples/ch07/DotToLinalg.cpp)：前置 `tt.dot → linalg.matmul` 转换；
- [examples/ch07/check_coral_dialect.py](../../examples/ch07/check_coral_dialect.py)：一键执行 TableGen 生成与 C++ 编译校验。

> **单轨收口说明**：`LowerCoralTile.cpp` 已经同时覆盖本章 INT8 `coral_zvt_accumulate_i8` 与 [8.5 节](../ch08-single-core-coverage/05-fp16-dot-and-attention.md) FP16 `coral_accumulate_f16` 两条路径，正式后端统一走 `linalg.matmul -> coral.tile_mma -> func.call`；旧的跳过方言直降原型 [SelectDeviceMatmul.cpp](../../examples/ch07/SelectDeviceMatmul.cpp) 仅作对照参考保留，不再混用双轨实现。

## 2. 从零定义 `coral` 方言（附逐行注释）

将下列文件放入 `third_party/coral/include/Dialect/Coral/` 与 `third_party/coral/lib/Dialect/Coral/`。

### Step 1 TableGen 定义：`include/Dialect/Coral/Coral.td`

```tablegen
#ifndef CORAL_DIALECT_TD
#define CORAL_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// 1. 声明方言元数据：MLIR 打印前缀为 "coral."，C++ 命名空间为 ::mlir::coral。
def Coral_Dialect : Dialect {
  let name = "coral";
  let cppNamespace = "::mlir::coral";
  let summary = "Target compute dialect for Coral NPU matrix/tile operations";
}

// 2. 定义核心矩阵乘累加操作 coral.tile_mma：C += A * B。
//    - Arg<AnyStaticShapeMemRef, ..., [MemRead]>：告诉 MLIR 优化器本操作会读取 A、B；
//    - [MemRead, MemWrite]：告诉优化器本操作既读又写 C（累加语义），防止 DCE/LICM 误删或外提！
def Coral_TileMmaOp : Op<Coral_Dialect, "tile_mma"> {
  let summary = "Accumulate a validated Coral matrix tile: C += A * B";
  let arguments = (ins
    Arg<AnyStaticShapeMemRef, "LHS matrix tile A[M, K]", [MemRead]>:$lhs,
    Arg<AnyStaticShapeMemRef, "RHS matrix tile B[K, N]", [MemRead]>:$rhs,
    Arg<AnyStaticShapeMemRef, "Accumulator tile C[M, N]", [MemRead, MemWrite]>:$acc,
    BoolAttr:$lhs_signed,
    BoolAttr:$rhs_signed
  );
  let results = (outs);
  // 声明式打印/解析格式：
  //   coral.tile_mma %a, %b, %c {lhs_signed = true, rhs_signed = true}
  //       : memref<16x32xi8>, memref<32x16xi8>, memref<16x16xi32>
  let assemblyFormat =
      "$lhs `,` $rhs `,` $acc attr-dict `:` type($lhs) `,` type($rhs) `,` type($acc)";
  // 开启自定义 C++ verify() 校验钩子，在 IR 解析和每次 Pass 结束后自动运行。
  let hasVerifier = 1;
}

#endif // CORAL_DIALECT_TD
```

### Step 2 方言注册与 Verifier：`lib/Dialect/Coral/Coral.cpp`

```cpp
#include "Coral.h"

#include "CoralDialect.cpp.inc"
#define GET_OP_CLASSES
#include "CoralOps.cpp.inc"

using namespace mlir;
using namespace mlir::coral;

void CoralDialect::initialize() {
  // 把 TableGen 生成的全部 Op（此处为 TileMmaOp）注册进当前 MLIRContext。
  addOperations<
#define GET_OP_LIST
#include "CoralOps.cpp.inc"
      >();
}

LogicalResult TileMmaOp::verify() {
  auto a = dyn_cast<MemRefType>(getLhs().getType());
  auto b = dyn_cast<MemRefType>(getRhs().getType());
  auto c = dyn_cast<MemRefType>(getAcc().getType());

  // 1. 三个操作数都必须是二维、静态形状、连续行主序布局的默认空间 memref。
  auto isValidTile = [](MemRefType ty) {
    return ty && ty.getRank() == 2 && ty.hasStaticShape() &&
           ty.getLayout().isIdentity() && !ty.getMemorySpace();
  };
  if (!isValidTile(a) || !isValidTile(b) || !isValidTile(c))
    return emitOpError("requires rank-2 contiguous static-shape memref tiles");

  // 2. 禁止累加目标 C 与乘数 A/B 别名，避免写回覆盖尚未读完的输入。
  if (getAcc() == getLhs() || getAcc() == getRhs())
    return emitOpError("accumulator memref must not alias input operands");

  // 3. 核对矩阵维度：A[M, K] * B[K, N] -> C[M, N]。
  int64_t m = a.getDimSize(0), k = a.getDimSize(1), n = b.getDimSize(1);
  if (b.getDimSize(0) != k || c.getDimSize(0) != m || c.getDimSize(1) != n)
    return emitOpError("mismatched matrix tile dimensions");

  // 4. 核对 Coral 合法 tile 组合：Zvt 有符号 INT8 (16x16x32) 与 FP16 基线 (16x16x16)。
  Type lhsTy = a.getElementType(), rhsTy = b.getElementType(), accTy = c.getElementType();
  bool isZvtI8 = lhsTy.isSignlessInteger(8) && rhsTy.isSignlessInteger(8) &&
                 accTy.isSignlessInteger(32) && m == 16 && n == 16 && k == 32 &&
                 getLhsSigned() && getRhsSigned();
  bool isHalfF16 = lhsTy.isF16() && rhsTy.isF16() && accTy.isF32() &&
                   m == 16 && n == 16 && k == 16;
  if (!isZvtI8 && !isHalfF16)
    return emitOpError("unsupported Coral tile_mma shape, dtype, or signedness");

  return success();
}
```

### Step 3 接入 `third_party/coral/` 构建链与 `load_dialects()`

1. **`include/Dialect/Coral/CMakeLists.txt`**（调用 `mlir-tblgen` 生成 4 个 `.inc`）：

```cmake
set(LLVM_TARGET_DEFINITIONS Coral.td)
mlir_tablegen(CoralDialect.h.inc   -gen-dialect-decls -dialect=coral)
mlir_tablegen(CoralDialect.cpp.inc -gen-dialect-defs  -dialect=coral)
mlir_tablegen(CoralOps.h.inc       -gen-op-decls      -op-include-regex=coral\..*)
mlir_tablegen(CoralOps.cpp.inc     -gen-op-defs       -op-include-regex=coral\..*)
add_public_tablegen_target(TritonCoralDialectIncGen)
```

2. **`lib/Dialect/Coral/CMakeLists.txt`**：

```cmake
add_triton_library(CoralDialect
  Coral.cpp
  LowerCoralTile.cpp
  DEPENDS TritonCoralDialectIncGen
  LINK_LIBS MLIRIR MLIRBytecodeOpInterface MLIRSideEffectInterfaces MLIRLinalgDialect MLIRMemRefDialect MLIRFuncDialect
)
```

3. **在 `triton_coral.cc` 暴露方言加载接口，并在 `backend/compiler.py` 的 `load_dialects()` 调用**：

```cpp
// third_party/coral/triton_coral.cc
#include "Dialect/Coral/Coral.h"

// 在 init_triton_coral(nb::module_ &m) 中加入：
m.def("load_coral_dialects", [](mlir::MLIRContext &context) {
  context.loadDialect<mlir::coral::CoralDialect>();
});
```

```python
# third_party/coral/backend/compiler.py
def load_dialects(self, context):
  coral.load_structured_dialects(context)  # 第 5 章 tts 方言
  coral.load_coral_dialects(context)       # 本节 coral 目标计算方言
```

## 3. 两阶段 Lowering、流水线挂接与硬件微内核打包

[LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp) 把矩阵降级清晰拆成两步（同时支持 INT8 `16×32×16` 与 8.5 节 FP16 `16×16×16`）：

在 [5.6 节 `addCoralStandardLLVM()`](../ch05-structured-tts/06-converge-structured.md) 的最开头（**位于 `OneShotBufferize` 之后、`createConvertLinalgToLoopsPass()` 之前**）插入两阶段改写 Pass，即可让匹配的 `linalg.matmul` 先收口为 `coral.tile_mma`（接受 `TileMmaOp::verify()` 核对）再降为 `func.call`，其余通用算子继续走原有循环/向量路径：

```cpp
void addCoralStandardLLVM(mlir::PassManager &pm) {
  // [7.2 新增] 阶段 1: bufferized linalg.matmul -> coral.tile_mma（经 Verifier 核对）
  //            阶段 2: coral.tile_mma -> func.call @coral_zvt_accumulate_i8 / @coral_accumulate_f16
  pm.addPass(mlir::coral::createLowerCoralTilePass());

  // [沿用 5.6 + 6.1] 其余 Linalg/Vector/MemRef/SCF/Arith 照常降到 RV32 LLVM 方言
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  ...
}
```

具体改写规则如下：
1. **`populateLinalgToCoralTilePatterns`**：在 One-Shot Bufferize 之后，匹配三个独立分配的连续 tile 上的 `linalg.matmul`，提升为 `coral.tile_mma`；
2. **`populateCoralTileToDeviceCallPatterns`**：将已通过 Verifier 检验的 `coral.tile_mma` 降为 `func.call @coral_zvt_accumulate_i8`（INT8 Zvt）或 `@coral_accumulate_f16`（FP16 基线）。

> **为什么拆成两步？** 拆开后，中间态 `coral.tile_mma` 既能做静态 Verifier 校验，又方便未来把第 2 步平滑替换成直接生成 Zvt LLVM intrinsic（`msetmtype`/`vtmms.tvv`/`vtmv.v.t`），而不必动上游 `Linalg` 匹配逻辑。

这里的逻辑 tile 是 `K=32`，而现有硬件 Zvt 叶微内核每次处理 `16×16×4`（K-major 打包）。[matmul.c](../../examples/ch07/matmul.c) 中的 `multiply_program()` 负责把 `A`/`B` 打包并沿 `K` 步进累加，未覆盖的 `M/N/K` 尾块在打包前补零，写回 `C` 时严格限制在 `[0, valid_m) × [0, valid_n)` 保护 padding。

> **选读参考**：可对照 AscendNPU-IR 的 [HIVMAVE 操作定义](https://github.com/Ascend/AscendNPU-IR/blob/master/bishengir/include/bishengir/Dialect/HIVMAVE/IR/HIVMAVEOps.td) 与 [转换回归](https://github.com/Ascend/AscendNPU-IR/blob/master/bishengir/test/Dialect/HIVMAVE/convert-hivmave-to-ave-intrin.mlir)，观察工业级 NPU 如何在目标方言层保留布局、副作用和类型约束。

## 4. 编译验证 `coral` 方言与矩阵参考

从教程仓库根目录执行（使用锁定 LLVM 24 SDK 直接跑 `mlir-tblgen` + `clang++` 编译校验）：

```bash
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"
python3 -B docs/codex/triton-coral/examples/ch07/check_coral_dialect.py   --sdk "$sdk" --out "$(mktemp -d /tmp/coral-tile-dialect-XXXXXX)"
```

预期输出：`PASS coral compute dialect and tile_mma lowering (TableGen + C++ objects)`。

同时继续用 [7.4 的脚本](04-single-core-matrix.md#3-运行参考代码与设备验收) 核对 `16×16×32`、`17×19×35` 打包与 Zvt 指令生成。下一节查看设备微内核如何封装 Zvt 汇编并避开 `vsetvli` 状态重置：[7.3 按固定 SDK 生成可执行的 Zvt 指令](03-zvt-instruction-gen.md)。
