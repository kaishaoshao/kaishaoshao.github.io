# 7.2 节：`coral.tile_mma` 目标计算方言与别名安全检查 `[已验证]`

> **本节目标**：搞清楚为什么要在 `linalg.matmul` 和最终 Zvt 汇编之间插入自定义 **`coral` 方言（`coral.tile_mma`）**，从零编写 TableGen、头文件、Verifier 与构建约束（全部完整内嵌）。*(两阶段 Lowering 与汇编微内核拆到 [7.3 节](03-zvt-lowering.md)，不再塞在一篇里。)*

---

## 一、为什么需要专门的 `coral.tile_mma` 方言？

如果直接让 `linalg.matmul` 一路降到 LLVM，它会立刻被展开成三重 `scf.for` 标量循环，硬件矩阵语义就彻底丢失了——后端再也不可能可靠地把它恢复成 `vtmms.tvv` / `vtfmm.tvv`。

自定义 **`coral.tile_mma`** Op 的作用就是**“锁住矩阵语义”**：
1. 在 IR 上把 `A`、`B`、`C` 三个 MemRef 打包成一个单一的矩阵乘累加原语；
2. 用 **Verifier** 在编译期强制校验形状、元素位宽与内存约束；
3. 让后续优化 Pass（如第 8 章的 `CoralElementwiseFusion`）绕开或安全对接矩阵块，直到 [7.3 节](03-zvt-lowering.md) 再精确降为 Zvt 微内核调用。

---

## 二、LLVM 24 与 Triton 静态库编译约束（必加）

因为 Triton 主体使用 `-fno-rtti -fno-exceptions` 编译，新增的 `Coral` 方言库和 `CMakeLists.txt` 必须保持一致，否则链接 `libtriton.so` 会报 `undefined reference to typeinfo`：

```cmake
add_tablegen_library(CoralDialectIncGen ...)
add_library(TritonCoralDialect STATIC Coral.cpp)
target_compile_options(TritonCoralDialect PRIVATE -fno-rtti -fno-exceptions)
set_target_properties(TritonCoralDialect PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

并在 `third_party/coral/triton_coral.cc` 的 `load_dialects()` 中注册 `mlir::coral::CoralDialect`。

---

## 三、完整源码：`Coral.td`、`Coral.h`、`Coral.cpp`

### 1. TableGen 定义：`include/Dialect/Coral/Coral.td`

```tablegen
#ifndef CORAL_DIALECT_TD
#define CORAL_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Coral 目标计算方言：在 bufferization 之后、LLVM 降级之前显式表达
// Coral NPU 硬件矩阵乘（Zvt）等目标专用 tile 操作，保留形状、符号与内存副作用约束。
def Coral_Dialect : Dialect {
  let name = "coral";
  let cppNamespace = "::mlir::coral";
  let summary = "Target compute dialect for Coral NPU matrix/tile operations";
}

// coral.tile_mma：在本地 memref 上执行矩阵乘累加 C += A * B。
// - Arg<..., [MemRead]> 与 [MemRead, MemWrite] 声明精确内存副作用，
//   防止上游优化器（如 DCE / LICM）把累加操作当作无副作用计算删除或外提。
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
  let assemblyFormat =
      "$lhs `,` $rhs `,` $acc attr-dict `:` type($lhs) `,` type($rhs) `,` type($acc)";
  let hasVerifier = 1;
}

#endif // CORAL_DIALECT_TD
```

### 2. 方言声明头文件：`include/Dialect/Coral/Coral.h`

```cpp
#ifndef CORAL_DIALECT_H
#define CORAL_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// 引入 TableGen 生成的方言类与 Op 类声明。
#include "CoralDialect.h.inc"
#define GET_OP_CLASSES
#include "CoralOps.h.inc"

#endif // CORAL_DIALECT_H
```

### 3. 方言注册与 Verifier：`lib/Dialect/Coral/Coral.cpp`

读这段代码时重点关注 `verify()`：它保证 `coral.tile_mma` 的三个操作数 rank、维度匹配（`M×K`、`K×N`、`M×N`）与元素类型完全符合 CoralNPU Zvt 契约，避免非法 IR 悄悄流到汇编生成阶段。

```cpp
#include "Coral.h"

#include "CoralDialect.cpp.inc"
#define GET_OP_CLASSES
#include "CoralOps.cpp.inc"

using namespace mlir;
using namespace mlir::coral;

namespace {

// 校验二维静态形状 memref 在物理内存中是否为紧凑行主序布局：
//   - identity layout 天然紧凑；
//   - 若为 subview/reinterpret_cast 产生的 strided layout，要求 inner stride == 1 且 outer stride == cols。
bool isContiguousRowMajorTile(MemRefType ty) {
  if (!ty || ty.getRank() != 2 || !ty.hasStaticShape() || ty.getMemorySpace())
    return false;
  if (ty.getLayout().isIdentity())
    return true;
  int64_t offset = 0;
  SmallVector<int64_t, 2> strides;
  if (failed(ty.getStridesAndOffset(strides, offset)) || strides.size() != 2)
    return false;
  return strides[1] == 1 && strides[0] == ty.getDimSize(1);
}

} // namespace

void CoralDialect::initialize() {
  // 向当前 MLIRContext 注册本方言下的全部 Op（目前为 coral.tile_mma）。
  addOperations<
#define GET_OP_LIST
#include "CoralOps.cpp.inc"
      >();
}

LogicalResult TileMmaOp::verify() {
  auto a = dyn_cast<MemRefType>(getLhs().getType());
  auto b = dyn_cast<MemRefType>(getRhs().getType());
  auto c = dyn_cast<MemRefType>(getAcc().getType());

  // 1. 三个操作数都必须是二维、静态形状、紧凑行主序的默认空间 memref
  //    （支持 identity 或紧凑 strided 视图；非紧凑跨步视图须先 pack 成连续缓冲）。
  if (!isContiguousRowMajorTile(a) || !isContiguousRowMajorTile(b) ||
      !isContiguousRowMajorTile(c))
    return emitOpError("requires rank-2 contiguous row-major static-shape memref tiles");

  // 2. 累加目标缓冲 C 不能与输入 A 或 B 指向同一个 SSA 缓冲，防止原地覆写破坏乘数。
  if (getAcc() == getLhs() || getAcc() == getRhs())
    return emitOpError("accumulator memref must not alias input operands");

  // 3. 核对矩阵维度契约：A[M, K] * B[K, N] -> C[M, N]。
  int64_t m = a.getDimSize(0), k = a.getDimSize(1), n = b.getDimSize(1);
  if (b.getDimSize(0) != k || c.getDimSize(0) != m || c.getDimSize(1) != n)
    return emitOpError("mismatched matrix tile dimensions");

  // 4. 核对 Coral 支持的硬件/软件 tile 组合：
  //    - Zvt 有符号 INT8：16x16x32，累加器 INT32；
  //    - FP16 扩展基线：16x16x16，累加器 FP32。
  Type lhsTy = a.getElementType();
  Type rhsTy = b.getElementType();
  Type accTy = c.getElementType();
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

---

## 四、本节验证

运行独立 TableGen + C++ 编译检查脚本（无需 `coral-rvv-sim`，只需本地 LLVM 24 SDK）：

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch07/check_coral_dialect.py" --sdk "$SDK" --out /tmp/coral-ch07-dialect
```

## 导航

- 上一节：[7.1 节：`tl.dot` 契约与 `DotToLinalg` 转换](01-dot-contract.md)
- 下一节：[7.3 节：两阶段 Zvt 降级、K-major 打包与汇编微内核](03-zvt-lowering.md)
- 返回：[全书总目录](../../README.md)
