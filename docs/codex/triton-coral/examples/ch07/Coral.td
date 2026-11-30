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
