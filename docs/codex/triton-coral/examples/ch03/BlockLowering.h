#ifndef TRITON_CORAL_BLOCK_LOWERING_H
#define TRITON_CORAL_BLOCK_LOWERING_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::triton::coral {

// 将 tt.func 内的一维规则张量运算（tensor<BLOCK x T>）改写为以 lane 为循环变量的
// 有界 scf.for 标量循环，复用第 2 章（2.4 节）已实现的全部标量 TTIR→LLVM 降级规则。
// 若函数不含张量运算，则直接返回 success() 且不做修改。
LogicalResult scalarize1DBlocks(ModuleOp module);

} // namespace mlir::triton::coral

#endif // TRITON_CORAL_BLOCK_LOWERING_H
