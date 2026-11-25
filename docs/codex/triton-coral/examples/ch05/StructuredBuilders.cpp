#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::triton::coral {

Value createRowMajorTile(OpBuilder &builder, Location loc, Value base,
                         Value row, Value rows, Value cols) {
  // Called inside the nonempty branch. Relative strides of 1 keep the
  // base descriptor's physical row stride, which may be dynamic.
  const auto zero = builder.getIndexAttr(0);
  const auto one = builder.getIndexAttr(1);
  return memref::SubViewOp::create(builder, loc, base,
                                  ArrayRef<OpFoldResult>{row, zero},
                                  ArrayRef<OpFoldResult>{rows, cols},
                                  ArrayRef<OpFoldResult>{one, one})
      .getResult();
}

Value emitColumnSum(OpBuilder &builder, Location loc, Value input,
                    Value col, Value rounds, Value rowStride) {
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  Value initial = arith::ConstantIntOp::create(builder, loc, 0, 32);
  // Carry both the element offset and the value; zero rounds return initial.
  auto loop = scf::ForOp::create(
      builder, loc, zero, rounds, one, ValueRange{col, initial},
      [&](OpBuilder &body, Location at, Value, ValueRange state) {
        Value data = memref::LoadOp::create(body, at, input, ValueRange{state[0]});
        Value offset = arith::AddIOp::create(body, at, state[0], rowStride);
        Value sum = arith::AddIOp::create(body, at, state[1], data);
        scf::YieldOp::create(body, at, ValueRange{offset, sum});
      });
  return loop.getResult(1);
}

} // namespace mlir::triton::coral
