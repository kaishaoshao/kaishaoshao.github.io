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
