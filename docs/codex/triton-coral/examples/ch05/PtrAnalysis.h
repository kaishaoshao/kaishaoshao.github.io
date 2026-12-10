#ifndef CORAL_TTS_PTR_ANALYSIS_H
#define CORAL_TTS_PTR_ANALYSIS_H

#include "TritonStructured.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::tts {

/// Structured pointer descriptor recovered by backward PtrAnalysis (triton-shared aligned):
/// Represents a multi-dimensional view:
///   addr(i_0, ..., i_{r-1}) = source + sum_d (offsets[d] + i_d * strides[d])
struct PtrState {
  Value source;                       // Base memref pointer
  SmallVector<OpFoldResult> sizes;    // Static or dynamic tile extents per dim
  SmallVector<OpFoldResult> strides;  // Element stride per dim (0 = broadcast dim)
  SmallVector<OpFoldResult> offsets;  // Starting element offset per dim
  SmallVector<OpFoldResult> shape;    // Optional parent bounds (for modulo/wrap checks)
  SmallVector<int32_t> order;         // Minor-to-major layout order (e.g. [1, 0] row-major)
  bool structured = true;             // False -> fallback to tts.gather / tts.scatter

  int64_t getRank() const { return static_cast<int64_t>(sizes.size()); }
  bool isStructured() const { return structured && static_cast<bool>(source); }

  /// Combine two affine pointer/offset states (e.g. tt.addptr or arith.addi on ranges).
  LogicalResult addState(const PtrState &lhs, const PtrState &rhs,
                         Location loc, OpBuilder &builder);

  /// Scale an affine index state by a loop-invariant scalar (e.g. offs_m * stride_m).
  LogicalResult mulScalar(const PtrState &lhs, OpFoldResult scale,
                          Location loc, OpBuilder &builder);

  /// Insert a broadcast dimension of size 1 (tt.expand_dims).
  void expandDim(int64_t axis, OpBuilder &builder);

  /// Broadcast unit dimensions to targetShape (tt.broadcast), setting stride=0 on broadcast axes.
  LogicalResult broadcastTo(ArrayRef<int64_t> targetShape, OpBuilder &builder);

  /// Materialize `tts.make_tptr` from this analyzed PtrState.
  MakeTensorPtrOp createMakeTensorPtrOp(Location loc, OpBuilder &builder) const;
};

/// Structured prefix mask descriptor recovered by MaskAnalysis:
/// Matches `(offs_0 < bound_0) & (offs_1 < bound_1) & ...` into per-dimension valid extents.
struct MaskState {
  SmallVector<OpFoldResult> dims;     // Valid element count per dimension (0 <= dims[d] <= tile[d])
  bool structured = true;             // False -> irregular/holed mask; fallback to gather/scatter

  bool isStructured() const { return structured && !dims.empty(); }

  /// Analyze a 1D prefix comparison `start + range(0, tileSize) < bound`.
  LogicalResult analyzePrefixBound(OpFoldResult start, int64_t tileSize,
                                   OpFoldResult bound, Location loc, OpBuilder &builder);

  /// Combine two masks via logical AND (e.g. 2D `(row < M) & (col < N)`).
  LogicalResult analyzeAnd(const MaskState &lhs, const MaskState &rhs,
                           Location loc, OpBuilder &builder);
};

/// Resolve a `tts.get_structured_state` placeholder inside an `scf.for` loop once
/// PtrAnalysis has computed the loop-carried structured offsets and strides.
LogicalResult resolveLoopStructuredState(GetStructuredStateOp op, Value structured,
                                         ValueRange offsets, ValueRange strides,
                                         PatternRewriter &rewriter);

} // namespace mlir::tts

#endif // CORAL_TTS_PTR_ANALYSIS_H
