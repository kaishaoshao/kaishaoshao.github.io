#ifndef LOWER_CORAL_TILE_H
#define LOWER_CORAL_TILE_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::coral {

// 阶段 1（One-Shot Bufferize 之后）：将合法的 linalg.matmul 提升为 coral.tile_mma。
void populateLinalgToCoralTilePatterns(mlir::RewritePatternSet &patterns);

// 阶段 2（LLVM 降级前）：将已验证的 coral.tile_mma 降级为目标设备微内核调用。
void populateCoralTileToDeviceCallPatterns(mlir::RewritePatternSet &patterns);

std::unique_ptr<mlir::Pass> createLinalgToCoralTilePass();
std::unique_ptr<mlir::Pass> createCoralTileToDeviceCallPass();

} // namespace mlir::coral

#endif // LOWER_CORAL_TILE_H
