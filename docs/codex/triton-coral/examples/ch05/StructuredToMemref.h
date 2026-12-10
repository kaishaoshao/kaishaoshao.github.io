#ifndef CORAL_STRUCTURED_TO_MEMREF_H
#define CORAL_STRUCTURED_TO_MEMREF_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::tts {

/// Lower all 6 TTS dialect ops (make_tptr, load, store, get_structured_state,
/// gather, scatter) into standard MLIR MemRef + Tensor + Linalg + SCF + Bufferization.
std::unique_ptr<Pass> createStructuredToMemrefPass();

} // namespace mlir::tts

#endif // CORAL_STRUCTURED_TO_MEMREF_H
