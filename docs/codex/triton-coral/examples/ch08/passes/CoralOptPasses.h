#ifndef CORAL_OPT_PASSES_H
#define CORAL_OPT_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include <cstdint>
#include <memory>
#include <string>

namespace mlir::coral {

// 全部 12 个 CoralNPU MLIR 编译优化 Pass 构造接口：
//   - Ch05–Ch08 主线单核优化（8 个）：QDQ / Fusion / DTCM Tiling / Zvt Packing /
//     Loop Interchange / Static Memory Planner / Software Pipelining / KernelEntry
//   - Ch12 工业 NPU 实战模式扩展（4 个）：FlagTree Canonicalize / SinkI1Producers /
//     AutoBlockify / AllocMultiCache
std::unique_ptr<Pass> createCoralQdqFusionPass();
std::unique_ptr<Pass> createCoralLoopPtrCarryPass();
std::unique_ptr<Pass> createCoralSinkI1ProducersPass();
std::unique_ptr<Pass> createCoralAutoBlockifyPass(int64_t numCores = 4);
std::unique_ptr<Pass> createCoralAllocMultiCachePass(int64_t numSlots = 2);
std::unique_ptr<Pass> createCoralElementwiseFusionPass(int64_t tileM = 16, int64_t tileN = 16);
std::unique_ptr<Pass> createCoralDTCMTilingPass(int64_t dtcmBudgetBytes = 24 * 1024,
                                                int64_t rvvVlenBits = 128,
                                                bool doubleBuffered = false);
std::unique_ptr<Pass> createCoralZvtPackingPass(int64_t innerM = 16,
                                                int64_t innerN = 16,
                                                int64_t innerK = 4);
std::unique_ptr<Pass> createCoralLoopInterchangePass();
std::unique_ptr<Pass> createCoralStaticMemoryPlannerPass(int64_t dtcmBudgetBytes = 24 * 1024);
std::unique_ptr<Pass> createCoralSoftwarePipeliningPass();
std::unique_ptr<Pass> createCoralKernelEntryPass(std::string targetKernelName = "",
                                                 bool withContext = true);

// 注册全部 12 个优化 Pass 到 triton-opt / mlir-opt CLI（--coral-* 命令行开关）。
inline void registerCoralOptPasses() {
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralQdqFusionPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralLoopPtrCarryPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralSinkI1ProducersPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralAutoBlockifyPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralAllocMultiCachePass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralElementwiseFusionPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralDTCMTilingPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralZvtPackingPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralLoopInterchangePass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralStaticMemoryPlannerPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralSoftwarePipeliningPass(); });
  registerPass([]() -> std::unique_ptr<Pass> { return createCoralKernelEntryPass(); });
}

} // namespace mlir::coral

#endif // CORAL_OPT_PASSES_H
