// Coral Ch08.6 优化 Pass 5：面向单通道 DMA/访存的 2 级循环软件流水（Software Pipelining）
// 挂接位置：Bufferization + LinalgToLoops（生成 scf.for）之后、SCFToControlFlow 之前。
// 核心原理：
//   在串行循环中，每次迭代执行 load/copy(i) -> compute(i) -> store(i)，访存延迟完全暴露。
//   本 Pass 利用 LLVM 24 MLIR 内置的 scf::pipelineForLoop()，将循环体自动拆分为 2 个阶段：
//     - Stage 0（预取）：地址计算与源数据读取（memref.load / 异步 DMA 搬入）；
//     - Stage 1（计算与写回）：算术/向量计算与结果存储（memref.store）。
//   自动生成 Prologue（预取第 0 拍）-> Steady-State Kernel（边算第 i 拍、边预取第 i+1 拍）
//   -> Epilogue（收尾第 N-1 拍），把访存/DMA 延迟与计算流水线重叠。

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <memory>
#include <utility>
#include <vector>

namespace mlir::coral {
namespace {

// 判断单条 Op 是否属于 Stage 0（数据预取/地址计算）：
// - 显式读取内存的 memref.load（或带 coral.dma_prefetch 属性的异步搬运 Op）；
// - 只被 Stage 0 消费的纯地址/索引计算（如 arith.addi/muli/index_cast）。
static bool isStage0PrefetchOp(Operation *op) {
  if (isa<memref::LoadOp>(op))
    return true;
  if (op->hasAttr("coral.dma_prefetch"))
    return true;
  if (isPure(op) && op->getNumResults() > 0) {
    bool feedsLoad = false;
    bool feedsCompute = false;
    for (Operation *user : op->getUsers()) {
      if (isa<memref::LoadOp>(user) || user->hasAttr("coral.dma_prefetch"))
        feedsLoad = true;
      else
        feedsCompute = true;
    }
    return feedsLoad && !feedsCompute;
  }
  return false;
}

// 为 scf::pipelineForLoop 构造 2 级调度表：Stage 0 先行预取，Stage 1 消费上一拍预取值并写回。
static void buildCoral2StageSchedule(
    scf::ForOp forOp,
    std::vector<std::pair<Operation *, unsigned>> &schedule) {
  bool hasStage0 = false;
  bool hasStage1 = false;
  std::vector<std::pair<Operation *, unsigned>> stage0Ops;
  std::vector<std::pair<Operation *, unsigned>> stage1Ops;

  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (isStage0PrefetchOp(&op)) {
      hasStage0 = true;
      stage0Ops.emplace_back(&op, 0u);
    } else {
      hasStage1 = true;
      stage1Ops.emplace_back(&op, 1u);
    }
  }
  // 只有同时存在“预取阶段”与“计算阶段”的循环才值得做软件流水，否则保持空 schedule 跳过。
  if (!hasStage0 || !hasStage1)
    return;

  // Steady-State 顺序：先发射下一拍的 Stage 0 预取，再执行当前拍的 Stage 1 计算，
  // 最大化访存/DMA 与计算单元的重叠窗口。
  schedule.insert(schedule.end(), stage0Ops.begin(), stage0Ops.end());
  schedule.insert(schedule.end(), stage1Ops.begin(), stage1Ops.end());
}

struct CoralSoftwarePipeliningPass
    : public PassWrapper<CoralSoftwarePipeliningPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralSoftwarePipeliningPass)

  StringRef getArgument() const final { return "coral-software-pipelining"; }
  StringRef getDescription() const final {
    return "Apply 2-stage load/DMA-compute software pipelining to innermost scf.for loops";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<scf::ForOp> innermostLoops;
    func.walk([&](scf::ForOp forOp) {
      // 只对最内层且不含嵌套控制流（scf.for / scf.if）的规则循环做 2 级软件流水。
      bool hasNestedControl = false;
      for (Operation &op : forOp.getBody()->without_terminator()) {
        if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(&op)) {
          hasNestedControl = true;
          break;
        }
      }
      if (!hasNestedControl)
        innermostLoops.push_back(forOp);
    });

    scf::PipeliningOption options;
    options.getScheduleFn = buildCoral2StageSchedule;
    options.peelEpilogue = true; // 显式剥离 Epilogue，避免循环体内插入条件判断分支。

    for (scf::ForOp forOp : innermostLoops) {
      rewriter.setInsertionPoint(forOp);
      // 某些带跨迭代内存依赖或 trip count 过小的循环返回 failure 时静默保留原循环。
      (void)scf::pipelineForLoop(rewriter, forOp, options);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralSoftwarePipeliningPass() {
  return std::make_unique<CoralSoftwarePipeliningPass>();
}

} // namespace mlir::coral
