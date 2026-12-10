// CoralAscendOptPasses.cpp — Three MLIR C++ passes inspired by triton-ascend:
//   1. CoralSinkI1ProducersPass: sink single-use i1 mask producers right before their
//      consumer to shorten live ranges and cut 32 KiB DTCM / vector register pressure.
//   2. CoralAutoBlockifyPass: wrap a single-pid kernel body into a persistent core-matched
//      `scf.for %pid = %core_id to %total step %num_cores` loop to cut control-plane launches.
//   3. CoralAllocMultiCachePass: hoist a loop-local single-buffer DTCM `memref.alloc` into
//      a 2-slot Ping-Pong multi-buffer `[2 x ...]` indexed by `(iv & 1)` via `memref.subview`.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::coral {
namespace {

static bool isBoolOrBoolTensor(Type ty) {
  if (ty.isInteger(1))
    return true;
  if (auto shaped = dyn_cast<ShapedType>(ty))
    return shaped.getElementType().isInteger(1);
  return false;
}

static bool isSinkableI1Producer(Operation *op) {
  if (op->getNumResults() != 1 || !isBoolOrBoolTensor(op->getResult(0).getType()))
    return false;
  return isa<arith::CmpIOp, arith::CmpFOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op);
}

// -----------------------------------------------------------------------------
// Pass 1: CoralSinkI1ProducersPass (inspired by triton-ascend SinkI1ProducersIntoUsersPass)
// -----------------------------------------------------------------------------
struct CoralSinkI1ProducersPass
    : PassWrapper<CoralSinkI1ProducersPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralSinkI1ProducersPass)

  StringRef getArgument() const final { return "coral-sink-i1-producers"; }
  StringRef getDescription() const final {
    return "Sink single-use i1 mask producers right before consumers to shrink DTCM/register live ranges";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    DominanceInfo domInfo(func);

    // Traverse in reverse post-order so chained i1 producers (cmp -> and -> select) sink together.
    SmallVector<Operation *> candidates;
    func.walk([&](Operation *op) {
      if (isSinkableI1Producer(op))
        candidates.push_back(op);
    });

    for (Operation *op : llvm::reverse(candidates)) {
      Value res = op->getResult(0);
      if (!res.hasOneUse())
        continue;
      Operation *user = *res.getUsers().begin();
      if (op->getBlock() != user->getBlock())
        continue;
      // Only sink if all operands still dominate the user and op isn't already adjacent.
      if (op->getNextNode() == user)
        continue;
      bool allDominate = llvm::all_of(op->getOperands(), [&](Value v) {
        return domInfo.properlyDominates(v, user);
      });
      if (allDominate)
        op->moveBefore(user);
    }
  }
};

// -----------------------------------------------------------------------------
// Pass 2: CoralAutoBlockifyPass (inspired by triton-ascend AutoBlockify)
// Rewrites a single-program kernel `@k(%pid: index, %total: index, ...)` into
// `@k(%core_id: index, %total: index, ...)` with an outer persistent loop:
//   scf.for %pid = %core_id to %total step %numCores { <original body> }
// -----------------------------------------------------------------------------
struct CoralAutoBlockifyPass
    : PassWrapper<CoralAutoBlockifyPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralAutoBlockifyPass)

  explicit CoralAutoBlockifyPass(int64_t numCores = 4) : numCores_(numCores) {}

  StringRef getArgument() const final { return "coral-auto-blockify"; }
  StringRef getDescription() const final {
    return "Wrap single-program kernel body into a persistent core-matched scf.for loop";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.isDeclaration() || !func.getBody().hasOneBlock())
      return;
    if (func.getNumArguments() < 2 || !func.getArgument(0).getType().isIndex() ||
        !func.getArgument(1).getType().isIndex())
      return;
    if (func->hasAttr("coral.blockified"))
      return;

    Block &entry = func.getBody().front();
    Operation *terminator = entry.getTerminator();
    if (!isa<func::ReturnOp>(terminator) || terminator->getNumOperands() != 0)
      return;

    SmallVector<Operation *> bodyOps;
    for (Operation &op : entry.without_terminator())
      bodyOps.push_back(&op);
    if (bodyOps.empty())
      return;

    Location loc = func.getLoc();
    OpBuilder builder(&entry, entry.begin());
    Value coreId = func.getArgument(0);
    Value totalPrograms = func.getArgument(1);
    Value step = arith::ConstantIndexOp::create(builder, loc, numCores_);

    auto loop = scf::ForOp::create(builder, loc, coreId, totalPrograms, step);
    Value pid = loop.getInductionVar();
    Block *loopBody = loop.getBody();
    Operation *yieldOp = loopBody->getTerminator();

    // Move original kernel body ops inside the persistent loop and rebind arg0 -> %pid.
    for (Operation *op : bodyOps) {
      op->moveBefore(yieldOp);
      op->replaceUsesOfWith(coreId, pid);
    }
    func->setAttr("coral.blockified", builder.getI64IntegerAttr(numCores_));
  }

private:
  int64_t numCores_;
};

// -----------------------------------------------------------------------------
// Pass 3: CoralAllocMultiCachePass (inspired by triton-ascend DynamicCVPipeline/AllocMultiCache)
// Promotes a loop-local static DTCM `memref.alloc() : memref<D0x...xT>` inside `scf.for`
// into a hoisted 2-slot Ping-Pong buffer `memref.alloc() : memref<2xD0x...xT>` and selects
// slot `iv & 1` per iteration via `memref.subview`.
// -----------------------------------------------------------------------------
struct CoralAllocMultiCachePass
    : PassWrapper<CoralAllocMultiCachePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralAllocMultiCachePass)

  explicit CoralAllocMultiCachePass(int64_t numSlots = 2) : numSlots_(numSlots) {}

  StringRef getArgument() const final { return "coral-alloc-multi-cache"; }
  StringRef getDescription() const final {
    return "Hoist loop-local DTCM memref.alloc into a Ping-Pong multi-buffer indexed by (iv % slots)";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (numSlots_ < 2 || (numSlots_ & (numSlots_ - 1)) != 0)
      return;

    SmallVector<std::pair<scf::ForOp, memref::AllocOp>> worklist;
    func.walk([&](memref::AllocOp alloc) {
      auto loop = dyn_cast<scf::ForOp>(alloc->getParentOp());
      if (!loop)
        return;
      auto memTy = dyn_cast<MemRefType>(alloc.getType());
      if (!memTy || !memTy.hasStaticShape() || !memTy.getLayout().isIdentity())
        return;
      worklist.emplace_back(loop, alloc);
    });

    for (auto [loop, alloc] : worklist) {
      Location loc = alloc.getLoc();
      auto origTy = cast<MemRefType>(alloc.getType());
      SmallVector<int64_t> multiShape{numSlots_};
      llvm::append_range(multiShape, origTy.getShape());
      auto multiTy = MemRefType::get(multiShape, origTy.getElementType(),
                                     MemRefLayoutAttrInterface{}, origTy.getMemorySpace());

      // Hoist Ping-Pong buffer allocation right before the loop.
      OpBuilder hoistBuilder(loop);
      auto multiAlloc = memref::AllocOp::create(hoistBuilder, loc, multiTy);
      multiAlloc->setAttr("coral.multi_buffer_slots", hoistBuilder.getI64IntegerAttr(numSlots_));

      // Inside the loop, compute slot = (iv - lb) / step & (numSlots - 1) and slice 1 slot.
      OpBuilder innerBuilder(alloc);
      Value rel = arith::SubIOp::create(innerBuilder, loc, loop.getInductionVar(), loop.getLowerBound());
      Value iterIdx = arith::DivUIOp::create(innerBuilder, loc, rel, loop.getStep());
      Value mask = arith::ConstantIndexOp::create(innerBuilder, loc, numSlots_ - 1);
      Value slot = arith::AndIOp::create(innerBuilder, loc, iterIdx, mask);

      SmallVector<OpFoldResult> offsets{slot};
      SmallVector<OpFoldResult> sizes{innerBuilder.getIndexAttr(1)};
      SmallVector<OpFoldResult> strides{innerBuilder.getIndexAttr(1)};
      for (int64_t dim : origTy.getShape()) {
        offsets.push_back(innerBuilder.getIndexAttr(0));
        sizes.push_back(innerBuilder.getIndexAttr(dim));
        strides.push_back(innerBuilder.getIndexAttr(1));
      }

      auto sliceTy = cast<MemRefType>(
          memref::SubViewOp::inferRankReducedResultType(origTy.getShape(), multiTy,
                                                        offsets, sizes, strides));
      auto view = memref::SubViewOp::create(innerBuilder, loc, sliceTy, multiAlloc,
                                            offsets, sizes, strides);
      alloc.replaceAllUsesWith(view.getResult());
      alloc.erase();
    }
  }

private:
  int64_t numSlots_;
};

} // namespace

std::unique_ptr<Pass> createCoralSinkI1ProducersPass() {
  return std::make_unique<CoralSinkI1ProducersPass>();
}

std::unique_ptr<Pass> createCoralAutoBlockifyPass(int64_t numCores) {
  return std::make_unique<CoralAutoBlockifyPass>(numCores);
}

std::unique_ptr<Pass> createCoralAllocMultiCachePass(int64_t numSlots) {
  return std::make_unique<CoralAllocMultiCachePass>(numSlots);
}

} // namespace mlir::coral
