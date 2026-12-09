// Coral Ch10：多核 DAG 控制面降级（支持 coral_rt.join 双事件合流与 1..15 多核掩码）
// 相比基础串行版 LowerControlPlan.cpp，本 Pass 完整支持：
//   1) 多条独立 lane 并行派发（每个 CopyOp / LaunchOp 绑定独立事件槽号 token）；
//   2) coral_rt.join(%e1, %e2) 双前驱事件合流 -> 直接映射到硬件 NcTask.wait[0..1]；
//   3) 降级为非阻塞入队接口 coral_rt_submit_copy / coral_rt_submit_launch 与同步点 coral_rt_wait_event，
//      直接对接 examples/ch10/dispatch.c 与 coralnpu/experiments/multicore/die/firmware/queue.c！

#include "CoralMem.h"
#include "CoralRT.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"

#include <cstdint>

namespace mlir::coral {
namespace {

static unsigned encodeRegion(StringRef name) {
  return llvm::StringSwitch<unsigned>(name)
      .Case("hbf", 1).Case("dram", 2).Case("dtcm", 3).Default(0);
}

// 声明或复核多核控制固件外部 ABI 函数（全部使用 i32 参数，匹配 RV32 PicoRV32 控制核）。
static LogicalResult ensureRuntimeDecl(ModuleOp module,
                                       OpBuilder &builder,
                                       Location loc,
                                       StringRef symName,
                                       unsigned numI32Args,
                                       bool returnsToken) {
  auto i32Ty = builder.getI32Type();
  SmallVector<Type> argTys(numI32Args, i32Ty);
  SmallVector<Type> resTys;
  if (returnsToken)
    resTys.push_back(i32Ty);
  auto expectedTy = builder.getFunctionType(argTys, resTys);

  if (auto existing = module.lookupSymbol<func::FuncOp>(symName)) {
    if (existing.getFunctionType() != expectedTy)
      return existing.emitError("multicore control ABI signature mismatch for ") << symName;
    return success();
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto decl = func::FuncOp::create(builder, loc, symName, expectedTy);
  decl.setPrivate();
  return success();
}

// 将一个依赖列表（最多 2 个前驱事件，可穿透 coral_rt.join）解析为 (wait0, wait1) 两个 i32 token。
static LogicalResult resolveWaitPair(
    Operation *op,
    ValueRange deps,
    const DenseMap<Value, Value> &eventToToken,
    const DenseMap<Value, std::pair<Value, Value>> &joinPairs,
    Value zeroToken,
    Value &wait0,
    Value &wait1) {
  SmallVector<Value, 2> flatTokens;
  for (Value dep : deps) {
    if (auto joinIt = joinPairs.find(dep); joinIt != joinPairs.end()) {
      flatTokens.push_back(joinIt->second.first);
      flatTokens.push_back(joinIt->second.second);
    } else if (auto tokIt = eventToToken.find(dep); tokIt != eventToToken.end()) {
      flatTokens.push_back(tokIt->second);
    } else {
      return op->emitError("unresolved predecessor coral_rt.event in DAG plan");
    }
  }
  if (flatTokens.size() > 2)
    return op->emitError("Coral NcTask hardware queue supports at most 2 wait dependencies");
  wait0 = flatTokens.size() >= 1 ? flatTokens[0] : zeroToken;
  wait1 = flatTokens.size() >= 2 ? flatTokens[1] : zeroToken;
  return success();
}

} // namespace

// 将含多核并发与 join 合流的 coral_mem/coral_rt 计划降级为有界队列提交调用：
//   %tok = func.call @coral_rt_submit_copy(queue, src, dst, bytes, from, to, owner, wait0, wait1)
//   %tok = func.call @coral_rt_submit_launch(queue, kid, gx, gy, gz, mask, a0, a1, a2, a3, wait0, wait1)
//          func.call @coral_rt_wait_event(queue, tok)
LogicalResult lowerMulticoreControlPlan(func::FuncOp function,
                                        const llvm::StringMap<unsigned> &kernelIds) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()) ||
      function.getNumArguments() == 0 || !function.getArgument(0).getType().isInteger(32))
    return function.emitError("multicore plan expects single-block function with i32 queue handle");

  ModuleOp module = function->getParentOfType<ModuleOp>();
  if (!module)
    return function.emitError("expected enclosing ModuleOp");

  OpBuilder builder(function.getContext());
  Location loc = function.getLoc();

  constexpr StringRef kSubmitCopy = "coral_rt_submit_copy";
  constexpr StringRef kSubmitLaunch = "coral_rt_submit_launch";
  constexpr StringRef kWaitEvent = "coral_rt_wait_event";

  if (failed(ensureRuntimeDecl(module, builder, loc, kSubmitCopy, 9, /*returnsToken=*/true)) ||
      failed(ensureRuntimeDecl(module, builder, loc, kSubmitLaunch, 12, /*returnsToken=*/true)) ||
      failed(ensureRuntimeDecl(module, builder, loc, kWaitEvent, 2, /*returnsToken=*/false)))
    return failure();

  Block &block = function.getBody().front();
  Value queueHandle = block.getArgument(0);
  auto i32Ty = builder.getI32Type();

  builder.setInsertionPointToStart(&block);
  Value zero = arith::ConstantIntOp::create(builder, loc, i32Ty, 0);

  DenseMap<Value, Value> eventToToken;
  DenseMap<Value, std::pair<Value, Value>> joinPairs;
  SmallVector<Operation *> toErase;

  for (Operation &op : llvm::make_early_inc_range(block.without_terminator())) {
    builder.setInsertionPoint(&op);
    auto c32 = [&](int64_t v) -> Value {
      return arith::ConstantIntOp::create(builder, op.getLoc(), i32Ty, v);
    };

    if (auto join = dyn_cast<rt::JoinOp>(op)) {
      auto lIt = eventToToken.find(join.getLeft());
      auto rIt = eventToToken.find(join.getRight());
      if (lIt == eventToToken.end() || rIt == eventToToken.end())
        return join.emitError("coral_rt.join operands must be defined prior events");
      // 将双输入 join 零开销记录为 (tokL, tokR)，直接映射到下游 NcTask.wait[0..1]！
      joinPairs[join.getDone()] = {lIt->second, rIt->second};
      toErase.push_back(&op);
    } else if (auto copy = dyn_cast<mem::CopyOp>(op)) {
      Value w0, w1;
      if (failed(resolveWaitPair(&op, copy.getDependencies(), eventToToken, joinPairs, zero, w0, w1)))
        return failure();
      int64_t owner = copy.getOwner().value_or(0);
      SmallVector<Value> args = {
          queueHandle, copy.getSource(), copy.getTarget(),
          c32(copy.getBytes()), c32(encodeRegion(copy.getFromRegion())),
          c32(encodeRegion(copy.getToRegion())), c32(owner), w0, w1,
      };
      auto call = func::CallOp::create(builder, op.getLoc(), kSubmitCopy, TypeRange{i32Ty}, args);
      eventToToken[copy.getDone()] = call.getResult(0);
      toErase.push_back(&op);
    } else if (auto launch = dyn_cast<rt::LaunchOp>(op)) {
      auto kidIt = kernelIds.find(launch.getKernel());
      if (kidIt == kernelIds.end())
        return launch.emitError("unknown kernel symbol in multicore launch: ") << launch.getKernel();
      Value w0, w1;
      if (failed(resolveWaitPair(&op, launch.getDependencies(), eventToToken, joinPairs, zero, w0, w1)))
        return failure();
      auto grid = launch.getGrid();
      SmallVector<Value> args = {
          queueHandle, c32(kidIt->second),
          c32(grid[0]), c32(grid[1]), c32(grid[2]),
          c32(launch.getCoreMask()),
      };
      for (unsigned i = 0; i < 4; ++i)
        args.push_back(i < launch.getArgs().size() ? launch.getArgs()[i] : zero);
      args.push_back(w0);
      args.push_back(w1);
      auto call = func::CallOp::create(builder, op.getLoc(), kSubmitLaunch, TypeRange{i32Ty}, args);
      eventToToken[launch.getDone()] = call.getResult(0);
      toErase.push_back(&op);
    } else if (auto wait = dyn_cast<rt::WaitOp>(op)) {
      Value w0, w1;
      if (failed(resolveWaitPair(&op, ValueRange{wait.getEvent()}, eventToToken, joinPairs, zero, w0, w1)))
        return failure();
      if (w0 != zero)
        func::CallOp::create(builder, op.getLoc(), kWaitEvent, TypeRange{}, ValueRange{queueHandle, w0});
      if (w1 != zero)
        func::CallOp::create(builder, op.getLoc(), kWaitEvent, TypeRange{}, ValueRange{queueHandle, w1});
      toErase.push_back(&op);
    }
  }

  for (Operation *dead : llvm::reverse(toErase))
    dead->erase();
  return success();
}

} // namespace mlir::coral
