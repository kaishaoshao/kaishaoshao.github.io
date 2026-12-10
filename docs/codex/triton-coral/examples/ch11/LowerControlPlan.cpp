#include "CoralMem.h"
#include "LowerControlPlan.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::coral {
namespace {
bool isPlanOp(Operation *op) {
  return isa<mem::CopyOp, rt::LaunchOp, rt::WaitOp, rt::JoinOp>(op);
}

unsigned memoryRegion(StringRef name) {
  // Match the firmware ABI constants in control_abi.h.
  return llvm::StringSwitch<unsigned>(name)
      .Case("hbf", 1).Case("dram", 2).Case("dtcm", 3).Default(0);
}
} // namespace

LogicalResult lowerSerialControlPlan(func::FuncOp function,
                                     const llvm::StringMap<unsigned> &kernelIds) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()) ||
      function.getNumArguments() == 0 || !function.getArgument(0).getType().isInteger(32))
    return function.emitError("control plan requires one block and an i32 control handle");

  Block &block = function.getBody().front();
  SmallVector<Operation *> plan;
  for (Operation &op : block) {
    if (!isPlanOp(&op))
      continue;
    for (Value operand : op.getOperands())
      if (isa<rt::EventType>(operand.getType()) &&
          (!operand.getDefiningOp() || operand.getDefiningOp()->getBlock() != &block ||
           !isPlanOp(operand.getDefiningOp())))
        return op.emitError("event must be local to the serial plan");
    for (Operation *user : op.getUsers())
      if (user->getBlock() != &block || !isPlanOp(user))
        return op.emitError("event escapes the serial plan");
    if (auto launch = dyn_cast<rt::LaunchOp>(&op)) {
      auto id = kernelIds.find(launch.getKernel());
      if (id == kernelIds.end() || id->second == 0)
        return op.emitError("no preloaded image ID for kernel ") << launch.getKernel();
    }
    plan.push_back(&op);
  }
  if (plan.empty())
    return success();

  auto module = function->getParentOfType<ModuleOp>();
  if (!module)
    return function.emitError("control plan requires a module symbol table");
  OpBuilder builder(function.getContext());
  constexpr StringLiteral copySymbol = "coral_plan_copy";
  constexpr StringLiteral launchSymbol = "coral_plan_launch";
  for (auto [name, count] : {std::pair<StringRef, unsigned>{copySymbol, 7}, {launchSymbol, 10}}) {
    auto type = builder.getFunctionType(SmallVector<Type>(count, builder.getI32Type()), {});
    if (auto existing = module.lookupSymbol(name)) {
      auto declaration = dyn_cast<func::FuncOp>(existing);
      if (!declaration || declaration.getFunctionType() != type)
        return function.emitError("control ABI symbol conflicts: ") << name;
    }
  }
  for (auto [name, count] : {std::pair<StringRef, unsigned>{copySymbol, 7}, {launchSymbol, 10}})
    if (!module.lookupSymbol(name)) {
      builder.setInsertionPointToStart(module.getBody());
      auto type = builder.getFunctionType(SmallVector<Type>(count, builder.getI32Type()), {});
      func::FuncOp::create(builder, function.getLoc(), name, type).setPrivate();
    }

  auto handle = function.getArgument(0);
  for (Operation *op : plan) {
    builder.setInsertionPoint(op);
    auto word = [&](unsigned value) -> Value {
      return arith::ConstantIntOp::create(builder, op->getLoc(), value, 32);
    };
    if (auto copy = dyn_cast<mem::CopyOp>(op)) {
      Value args[] = {handle, copy.getSource(), copy.getTarget(), word(copy.getBytes()),
                      word(memoryRegion(copy.getFromRegion())), word(memoryRegion(copy.getToRegion())),
                      word(copy.getOwner().value_or(0))};
      func::CallOp::create(builder, op->getLoc(), copySymbol, TypeRange{}, args);
    } else if (auto launch = dyn_cast<rt::LaunchOp>(op)) {
      auto grid = launch.getGrid();
      SmallVector<Value> args = {handle, word(kernelIds.lookup(launch.getKernel())),
                                 word(grid[0]), word(grid[1]), word(grid[2]), word(launch.getCoreMask())};
      llvm::append_range(args, launch.getArgs());
      func::CallOp::create(builder, op->getLoc(), launchSymbol, TypeRange{}, args);
    }
  }
  // Both calls wait for device-visible completion and trap on failure.
  // Therefore wait/join and their local token operands can be erased here.
  for (Operation *op : llvm::reverse(plan))
    op->erase();
  return success();
}
} // namespace mlir::coral
