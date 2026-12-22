#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

namespace mlir::triton::coral {
namespace tt = mlir::triton;

namespace {
struct VectorAddPlan {
  int32_t blockSize;
};

bool isGlobalF32Pointer(Type type) {
  auto ptr = dyn_cast<tt::PointerType>(type);
  return ptr && ptr.getAddressSpace() == tt::PtrAddrSpace::Global &&
         ptr.getPointeeType().isF32();
}

std::optional<VectorAddPlan> analyzeVectorAdd(tt::FuncOp kernel) {
  if (!kernel.isPublic() || kernel.isExternal() ||
      !kernel.getResultTypes().empty() || !llvm::hasSingleElement(kernel.getBody()))
    return std::nullopt;
  Block &entry = kernel.getBody().front();
  if (entry.getNumArguments() != 4 || !entry.getArgument(3).getType().isInteger(32))
    return std::nullopt;
  for (unsigned i = 0; i < 3; ++i)
    if (!isGlobalF32Pointer(entry.getArgument(i).getType()))
      return std::nullopt;

  auto ret = dyn_cast<tt::ReturnOp>(entry.getTerminator());
  if (!ret || ret.getNumOperands() != 0)
    return std::nullopt;
  auto store = dyn_cast_or_null<tt::StoreOp>(ret->getPrevNode());
  if (!store || store.getCachePolicy() || store.getIgnoreCta() || !store.getMask())
    return std::nullopt;

  auto add = store.getValue().getDefiningOp<arith::AddFOp>();
  auto cmp = store.getMask().getDefiningOp<arith::CmpIOp>();
  if (!add || add.getFastmath() != arith::FastMathFlags::none || !cmp ||
      cmp.getPredicate() != arith::CmpIPredicate::slt)
    return std::nullopt;
  Value offsets = cmp.getLhs();
  auto count = cmp.getRhs().getDefiningOp<tt::SplatOp>();
  auto indices = offsets.getDefiningOp<arith::AddIOp>();
  if (!count || count.getSrc() != entry.getArgument(3) || !indices)
    return std::nullopt;
  auto range = indices.getRhs().getDefiningOp<tt::MakeRangeOp>();
  auto base = indices.getLhs().getDefiningOp<tt::SplatOp>();
  if (!range || range.getStart() != 0 || range.getEnd() > 128 ||
      !llvm::isPowerOf2_32(range.getEnd()) || !base)
    return std::nullopt;
  auto scaled = base.getSrc().getDefiningOp<arith::MulIOp>();
  if (!scaled)
    return std::nullopt;
  auto pid = scaled.getLhs().getDefiningOp<tt::GetProgramIdOp>();
  auto blockSize = scaled.getRhs().getDefiningOp<arith::ConstantIntOp>();
  if (!pid || pid.getAxis() != tt::ProgramIDDim::X || !blockSize ||
      blockSize.value() != range.getEnd())
    return std::nullopt;

  // Match the actual SSA graph. The source symbol and SSA names are unrestricted.
  llvm::SmallPtrSet<Operation *, 24> matched;
  Operation *known[] = {ret, store, add, cmp, count, indices,
                        range, base, scaled, pid, blockSize};
  matched.insert(std::begin(known), std::end(known));

  auto checkAddress = [&](Value value, unsigned binding) {
    auto address = value.getDefiningOp<tt::AddPtrOp>();
    if (!address || address.getOffset() != offsets)
      return false;
    auto ptr = address.getPtr().getDefiningOp<tt::SplatOp>();
    if (!ptr || ptr.getSrc() != entry.getArgument(binding))
      return false;
    matched.insert(address);
    matched.insert(ptr);
    return true;
  };
  auto checkLoad = [&](Value value, unsigned binding) {
    auto load = value.getDefiningOp<tt::LoadOp>();
    if (!load || load.getMask() != store.getMask() || load.getOther() ||
        load.getCachePolicy() || load.getIsVolatile() ||
        !checkAddress(load.getPtr(), binding))
      return false;
    matched.insert(load);
    return true;
  };
  if (!checkLoad(add.getLhs(), 0) || !checkLoad(add.getRhs(), 1) ||
      !checkAddress(store.getPtr(), 2))
    return std::nullopt;
  for (Operation &op : entry)
    if (!matched.contains(&op))
      return std::nullopt;
  return VectorAddPlan{static_cast<int32_t>(range.getEnd())};
}

void emitVectorAdd(tt::FuncOp source, const VectorAddPlan &plan) {
  Location loc = source.getLoc();
  OpBuilder builder(source);
  Type i32 = builder.getI32Type();
  Type f32 = builder.getF32Type();
  Type ptr = LLVM::LLVMPointerType::get(builder.getContext());
  auto type = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(builder.getContext()),
                                        {ptr, ptr, ptr, i32, ptr});
  auto kernel = LLVM::LLVMFuncOp::create(builder, loc, source.getName(), type);
  Block *entry = kernel.addEntryBlock(builder);
  auto *header = new Block;
  auto *active = new Block;
  auto *exit = new Block;
  kernel.getBody().push_back(header);
  kernel.getBody().push_back(active);
  kernel.getBody().push_back(exit);
  Value lane = header->addArgument(i32, loc);

  builder.setInsertionPointToStart(entry);
  Value zero = LLVM::ConstantOp::create(builder, loc, i32, 0);
  Value one = LLVM::ConstantOp::create(builder, loc, i32, 1);
  Value blockSize = LLVM::ConstantOp::create(builder, loc, i32, plan.blockSize);
  // ABI v2 context is last. program_id.x is at word offset 2.
  Value pidAddr = LLVM::GEPOp::create(builder, loc, ptr, i32, entry->getArgument(4),
                                     ArrayRef<LLVM::GEPArg>{2});
  Value pid = LLVM::LoadOp::create(builder, loc, i32, pidAddr, /*alignment=*/4);
  Value base = LLVM::MulOp::create(builder, loc, pid, blockSize);
  LLVM::BrOp::create(builder, loc, ValueRange{zero}, header);

  builder.setInsertionPointToStart(header);
  Value index = LLVM::AddOp::create(builder, loc, base, lane);
  Value inBlock = LLVM::ICmpOp::create(builder, loc, LLVM::ICmpPredicate::ult, lane, blockSize);
  Value inRange = LLVM::ICmpOp::create(builder, loc, LLVM::ICmpPredicate::slt,
                                     index, entry->getArgument(3));
  Value valid = LLVM::AndOp::create(builder, loc, inBlock, inRange);
  LLVM::CondBrOp::create(builder, loc, valid, active, ValueRange{}, exit, ValueRange{});

  builder.setInsertionPointToStart(active);
  auto address = [&](unsigned binding) {
    return LLVM::GEPOp::create(builder, loc, ptr, f32, entry->getArgument(binding),
                               ValueRange{index}).getResult();
  };
  // The launcher validates 4-byte alignment and the disjoint/exact alias rule.
  // The guard dominates all three addresses and all data accesses.
  Value x = LLVM::LoadOp::create(builder, loc, f32, address(0), /*alignment=*/4);
  Value y = LLVM::LoadOp::create(builder, loc, f32, address(1), /*alignment=*/4);
  Value sum = LLVM::FAddOp::create(builder, loc, x, y);
  LLVM::StoreOp::create(builder, loc, sum, address(2), /*alignment=*/4);
  Value next = LLVM::AddOp::create(builder, loc, lane, one);
  LLVM::BrOp::create(builder, loc, ValueRange{next}, header);

  builder.setInsertionPointToStart(exit);
  LLVM::ReturnOp::create(builder, loc, ValueRange{});
  source.erase();
}
} // namespace

void lowerFp32VectorAdds(ModuleOp module) {
  // Analysis never mutates unmatched TTIR. The existing full conversion handles
  // the other supported kernels and reports any TTIR left over.
  for (auto kernel : llvm::make_early_inc_range(module.getOps<tt::FuncOp>()))
    if (auto plan = analyzeVectorAdd(kernel))
      emitVectorAdd(kernel, *plan);
}
} // namespace mlir::triton::coral
