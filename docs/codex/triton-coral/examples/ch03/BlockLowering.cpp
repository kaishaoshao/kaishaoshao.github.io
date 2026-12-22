#include "BlockLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::coral {

namespace tt = mlir::triton;

namespace {

// [3.4 强化] 检查张量类型是否为支持的一维静态形状 tensor<BLOCK x Elem>：
// 必须满足 1 <= BLOCK <= 1024 且为 2 的幂；超限或高维张量在编译期直接拒绝。
constexpr int64_t kMaxCoral1DBlock = 1024;

static std::optional<int64_t> get1DStaticLen(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || tensor.getRank() != 1 || !tensor.hasStaticShape() ||
      tensor.getEncoding())
    return std::nullopt;
  int64_t len = tensor.getDimSize(0);
  if (len <= 0 || len > kMaxCoral1DBlock || (len & (len - 1)) != 0)
    return std::nullopt;
  return len;
}

// 检查单个 Op 是否属于本节支持的一维规则张量操作，并统一所有张量长度 == blockLen。
static bool isSupported1DTensorOp(Operation *op, int64_t &blockLen) {
  bool hasTensor = false;
  auto checkType = [&](Type ty) -> bool {
    if (!isa<RankedTensorType>(ty))
      return true;
    hasTensor = true;
    auto len = get1DStaticLen(ty);
    if (!len)
      return false;
    if (blockLen < 0)
      blockLen = *len;
    return *len == blockLen;
  };
  if (!llvm::all_of(op->getOperandTypes(), checkType) ||
      !llvm::all_of(op->getResultTypes(), checkType))
    return false;
  if (!hasTensor)
    return false;

  // 允许的一维张量算子白名单：
  // - 构造/广播：tt.make_range、tt.splat、arith.constant (dense splat)
  // - 指针与访存：tt.addptr、tt.load（含 mask/other）、tt.store（含 mask）
  // - 逐元素算术/比较/选择：arith 常见标量兼容操作
  if (isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::LoadOp, tt::StoreOp>(op))
    return true;
  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.isSplat();
  }
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op);
}

// 在一个 tt.func 内部执行一维张量到有界 scf.for 标量循环的改写。
// 前置假设：单基本块内的直通一维块计算（所有张量共享同一个 BLOCK 长度）。
static LogicalResult scalarizeFunc(tt::FuncOp func) {
  if (!llvm::hasSingleElement(func.getBody()))
    return success(); // 含多基本块的标量控制流直接交给第 2 章标量路径

  Block &entry = func.getBody().front();
  int64_t blockLen = -1;
  SmallVector<Operation *> tensorOps;

  // 第一遍扫描：收集全部张量 Op 并确认它们共享同一静态 BLOCK 长度。
  for (Operation &op : entry) {
    bool touchesTensor =
        llvm::any_of(op.getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
        llvm::any_of(op.getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
    if (!touchesTensor)
      continue;
    if (!isSupported1DTensorOp(&op, blockLen))
      return op.emitOpError("unsupported tensor op in Chapter 3 1D block lowering"),
             failure();
    tensorOps.push_back(&op);
  }

  // 如果函数完全没有张量操作（纯标量 kernel），原样保留。
  if (tensorOps.empty())
    return success();

  // 防护：若顶层张量 Op 被 scf.for / scf.if 等嵌套区域引用（如 02-fused-softmax.py 的
  // `arith.constant dense<-inf>`），必须先报错退出，严禁直接 erase() 触发
  // `LLVM ERROR: operation destroyed but still has uses`。
  for (Operation *op : tensorOps) {
    for (Operation *user : op->getUsers()) {
      if (user->getBlock() != &entry) {
        return op->emitOpError("tensor value is used inside a nested region; "
                               "loop/reduction lowering is required"),
               failure();
      }
    }
  }

  // 在最后一条张量操作（通常是 tt.store）的位置构造有界循环：
  //   scf.for %lane = 0 to BLOCK step 1 : i32 { ... }
  // 循环体代表任意一个 lane 的标量执行逻辑，编译期只需构造一次。
  Operation *anchor = tensorOps.back();
  Location loc = anchor->getLoc();
  OpBuilder builder(anchor);
  Type i32 = builder.getI32Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i32, 0);
  Value limit = arith::ConstantIntOp::create(builder, loc, i32, blockLen);
  Value step = arith::ConstantIntOp::create(builder, loc, i32, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, limit, step);

  // 保存“原张量 SSA 值 → 当前 lane 对应的标量 SSA 值”映射表。
  DenseMap<Value, Value> laneMap;
  auto mapValue = [&](Value v) -> Value {
    auto it = laneMap.find(v);
    return it != laneMap.end() ? it->second : v; // 标量值（如 pid * BLOCK 或基指针）直接复用
  };

  // 进入循环体（插在默认 scf.yield 之前），按原拓扑顺序逐条构造标量版 Op。
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  Value lane = loop.getInductionVar();

  for (Operation *op : tensorOps) {
    Location opLoc = op->getLoc();

    // 1. tt.make_range {start, end} -> start + lane（标量 i32）
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      Value val = lane;
      if (range.getStart() != 0) {
        Value start = arith::ConstantIntOp::create(builder, opLoc, i32, range.getStart());
        val = arith::AddIOp::create(builder, opLoc, start, lane);
      }
      laneMap[range.getResult()] = val;
      continue;
    }

    // 2. tt.splat %scalar -> 直接映射到原标量值，零开销消除广播
    if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      laneMap[splat.getResult()] = mapValue(splat.getSrc());
      continue;
    }

    // 3. arith.constant dense<v> -> 标量 arith.constant v
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = cast<DenseElementsAttr>(cst.getValue());
      auto scalarAttr = dense.getSplatValue<TypedAttr>();
      auto scalarCst = arith::ConstantOp::create(builder, opLoc, scalarAttr);
      laneMap[cst.getResult()] = scalarCst.getResult();
      continue;
    }

    // 4. tt.addptr %ptrs, %offs -> 标量 tt.addptr %base, %off
    //    随后会被第 2 章 2.4 节的 AddPtrLowering 自动转为 llvm.getelementptr！
    if (auto addptr = dyn_cast<tt::AddPtrOp>(op)) {
      Value ptr = mapValue(addptr.getPtr());
      Value off = mapValue(addptr.getOffset());
      auto scalarAddPtr = tt::AddPtrOp::create(builder, opLoc, ptr.getType(), ptr, off);
      laneMap[addptr.getResult()] = scalarAddPtr.getResult();
      continue;
    }

    // 5. tt.load %ptrs [, %mask [, %other]] -> 标量 tt.load
    //    随后会被第 2 章 2.4 节的 LoadLowering 自动包进 scf.if，绝不越界读！
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      Value ptr = mapValue(load.getPtr());
      Value mask = load.getMask() ? mapValue(load.getMask()) : Value();
      Value other = load.getOther() ? mapValue(load.getOther()) : Value();
      auto scalarLoad = tt::LoadOp::create(
          builder, opLoc, ptr, mask, other,
          load.getCachePolicy().value_or(Attribute()), load.getIsVolatile());
      laneMap[load.getResult()] = scalarLoad.getResult();
      continue;
    }

    // 6. tt.store %ptrs, %vals [, %mask] -> 标量 tt.store
    //    随后会被第 2 章 2.4 节的 StoreLowering 自动包进 scf.if 保护写回！
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      Value ptr = mapValue(store.getPtr());
      Value val = mapValue(store.getValue());
      Value mask = store.getMask() ? mapValue(store.getMask()) : Value();
      tt::StoreOp::create(builder, opLoc, ptr, val, mask,
                          store.getCachePolicy().value_or(Attribute()),
                          store.getIgnoreCta());
      continue;
    }

    // 7. 其余逐元素 arith（addi/subi/muli/addf/cmpi/cmpf/select 等）：
    //    通过 OperationState 按相同 Op 名与属性，把张量操作数/结果类型替换成标量元素类型。
    OperationState state(opLoc, op->getName());
    for (Value operand : op->getOperands())
      state.addOperands(mapValue(operand));
    for (Type resTy : op->getResultTypes()) {
      auto tensorTy = dyn_cast<RankedTensorType>(resTy);
      state.addTypes(tensorTy ? tensorTy.getElementType() : resTy);
    }
    state.addAttributes(op->getAttrs());
    Operation *scalarOp = builder.create(state);
    for (auto [oldRes, newRes] : llvm::zip(op->getResults(), scalarOp->getResults()))
      laneMap[oldRes] = newRes;
  }

  // 反向删除所有已被标量化替换的旧张量 Op（反向遍历保证先删使用者、再删定义者）。
  for (Operation *op : llvm::reverse(tensorOps))
    op->erase();

  return success();
}

} // namespace

LogicalResult scalarize1DBlocks(ModuleOp module) {
  for (tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if (failed(scalarizeFunc(func)))
      return failure();
  }
  return success();
}

} // namespace mlir::triton::coral
