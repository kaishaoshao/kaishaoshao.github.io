// Coral Ch08.6 优化 Pass 7：零 entry.c 的 IR 级裸机入口包装与内联（CoralKernelEntryPass）
// 挂接位置：第 2.5 / 5.6 节 LLVM Dialect 降级完成之后、导出文本 LLVM IR 之前。
// 兑现 2.5 节与 12.2 节提出的“成熟裸机 NPU 编译器终极标准”：
//   1) 将原始 Triton kernel（如 @vector_add）的 linkage 改为 Internal 并标注 alwaysinline，
//      供 LLVM opt -O2/-Os 将其完整内联进 @kernel_entry，彻底消掉一层 call/ret 栈帧（省 8 KiB ITCM）；
//   2) 直接在 LLVM Dialect 中生成 extern "C" 的 @kernel_entry(!llvm.ptr %args)：
//      - 校验 args->abi == 2 (offset 0) 且 args->size == 68 (offset 4)；
//      - 按原函数形参类型从 bindings[] (offset 36) / scalars[] (offset 48) 解包，可选追加 context；
//      - 调用内部 kernel；
//      - 发射 llvm.fence seq_cst（RV32 上对应 fence rw, rw）并 volatile 写 *(i32*)args->done = 1 (offset 64)。
//   收益：省掉临时 entry.c、省掉一次外部 clang 进程调用，并直接压缩最终 RV32 .text 字节数。

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>
#include <string>

namespace mlir::coral {
namespace {

// 与 coralnpu/experiments/multicore/device/task_abi.h (ABI v2) 严格一致的字节偏移：
// _Static_assert(sizeof(NcKernelArgs) == 68)
// offsetof(abi)=0, offsetof(size)=4, offsetof(bindings)=36, offsetof(scalars)=48, offsetof(done)=64
constexpr int32_t kAbiV2Magic = 2;
constexpr int32_t kAbiV2FrameBytes = 68;
constexpr int32_t kAbiV2BindingsOffset = 36;
constexpr int32_t kAbiV2ScalarsOffset = 48;
constexpr int32_t kAbiV2DoneOffset = 64;
constexpr unsigned kAbiV2MaxBindings = 3;
constexpr unsigned kAbiV2MaxScalars = 4;

// 在 %base_ptr 上按字节偏移 byteOffset 读取一个 32 位对齐的 i32 字段。
static Value loadI32Field(OpBuilder &builder, Location loc, Value basePtr, int32_t byteOffset) {
  auto i8Ty = builder.getI8Type();
  auto i32Ty = builder.getI32Type();
  auto ptrTy = LLVM::LLVMPointerType::get(builder.getContext());
  Value gep = LLVM::GEPOp::create(
      builder, loc, ptrTy, i8Ty, basePtr, ArrayRef<LLVM::GEPArg>{byteOffset});
  return LLVM::LoadOp::create(builder, loc, i32Ty, gep, /*alignment=*/4);
}

struct CoralKernelEntryPass
    : public PassWrapper<CoralKernelEntryPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralKernelEntryPass)

  std::string targetKernelName;
  bool withContext = true;

  CoralKernelEntryPass() = default;
  CoralKernelEntryPass(std::string kernelName, bool passContext)
      : targetKernelName(std::move(kernelName)), withContext(passContext) {}

  StringRef getArgument() const final { return "coral-kernel-entry"; }
  StringRef getDescription() const final {
    return "Wrap an LLVM-dialect Triton kernel in @kernel_entry(ptr %args) and internalize for inlining";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    Location loc = module.getLoc();

    // 若已存在 kernel_entry，不重复生成。
    if (module.lookupSymbol<LLVM::LLVMFuncOp>("kernel_entry"))
      return;

    // 定位目标公开 void 内核函数（指定名称优先，否则取第一个公开定义函数）。
    LLVM::LLVMFuncOp kernelFunc;
    if (!targetKernelName.empty()) {
      kernelFunc = module.lookupSymbol<LLVM::LLVMFuncOp>(targetKernelName);
    } else {
      for (auto fn : module.getOps<LLVM::LLVMFuncOp>()) {
        if (!fn.isExternal() && fn.getLinkage() == LLVM::Linkage::External) {
          kernelFunc = fn;
          break;
        }
      }
    }
    if (!kernelFunc)
      return;

    auto fnTy = kernelFunc.getFunctionType();
    if (!isa<LLVM::LLVMVoidType>(fnTy.getReturnType())) {
      kernelFunc.emitError("Coral kernel must return void");
      signalPassFailure();
      return;
    }

    // 1. 将原 kernel 内部化并标记 alwaysinline，使后续 LLVM opt 直接内联进 @kernel_entry！
    kernelFunc.setLinkage(LLVM::Linkage::Internal);
    kernelFunc->setAttr("passthrough",
                        ArrayAttr::get(ctx, {StringAttr::get(ctx, "alwaysinline")}));

    // 2. 在 Module 末尾创建 extern "C" void kernel_entry(const NcKernelArgs *args)
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    auto voidTy = LLVM::LLVMVoidType::get(ctx);
    auto i32Ty = IntegerType::get(ctx, 32);
    auto entryFnTy = LLVM::LLVMFunctionType::get(voidTy, {ptrTy});

    OpBuilder builder(ctx);
    builder.setInsertionPointToEnd(module.getBody());
    auto entryFunc = LLVM::LLVMFuncOp::create(
        builder, loc, "kernel_entry", entryFnTy, LLVM::Linkage::External);

    Block *entryBlock = entryFunc.addEntryBlock(builder);
    Block *bodyBlock = entryFunc.addBlock();
    Block *bailBlock = entryFunc.addBlock();

    Value argsPtr = entryBlock->getArgument(0);

    // 3. 入口校验：if (args->abi != 2 || args->size != 68) return;
    builder.setInsertionPointToEnd(entryBlock);
    Value abiVal = loadI32Field(builder, loc, argsPtr, /*byteOffset=*/0);
    Value sizeVal = loadI32Field(builder, loc, argsPtr, /*byteOffset=*/4);
    Value cAbi = LLVM::ConstantOp::create(builder, loc, i32Ty, kAbiV2Magic);
    Value cSize = LLVM::ConstantOp::create(builder, loc, i32Ty, kAbiV2FrameBytes);
    Value abiOk = LLVM::ICmpOp::create(builder, loc, LLVM::ICmpPredicate::eq, abiVal, cAbi);
    Value sizeOk = LLVM::ICmpOp::create(builder, loc, LLVM::ICmpPredicate::eq, sizeVal, cSize);
    Value valid = LLVM::AndOp::create(builder, loc, abiOk, sizeOk);
    LLVM::CondBrOp::create(builder, loc, valid, bodyBlock, bailBlock);

    // 4. 解包 ABI v2 bindings[] / scalars[] 并调用内部 kernel
    builder.setInsertionPointToEnd(bodyBlock);
    ArrayRef<Type> paramTypes = fnTy.getParams();
    unsigned userParamCount = paramTypes.size();
    if (withContext && userParamCount > 0 && isa<LLVM::LLVMPointerType>(paramTypes.back()))
      --userParamCount;

    SmallVector<Value> callArgs;
    callArgs.reserve(paramTypes.size());
    unsigned bindIdx = 0;
    unsigned scalarIdx = 0;

    for (unsigned i = 0; i < userParamCount; ++i) {
      Type pTy = paramTypes[i];
      if (isa<LLVM::LLVMPointerType>(pTy)) {
        if (bindIdx >= kAbiV2MaxBindings) {
          kernelFunc.emitError("NC_ABI_CAPACITY: ABI v2 allows at most 3 pointer bindings");
          signalPassFailure();
          return;
        }
        Value rawAddr = loadI32Field(
            builder, loc, argsPtr, kAbiV2BindingsOffset + static_cast<int32_t>(bindIdx * 4));
        Value devPtr = LLVM::IntToPtrOp::create(builder, loc, ptrTy, rawAddr);
        callArgs.push_back(devPtr);
        ++bindIdx;
      } else {
        if (scalarIdx >= kAbiV2MaxScalars) {
          kernelFunc.emitError("NC_ABI_CAPACITY: ABI v2 allows at most 4 scalar slots");
          signalPassFailure();
          return;
        }
        Value rawBits = loadI32Field(
            builder, loc, argsPtr, kAbiV2ScalarsOffset + static_cast<int32_t>(scalarIdx * 4));
        if (pTy.isF32()) {
          callArgs.push_back(LLVM::BitcastOp::create(builder, loc, pTy, rawBits));
        } else if (auto intTy = dyn_cast<IntegerType>(pTy); intTy && intTy.getWidth() < 32) {
          callArgs.push_back(LLVM::TruncOp::create(builder, loc, intTy, rawBits));
        } else {
          callArgs.push_back(rawBits);
        }
        ++scalarIdx;
      }
    }
    if (withContext && callArgs.size() < paramTypes.size())
      callArgs.push_back(argsPtr);

    LLVM::CallOp::create(builder, loc, kernelFunc, callArgs);

    // 5. 发射 fence seq_cst（RV32 下即 fence rw, rw）并 volatile 写 *(i32*)args->done = 1
    LLVM::FenceOp::create(builder, loc, LLVM::AtomicOrdering::seq_cst, "");
    Value doneAddr = loadI32Field(builder, loc, argsPtr, kAbiV2DoneOffset);
    Value donePtr = LLVM::IntToPtrOp::create(builder, loc, ptrTy, doneAddr);
    Value cOne = LLVM::ConstantOp::create(builder, loc, i32Ty, 1);
    LLVM::StoreOp::create(
        builder, loc, cOne, donePtr, /*alignment=*/4, /*isVolatile=*/true);
    LLVM::ReturnOp::create(builder, loc, ValueRange{});

    // 6. 校验失败直接返回，不执行 kernel 也不写 done = 1
    builder.setInsertionPointToEnd(bailBlock);
    LLVM::ReturnOp::create(builder, loc, ValueRange{});
  }
};

} // namespace

std::unique_ptr<Pass> createCoralKernelEntryPass(std::string targetKernelName = "",
                                                 bool withContext = true) {
  return std::make_unique<CoralKernelEntryPass>(std::move(targetKernelName), withContext);
}

} // namespace mlir::coral
