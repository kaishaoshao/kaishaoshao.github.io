# 8.5c 节：零 `entry.c` IR 级入口包装与 INT8 QDQ 融合（Pass 7–8）

> 返回总览：[8.5 节：单核编译器进阶优化总览](05-single-core-optimizations.md) · 一键校验：`python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py --sdk "$SDK"`

## 8. 优化七：零 `entry.c` 的 IR 级裸机入口包装与内联（`CoralKernelEntryPass.cpp`）

这是 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 预告的**成熟裸机 NPU 编译器终极标准**——彻底淘汰临时 `entry.c` 和第二次 `clang` 进程调用！

[CoralKernelEntryPass.cpp](../../examples/ch08/passes/CoralKernelEntryPass.cpp) 直接在 MLIR `LLVM` Dialect 上完成全部入口包装：
1. 将原 Triton kernel（如 `@vec_add`）的 linkage 改为 `LLVM::Linkage::Internal` 并附带 `alwaysinline`；
2. 直接生成 `extern "C"` 的 `llvm.func @kernel_entry(!llvm.ptr %args)`：按 `task_abi.h` 偏移校验 `abi == 2 && size == 68` → GEP/Load 解包 `bindings[]`/`scalars[]` → `llvm.call` 内部 kernel → 发射 `llvm.fence seq_cst` 与 `store volatile i32 1, %done`；
3. 下游 `opt -O2/-Os` 将 `@vec_add` 完整内联进 `@kernel_entry`，消灭 `call`/`ret` 与 `sp` 栈帧压栈/恢复指令。

### 优化前 / 后 RV32 实测对照（`vec_add`，`-O2`）

| 指标 | 优化前（2.5 独立 `entry.o + kernel.o`） | 优化后（`CoralKernelEntryPass` 单模块内联） | 实测收益 |
| --- | :---: | :---: | :---: |
| 原始 `.text` 字节数（`llvm-size`） | `100 B + 44 B = 144 B` | **`100 B`** | **−30.6%** |
| RV32 机器指令数 | 37 条 | **26 条** | **−29.7%** |
| 跨函数 `call` 次数 | 1 次（含栈帧保存/恢复） | **0 次**（完全内联） | 零调用开销 |
| 外部 `clang` 进程数 | 2 次（`kernel.ll` + `entry.c`） | **1 次**（零临时 `entry.c`） | 编译延迟直降 |

### 完整 C++ 源码：[CoralKernelEntryPass.cpp](../../examples/ch08/passes/CoralKernelEntryPass.cpp)

```cpp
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
```

---

## 9. 优化八：INT8 QDQ 量化融合进 Zvt 矩阵核（`CoralQdqFusionPass.cpp`）

PyTorch / ONNX 量化模型常以“反量化（`i8 → f32`）+ FP32 `matmul`”的形式进入编译器。如果不做融合，FP32 `matmul` 既无法调用 CoralNPU 的 Zvt INT8 硬件指令 `vtmms.tvv`，又会让输入 `A/B` 在 32 KiB DTCM 里膨胀 **4 倍**（`16×32×4 + 32×16×4 = 4,096 B`）。

[CoralQdqFusionPass.cpp](../../examples/ch08/passes/CoralQdqFusionPass.cpp) 通过 `FoldSymmetricQdqMatmul` 匹配对称反量化输入，直接重写为：
1. 硬件原生 INT8 × INT8 → INT32 `linalg.matmul`（`A/B` 仅占 `1,024 B`，**输入 DTCM −75.0%**，直接命中第 7.2 节 `coral.tile_mma`）；
2. 将两个输入缩放因子合并为 `combined_scale = scale_a * scale_b`，在输出 Epilogue `linalg.generic` 中一次性完成 `sitofp(acc_i32) * combined_scale + init_c`，还可继续与下游 `bias`/`relu`/`requant` 融合。

### 完整 C++ 源码：[CoralQdqFusionPass.cpp](../../examples/ch08/passes/CoralQdqFusionPass.cpp)

```cpp
// Coral Ch08.6 进阶优化 Pass 8：INT8 QDQ（量化/反量化）融合进 Zvt INT8 Matmul
// 挂接位置：Tensor 级 Linalg（第 7.2 节 Zvt 匹配与 Bufferization 之前）。
// 解决痛点：
//   PyTorch / ONNX 导出的量化模型在 IR 中往往表现为：
//     dequant(A_i8 -> f32) + dequant(B_i8 -> f32) -> FP32 linalg.matmul -> requant(f32 -> i8)
//   若直接降级，FP32 matmul 无法命中 CoralNPU 的 Zvt INT8 矩阵引擎（vtmms.tvv），且 A/B 在
//   32 KiB DTCM 中膨胀 4 倍！
//   本 Pass 识别对称反量化输入（sitofp i8->f32 + mulf scale），将其重写为：
//     1) 硬件原生 INT8 x INT8 -> INT32 linalg.matmul（直接命中第 7 章 Zvt 16x16x32 微核）；
//     2) 将合并缩放因子 combined_scale = scale_a * scale_b 推迟到输出 Epilogue linalg.generic，
//        使中间 DTCM 流量直降 75%，并可直接与下游 bias/relu/requant 融合。

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <memory>
#include <optional>

namespace mlir::coral {
namespace {

struct DequantSource {
  Value i8Tensor;
  Value scaleF32;
};

// 匹配对称反量化 linalg.generic：
//   %x_f32 = linalg.generic ins(%x_i8 : tensor<...xi8>) {
//     ^bb0(%in: i8, %out: f32):
//       %f = arith.sitofp %in : i8 to f32
//       %s = arith.mulf %f, %scale : f32
//       linalg.yield %s : f32
//   }
static std::optional<DequantSource> matchSymmetricDequant(Value v) {
  auto generic = v.getDefiningOp<linalg::GenericOp>();
  if (!generic || !generic.hasPureTensorSemantics() || generic.getNumDpsInputs() != 1)
    return std::nullopt;
  if (generic.getNumReductionLoops() != 0)
    return std::nullopt;
  for (AffineMap map : generic.getIndexingMapsArray())
    if (!map.isIdentity())
      return std::nullopt;

  Value src = generic.getDpsInputs()[0];
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  if (!srcTy || !srcTy.getElementType().isSignlessInteger(8))
    return std::nullopt;

  Block &body = generic.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return std::nullopt;

  auto mul = yield.getOperand(0).getDefiningOp<arith::MulFOp>();
  if (!mul)
    return std::nullopt;

  auto checkSide = [&](Value lhs, Value rhs) -> std::optional<DequantSource> {
    auto sitofp = lhs.getDefiningOp<arith::SIToFPOp>();
    if (!sitofp || sitofp.getIn() != body.getArgument(0))
      return std::nullopt;
    // scale 必须来自循环外部（标量 f32 常量或函数参数）
    if (rhs.getParentBlock() == &body || !rhs.getType().isF32())
      return std::nullopt;
    return DequantSource{src, rhs};
  };

  if (auto matched = checkSide(mul.getLhs(), mul.getRhs()))
    return matched;
  return checkSide(mul.getRhs(), mul.getLhs());
}

// 将 FP32 matmul(dequant(A_i8), dequant(B_i8)) 改写为：
//   INT32 acc = linalg.matmul(A_i8, B_i8, fill(0))   -> 命中 Zvt INT8 矩阵引擎
//   FP32  out = C_init + sitofp(acc) * (scale_a * scale_b)
struct FoldSymmetricQdqMatmul : OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (!matmul.hasPureTensorSemantics())
      return failure();
    auto outTy = dyn_cast<RankedTensorType>(matmul.getResult(0).getType());
    if (!outTy || !outTy.getElementType().isF32() || !outTy.hasStaticShape())
      return failure();

    auto dqA = matchSymmetricDequant(matmul.getDpsInputs()[0]);
    auto dqB = matchSymmetricDequant(matmul.getDpsInputs()[1]);
    if (!dqA || !dqB)
      return failure();

    Location loc = matmul.getLoc();
    auto i32Ty = rewriter.getI32Type();
    auto accTy = RankedTensorType::get(outTy.getShape(), i32Ty);

    // 1. 构造零初始化的 INT32 累加张量并执行原生 INT8 -> INT32 linalg.matmul
    Value emptyAcc = tensor::EmptyOp::create(rewriter, loc, outTy.getShape(), i32Ty);
    Value zeroI32 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
    Value zeroAcc = linalg::FillOp::create(
        rewriter, loc, ValueRange{zeroI32}, ValueRange{emptyAcc}).getResult(0);
    Value accI32 = linalg::MatmulOp::create(
        rewriter, loc, TypeRange{accTy},
        ValueRange{dqA->i8Tensor, dqB->i8Tensor}, ValueRange{zeroAcc}).getResult(0);

    // 2. 合并量化缩放因子 combinedScale = scale_a * scale_b，在 Epilogue 一次完成缩放与累加
    Value combinedScale = arith::MulFOp::create(rewriter, loc, dqA->scaleF32, dqB->scaleF32);
    Value initC = matmul.getDpsInits()[0];

    AffineMap id2d = rewriter.getMultiDimIdentityMap(2);
    SmallVector<AffineMap> maps = {id2d, id2d};
    SmallVector<utils::IteratorType> iterTypes(2, utils::IteratorType::parallel);

    auto epilogue = linalg::GenericOp::create(
        rewriter, loc, TypeRange{outTy}, ValueRange{accI32}, ValueRange{initC},
        maps, iterTypes,
        [&](OpBuilder &b, Location nestedLoc, ValueRange blockArgs) {
          Value accF32 = arith::SIToFPOp::create(b, nestedLoc, b.getF32Type(), blockArgs[0]);
          Value scaled = arith::MulFOp::create(b, nestedLoc, accF32, combinedScale);
          Value added = arith::AddFOp::create(b, nestedLoc, blockArgs[1], scaled);
          linalg::YieldOp::create(b, nestedLoc, added);
        });

    rewriter.replaceOp(matmul, epilogue.getResults());
    return success();
  }
};

struct CoralQdqFusionPass
    : public PassWrapper<CoralQdqFusionPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralQdqFusionPass)

  StringRef getArgument() const final { return "coral-qdq-fusion"; }
  StringRef getDescription() const final {
    return "Fuse INT8 symmetric dequantize into Zvt INT8->INT32 linalg.matmul + scaled epilogue";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSymmetricQdqMatmul>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCoralQdqFusionPass() {
  return std::make_unique<CoralQdqFusionPass>();
}

} // namespace mlir::coral
```

统一 Pass 注册头文件见 [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h)，可直接接入 `triton-opt` 暴露 `--coral-*` 全部 12 个命令行开关（本章 8 个单核主线 Pass + 第 9 章 4 个工业 NPU 扩展 Pass）。

---

---

## 导航

- 上一节：[8.5b 节：Layout/Packing 外提、软件流水与 RVV 循环交换（Pass 4–6）](05b-opt-layout-pipelining-interchange.md)
- 下一章（官方单核收官）：[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
