# 2.4 节：扩展完整标量语法：多类型、指针偏移、标量 Mask 与 SCF 控制流

## 1. 这节课做什么

本节直接承接你已完成的 [2.3 节](03-scalar-arithmetic.md)（提交 `3704741e997e67ffdb1c6bbb4fb8745ca25c68ac`），**不推翻 2.1–2.3 的 Pass 架构**，而是在同一个 `ConvertTritonCoralToLLVM` Pass 上做一次完整增量升级，覆盖**全部 Triton 标量语法**：

| 新增能力 | Triton 源码写法 | 前端生成的 MLIR 方言 / Op | 本节降级方式 |
| --- | --- | --- | --- |
| **多标量类型与全局指针** | `*fp32`、`*i8`、`*i16`、`*i64`、`i1` | `!tt.ptr<f32>`、`f32`、`i8`、`i16`、`i64`、`i1` | `isSupportedScalarType()` + `isGlobalScalarPointer()` |
| **标量指针偏移** | `X + idx` | `tt.addptr %X, %idx : !tt.ptr<T>, i32` | 新增 `AddPtrLowering` → `LLVM::GEPOp` |
| **带 `mask/other` 的标量访存** | `tl.load(X + idx, mask=cond, other=0.0)` | `tt.load %p, %mask, %other` / `tt.store %p, %v, %mask` | 升级 `Load/StoreLowering`，用 `scf.if` 保护内存访问 |
| **全量标量 `arith` + 硬件 `math` + `scf` 循环分支 + `ub.poison`** | `- * / %`、`& \| ^ << >>`、`fp32`、`< ==`、`tl.where`、`x.to(...)`、`tl.sqrt`、`if / for / while` | `arith.*`、`math.*`、`scf.for`/`scf.if`/`scf.while`、`ub.poison` | 升级预检 + 接入上游 `ArithToLLVM`、`MathToLLVM`、`SCFToControlFlow`、`ControlFlowToLLVM`、`UBToLLVM` |

### 相对 2.3 基线（提交 `3704741e`）的变更清单

| 代码位置 | 相对 2.3 的处理方式 |
| --- | --- |
| `coralTriple`、`coralDataLayout`（大写 `-S128`）、`FuncLowering`、`ReturnLowering` | **原样沿用 2.1–2.3** |
| `isGlobalI32Pointer` | **升级替换**为 `isSupportedScalarType` + `isGlobalScalarPointer` |
| `LoadLowering`、`StoreLowering` | **升级扩展**：在保留 2.2 无掩码快路径的基础上，支持多标量类型与 `scf.if` 掩码保护 |
| 2.3 的 `module.walk`（仅限 `i32` 常量/加法） | **升级替换**为 `verifyScalarArithmeticAndMath(module)`（支持全部标量 `arith` 与硬件直出 `math`） |
| `AddPtrLowering`、`overrideIndexBitwidth(32)`、`Math`/`SCF`/`CF`/`UB` 转换 | **2.4 新增** |

> **两个实测避坑重点（非常重要！）**：
> 1. **Triton `ASTSource` 的浮点指针签名必须写 `"*fp32"`**，写成 `"*f32"` 会在 Python 前端直接抛 `KeyError: 'f32'`（生成的 MLIR IR 与 `get_function_signature()` 内部则使用 `*f32` / `f32`）。
> 2. **Triton 的 `for i in range(0, N):` 前端会自动生成一条 `%3 = ub.poison : i32`**（来自 `mlir::ub::UBDialect`）。必须接入 `UBToLLVM`（`ub::populateUBToLLVMConversionPatterns`），否则 `applyFullConversion` 会在 `ub.poison` 处直接失败！

## 2. 核心代码实现（完整可对照版，附逐行中文注释）

本节增量修改 3 个文件：`include/TritonCoralToLLVM/Passes.td`、`lib/TritonCoralToLLVM/CMakeLists.txt`、`lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`。

### Step 1 完整版 `include/TritonCoralToLLVM/Passes.td`

因为 `LoadLowering`/`StoreLowering` 会构造 `scf.if`，且 `SCFToControlFlow` 会产生中间方言 `cf`，需要在 `dependentDialects` 中追加 `SCFDialect` 与 `ControlFlowDialect`：

```tablegen
include "mlir/Pass/PassBase.td"

def ConvertTritonCoralToLLVM
    : Pass<"convert-triton-coral-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert scalar Coral TTIR to the LLVM dialect";
  // PassManager 运行前自动加载：
  // - LLVMDialect        [沿用 2.1] 最终目标方言
  // - SCFDialect         [2.4 新增] masked load/store 构造 scf.if 时需要
  // - ControlFlowDialect [2.4 新增] SCF 降到 LLVM 过程中的中间控制流方言
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
    "mlir::scf::SCFDialect",
    "mlir::cf::ControlFlowDialect"
  ];
}
```

### Step 2 完整版 `lib/TritonCoralToLLVM/CMakeLists.txt`

在 2.3 的 `LINK_LIBS` 基础上追加 `Math`、`SCF`、`ControlFlow`、`UB` 相关库（全部已在锁定 LLVM 24 SDK 中验证存在）：

```cmake
add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
    TritonCoralConversionPassIncGen

  LINK_LIBS
    TritonIR
    MLIRArithDialect          # [沿用 2.3] arith 方言定义
    MLIRArithToLLVM           # [沿用 2.3] arith -> llvm 转换
    MLIRMathDialect           # [2.4 新增] math::MathDialect / SqrtOp / AbsFOp 等
    MLIRMathToLLVM            # [2.4 新增] populateMathToLLVMConversionPatterns
    MLIRSCFDialect            # [2.4 新增] scf::IfOp / scf::ForOp / scf::YieldOp
    MLIRControlFlowDialect    # [2.4 新增] cf::ControlFlowDialect
    MLIRSCFToControlFlow      # [2.4 新增] populateSCFToControlFlowConversionPatterns
    MLIRControlFlowToLLVM     # [2.4 新增] cf::populateControlFlowToLLVMConversionPatterns
    MLIRUBDialect             # [2.4 新增] ub::UBDialect（Triton 循环前端生成的 ub.poison）
    MLIRUBToLLVM              # [2.4 新增] ub::populateUBToLLVMConversionPatterns
    MLIRFuncToLLVM
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRTransforms
)
```

### Step 3 完整合并版 `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`（2.1–2.3 + 2.4）

下面给出 **2.4 完成时的完整文件**（顶部比 2.3 新增 8 行头文件，完整保留 2.1–2.3 的 `FuncLowering`/`ReturnLowering`/TargetTriple/DataLayout，并已通过锁定 LLVM 24 `clang++ -std=c++20` 编译检查）：

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"             // [沿用 2.3] arith::populateArithToLLVMConversionPatterns
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h" // [2.4 新增] cf::populateControlFlowToLLVMConversionPatterns
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"        // [沿用 2.1] convertFuncOpToLLVMFuncOp
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"         // [沿用 2.1] LLVMConversionTarget
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"          // [沿用 2.1] LowerToLLVMOptions
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"            // [沿用 2.1] LLVMTypeConverter
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"               // [2.4 新增] populateMathToLLVMConversionPatterns
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"   // [2.4 新增] populateSCFToControlFlowConversionPatterns
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"                   // [2.4 新增] ub::populateUBToLLVMConversionPatterns
#include "mlir/Dialect/Arith/IR/Arith.h"                         // [沿用 2.3] arith::ArithDialect / AddIOp
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"             // [2.4 新增] cf::ControlFlowDialect
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"                     // [沿用 2.1] LLVM::ReturnOp / LoadOp / StoreOp / GEPOp / ZeroOp
#include "mlir/Dialect/Math/IR/Math.h"                           // [2.4 新增] math::MathDialect / SqrtOp 等
#include "mlir/Dialect/SCF/IR/SCF.h"                             // [2.4 新增] scf::IfOp / YieldOp
#include "mlir/Dialect/UB/IR/UBOps.h"                            // [2.4 新增] ub::UBDialect
#include "mlir/IR/BuiltinOps.h"                                  // [沿用 2.1] mlir::ModuleOp
#include "triton/Dialect/Triton/IR/Dialect.h"                    // [沿用 2.1] tt::FuncOp / ReturnOp / AddPtrOp / LoadOp / StoreOp
#include "llvm/IR/DataLayout.h"                                  // [沿用 2.1] llvm::DataLayout

#include <optional>
#include <utility>

namespace mlir::triton::coral {
#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
#include "TritonCoralToLLVM/Passes.h.inc"

namespace tt = mlir::triton;

namespace {

// [沿用 2.1] 锁定 Coral SDK 的 RV32 ILP32 三元组与数据布局（注意末尾大写 -S128）。
constexpr llvm::StringLiteral coralTriple = "riscv32-unknown-unknown-elf";
constexpr llvm::StringLiteral coralDataLayout = "e-m:e-p:32:32-i64:64-n32-S128";

// [2.4 升级：替代 2.2 的 isGlobalI32Pointer]
// 判断一个类型是不是 RV32IMF 标量阶段支持的“纯标量值类型”：
// - i1（布尔/掩码）、i8/i16/i32/i64（整数）、f32（RV32F 单精度浮点）。
// - 明确排除 RankedTensorType（留给第 3/5 章）和 f16/bf16/f64（留给第 8 章）。
bool isSupportedScalarType(Type type) {
  if (auto intTy = dyn_cast<IntegerType>(type)) {
    unsigned width = intTy.getWidth();
    return width == 1 || width == 8 || width == 16 || width == 32 || width == 64;
  }
  return type.isF32();
}

// 指向受支持标量的全局地址空间指针（例如 !tt.ptr<i32>、!tt.ptr<f32>、!tt.ptr<i8>）。
bool isGlobalScalarPointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer &&
         pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         isSupportedScalarType(pointer.getPointeeType());
}

// [沿用 2.1] Pattern 1：将公开 void tt.func 降级为 llvm.func。
struct FuncLowering : OpConversionPattern<tt::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPublic() || op.isExternal() || !op.getResultTypes().empty())
      return rewriter.notifyMatchFailure(op, "expected a public void kernel");

    const auto &converter = *getTypeConverter<LLVMTypeConverter>();
    auto function = convertFuncOpToLLVMFuncOp(op, rewriter, converter);
    if (failed(function))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

// [沿用 2.1] Pattern 2：将空返回 tt.return 降级为 llvm.return。
struct ReturnLowering : OpConversionPattern<tt::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!adaptor.getOperands().empty())
      return rewriter.notifyMatchFailure(op, "expected a void return");

    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{});
    return success();
  }
};

// [2.4 新增] Pattern 3：将标量指针偏移 tt.addptr(%ptr, %offset) 改写为 llvm.getelementptr。
struct AddPtrLowering : OpConversionPattern<tt::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::AddPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // 必须从原始 op.getPtr() 读取带元素类型的 !tt.ptr<T>，
    // 因为 adaptor.getPtr() 已经是不透明指针 !llvm.ptr，不包含元素宽度信息。
    auto ptrType = dyn_cast<tt::PointerType>(op.getPtr().getType());
    if (!isGlobalScalarPointer(ptrType))
      return rewriter.notifyMatchFailure(op, "expected a global scalar pointer");

    // 偏移量必须是标量整数（如 i32/i64），不接受张量偏移。
    if (!isa<IntegerType>(op.getOffset().getType()))
      return rewriter.notifyMatchFailure(op, "expected a scalar integer offset");

    // 把元素类型（如 i32 / f32 / i8）映射为 LLVM 类型传给 GEP，
    // 让 GEP 自动按 offset * sizeof(elemType) 计算字节地址。
    Type elemType = getTypeConverter()->convertType(ptrType.getPointeeType());
    if (!elemType)
      return failure();

    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        op, adaptor.getPtr().getType(), elemType,
        adaptor.getPtr(), ValueRange{adaptor.getOffset()});
    return success();
  }
};

// [2.4 升级 2.2] Pattern 4：标量 LoadLowering（同时支持多类型、无 mask 与带 mask/other）。
struct LoadLowering : OpConversionPattern<tt::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalScalarPointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar pointer");
    if (op.getCachePolicy() || op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar load options");

    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType)
      return failure();

    // 路径 A：无 mask，完全沿用 2.2 的直接 llvm.load。
    if (!op.getMask()) {
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
          op, resultType, adaptor.getPtr(), /*alignment=*/1);
      return success();
    }

    // 路径 B：带 mask，必须把 llvm.load 放进 scf.if 的 then 分支保护起来！
    // 绝不能“先无条件 load 再用 select 选 other”，否则 mask=0 时会解引用非法地址导致崩溃。
    Location loc = op.getLoc();
    Value mask = adaptor.getMask();
    Value fallback = adaptor.getOther(); // 源码未提供 other 时为空 Value

    auto ifOp = scf::IfOp::create(
        rewriter, loc, TypeRange{resultType}, mask, /*withElseRegion=*/true);
    {
      // then 分支：只有 mask 为真时才真正访问内存。
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      Value loaded = LLVM::LoadOp::create(
          rewriter, loc, resultType, adaptor.getPtr(), /*alignment=*/1);
      scf::YieldOp::create(rewriter, loc, ValueRange{loaded});
    }
    {
      // else 分支：不碰内存，直接产出 other（若源码省略 other，返回确定性的 0 便于调试）。
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
      if (!fallback)
        fallback = LLVM::ZeroOp::create(rewriter, loc, resultType);
      scf::YieldOp::create(rewriter, loc, ValueRange{fallback});
    }

    // 用 scf.if 的结果替换原 tt.load；同轮的 SCFToControlFlow 会把 scf.if 继续降成 llvm.cond_br。
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

// [2.4 升级 2.2] Pattern 5：标量 StoreLowering（同时支持多类型、无 mask 与带 mask）。
struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalScalarPointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar pointer");
    if (op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    // 路径 A：无 mask，完全沿用 2.2 的直接 llvm.store。
    if (!op.getMask()) {
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
          op, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
      return success();
    }

    // 路径 B：带 mask，只在真分支执行 llvm.store（无返回值、无需 else 分支）。
    Location loc = op.getLoc();
    auto ifOp = scf::IfOp::create(
        rewriter, loc, adaptor.getMask(), /*withElseRegion=*/false);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      // 无结果 scf.if 默认自带空的 scf.yield，把 store 插在它前面即可。
      rewriter.setInsertionPoint(ifOp.getThenRegion().front().getTerminator());
      LLVM::StoreOp::create(
          rewriter, loc, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
    }

    rewriter.eraseOp(op);
    return success();
  }
};

// [2.4 升级 2.3] 检查某个 Op 的全部输入与输出类型是否都在本阶段支持的纯标量范围内。
bool hasOnlySupportedScalarTypes(Operation *op) {
  auto isLegalType = [](Type t) {
    return isSupportedScalarType(t) || isGlobalScalarPointer(t) || t.isIndex();
  };
  return llvm::all_of(op->getOperandTypes(), isLegalType) &&
         llvm::all_of(op->getResultTypes(), isLegalType);
}

// [2.4 升级 2.3] 预检整份 module 的 arith 与 math 操作：
// - arith：放宽到全部标量算术/比较/选择/转换，仍要求 addi 无溢出标志（保留回绕语义）；
// - math ：只开放能直接降成 LLVM intrinsic / RV32F 硬件指令（如 fsqrt.s）的操作，
//          exp/log/sin 等超越函数留到第 8 章单独接设备数学库。
LogicalResult verifyScalarArithmeticAndMath(ModuleOp module) {
  WalkResult walk = module.walk([](Operation *op) {
    StringRef dialect = op->getName().getDialectNamespace();

    if (dialect == arith::ArithDialect::getDialectNamespace()) {
      if (!hasOnlySupportedScalarTypes(op)) {
        op->emitOpError("Coral scalar pass only supports i1/i8/i16/i32/i64/f32 scalar arith ops");
        return WalkResult::interrupt();
      }
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none) {
          op->emitOpError("Coral scalar addi requires wrap-around (no nsw/nuw flags)");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    }

    if (dialect == math::MathDialect::getDialectNamespace()) {
      if (!hasOnlySupportedScalarTypes(op)) {
        op->emitOpError("Coral scalar math only supports scalar types");
        return WalkResult::interrupt();
      }
      bool isHardwareDirect = isa<math::AbsIOp, math::AbsFOp, math::SqrtOp,
                                  math::CopySignOp, math::FmaOp>(op);
      if (!isHardwareDirect) {
        op->emitOpError("transcendental math op requires device math library (see Chapter 8)");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }

    return WalkResult::advance();
  });
  return walk.wasInterrupted() ? failure() : success();
}

struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();

    // 1. [2.4 升级] 标量范围预检（替代 2.3 的 i32-only walk）。
    if (failed(verifyScalarArithmeticAndMath(module))) {
      signalPassFailure();
      return;
    }

    // 2. [沿用 2.1 + 2.4 新增 overrideIndexBitwidth]
    //    绑定 RV32 DataLayout 并强制 index 位宽为 32 位，
    //    防止循环计数或步长被 MLIR 默认降成 64 位 i64。
    LowerToLLVMOptions options(&context);
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(&context, options);

    // [2.4 升级] 全局受支持标量指针统一降成不透明 !llvm.ptr。
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalScalarPointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    // 3. [2.4 升级] 把全部源方言标为非法：tt、arith、math、scf、cf、ub 必须全部降成 llvm 方言。
    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<tt::TritonDialect,
                             arith::ArithDialect,
                             math::MathDialect,
                             scf::SCFDialect,
                             cf::ControlFlowDialect,
                             ub::UBDialect>();

    // 4. [2.4 升级] 注册全部标量与控制流转换 Pattern。
    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering,
                 AddPtrLowering, LoadLowering, StoreLowering>(converter, &context);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateSCFToControlFlowConversionPatterns(patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    // 处理 Triton 动态循环前端产生的 ub.poison（降成 llvm.mlir.poison）。
    ub::populateUBToLLVMConversionPatterns(converter, patterns);

    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // [沿用 2.1] 写回 RV32 target triple 与 data layout。
    StringAttr triple = StringAttr::get(&context, coralTriple);
    StringAttr layout = StringAttr::get(&context, coralDataLayout);
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), triple);
    module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(), layout);
  }
};

} // namespace

} // namespace mlir::triton::coral
```

## 3. 增量编译与全标量单元测试（沿用 `unittest/L02/` 规范）

### A. 测试脚本：`third_party/coral/unittest/L02/scalar_full_test.py`

与你现有的 `unittest/L02/scalar_add.py` 保持完全一致的风格（注意浮点指针签名使用实测合法的 **`"*fp32"`**）：

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


# 1. 带指针偏移与 mask/other 的 FP32 标量拷贝（验证 tt.addptr + scf.if + arith.constant f32）
@triton.jit
def masked_offset_copy_f32(X, Y, idx, cond):
    val = tl.load(X + idx, mask=cond, other=0.0)
    tl.store(Y + idx, val, mask=cond)


# 2. 动态 for 循环 + if 分支 + 指针偏移（验证 scf.for / scf.if / ub.poison / arith.cmpi）
@triton.jit(do_not_specialize=("N",))
def scalar_sum_positive(X, Y, N):
    acc = 0
    for i in range(0, N):
        v = tl.load(X + i)
        if v > 0:
            acc = acc + v
    tl.store(Y, acc)


# 3. FP32 标量算术 + 硬件 sqrt（验证 arith.mulf / arith.addf / math.sqrt -> fsqrt.s）
@triton.jit
def scalar_hypot_f32(X, Y, Out):
    a = tl.load(X)
    b = tl.load(Y)
    tl.store(Out, tl.sqrt(a * a + b * b))


target = GPUTarget("coral", "coral-rv32", 1)
out_dir = Path("/tmp/coral-ch02")
out_dir.mkdir(parents=True, exist_ok=True)

cases = [
    ("masked_offset_copy_f32", masked_offset_copy_f32,
     {"X": "*fp32", "Y": "*fp32", "idx": "i32", "cond": "i1"},
     ("getelementptr float", "phi float")),
    ("scalar_sum_positive", scalar_sum_positive,
     {"X": "*i32", "Y": "*i32", "N": "i32"},
     ("icmp sgt i32", "phi i32")),
    ("scalar_hypot_f32", scalar_hypot_f32,
     {"X": "*fp32", "Y": "*fp32", "Out": "*fp32"},
     ("fmul float", "llvm.sqrt.f32")),
]

for name, fn, sig, expected_tokens in cases:
    compiled = triton.compile(ASTSource(fn, sig), target=target)
    llir = compiled.asm["llir"]
    (out_dir / f"{name}.ll").write_text(llir, encoding="utf-8")
    for token in expected_tokens:
        assert token in llir, f"{name} missing {token!r}\n{llir}"
    print(f"PASS: {name} LLVM IR verified")
```

### B. 一键验证脚本：`third_party/coral/unittest/L02/2-4.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
sdk_bin="${LLVM_SYSPATH:-../coralnpu-compiler/out/llvm-zvt/install}/bin"

# 1. 先回归 2.1 ~ 2.3，确认旧标量用例完全兼容
bash third_party/coral/unittest/L02/2-1.sh > /dev/null
bash third_party/coral/unittest/L02/2-2.sh > /dev/null
bash third_party/coral/unittest/L02/2-3.sh > /dev/null
echo "PASS: 2.1 ~ 2.3 regression OK"

# 2. 运行 2.4 全标量语法测试
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/scalar_full_test.py

# 3. 用 llc 核对 RV32F 硬件平方根指令 fsqrt.s
"$sdk_bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/scalar_hypot_f32.ll -o - | grep -w fsqrt.s
```

```bash
./scripts/build-coral.sh
bash third_party/coral/unittest/L02/2-4.sh
```

三条 `PASS` 且汇编出现 `fsqrt.s`（同时 2.1–2.3 全部回归通过）即说明完整标量语法已经全部接通。下一节给标量内核套上裸机入口并生成静态 RV32 ELF：[2.5 裸机入口包装、ABI v2 绑定与静态 RV32 ELF](05-runtime-wrapper-and-elf.md)。
