# 2.4 节：多类型标量访存、掩码与 SCF 控制流

## 1. 这节课做什么

以 [2.3 节](03-scalar-arithmetic.md)（提交 `3704741e997e67ffdb1c6bbb4fb8745ca25c68ac`）为起点，在同一个 `ConvertTritonCoralToLLVM` pass 中接通不同元素类型的标量指针、掩码访存、动态控制流和少量数学操作。本节验收到 LLVM IR 和 RV32 汇编。

| 新增能力 | Triton 源码写法 | 前端生成的 MLIR 方言 / Op | 本节降级方式 |
| --- | --- | --- | --- |
| **多标量类型与全局指针** | `*fp32`、`*i8`、`*i16`、`*i64`、`i1` | `!tt.ptr<f32>`、`f32`、`i8`、`i16`、`i64`、`i1` | `isSupportedScalarType()` + `isGlobalScalarPointer()` |
| **标量指针偏移** | `X + idx` | `tt.addptr %X, %idx : !tt.ptr<T>, i32` | 新增 `AddPtrLowering` → `LLVM::GEPOp` |
| **带 `mask/other` 的标量访存** | `tl.load(X + idx, mask=cond, other=0.0)` | `tt.load %p, %mask, %other` / `tt.store %p, %v, %mask` | 升级 `Load/StoreLowering`，用 `scf.if` 保护内存访问 |
| **标量 `arith`、部分 `math`、`scf` 与 `ub.poison`** | `- * / %`、`& \| ^ << >>`、`fp32`、`< ==`、`tl.where`、`x.to(...)`、`tl.sqrt`、`if / for / while` | `arith.*`、`math.*`、`scf.for`/`scf.if`/`scf.while`、`ub.poison` | 升级预检 + 接入上游 `ArithToLLVM`、`MathToLLVM`、`SCFToControlFlow`、`ControlFlowToLLVM`、`UBToLLVM` |

### 相对 2.3 基线（提交 `3704741e`）的变更清单

| 代码位置 | 相对 2.3 的处理方式 |
| --- | --- |
| `coralTriple`、`coralDataLayout`（大写 `-S128`）、`FuncLowering`、`ReturnLowering` | **原样沿用 2.1–2.3** |
| `isGlobalI32Pointer` | **升级替换**为 `isSupportedScalarType` + `isGlobalScalarPointer` |
| `LoadLowering`、`StoreLowering` | **升级扩展**：在保留 2.2 无掩码快路径的基础上，支持多标量类型与 `scf.if` 掩码保护 |
| 2.3 的 `module.walk`（仅限 `i32` 常量/加法） | **升级替换**为 `verifyScalarArithmeticAndMath(module)`（检查标量类型与算术约束，限定 `math` 操作） |
| `AddPtrLowering`、`overrideIndexBitwidth(32)`、`Math`/`SCF`/`CF`/`UB` 转换 | **2.4 新增** |

Triton 的 `ASTSource` 签名用 `"*fp32"`，对应的 TTIR 类型是 `!tt.ptr<f32>`。动态循环的前端中间形态可能出现 `ub.poison`。前端简化有时会消去它，因此动态求和用例以循环控制流和累加值为检查目标，同时保留 `UBToLLVM` 转换。

类型白名单允许 `i1/i8/i16/i32/i64/f32`。本节三个用例覆盖 `i1` 掩码、`i32` 循环与下标、FP32 访存和平方根。宽整数算术可能在 RV32 端需要编译器运行库，后面需要另做 ELF 链接与执行验证。

## 2. 修改现有 Coral 转换组件

三个文件都在 `triton-coral/third_party/coral/` 下。先改 `include/TritonCoralToLLVM/Passes.td` 和 `lib/TritonCoralToLLVM/CMakeLists.txt`，再改现有的 `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`。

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

下面是完整的转换文件。沿用 2.1–2.3 的函数、返回值和目标设置，在同一 pass 中增加指针、访存和控制流转换。若逐段修改，先对照两处访存入口的指针和选项检查，再补齐掩码分支。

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
    if (!ptrType || !isGlobalScalarPointer(ptrType))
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

    // 用 if 的结果替换 tt.load。后续规则把 SCF 降到 CF，再降到 LLVM。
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
    // 只创建 then block。先注册父 if，再插入子操作，最后显式添加 yield。
    auto ifOp = scf::IfOp::create(
        rewriter, loc, TypeRange{}, adaptor.getMask(),
        /*addThenBlock=*/true, /*addElseBlock=*/false);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      LLVM::StoreOp::create(
          rewriter, loc, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
      scf::YieldOp::create(rewriter, loc);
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
// - arith：用上游转换处理允许的标量类型，addi 仍要求无溢出标志以保留回绕语义。
// - math：开放 abs、sqrt、copysign 和 fma 的 LLVM 转换。目标指令在 llc 阶段验证。
//         exp/log/sin 等操作在第 8 章接入设备数学库。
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

掩码 load 的两个分支都用 `scf.yield` 传出同一个结果类型。真分支读内存，假分支返回 `other`。掩码 store 没有结果，使用显式添加 terminator 的 builder 重载。旧的 `withElseRegion=false` 重载会先向转换器登记隐式 `scf.yield`，同一轮 full conversion 会尝试在父 `scf.if` 之前降级它，导致整个 store 改写失败。

## 3. 增量编译并逐个验证

### A. 编译 C++ 并更新 Python 扩展

复用 [1.1 的构建目录](../ch01-skeleton/01-toolchain-discovery.md)。在已有 `build/coral-llvm24` 上一次性配置输出目录，之后修改 C++ 只需构建 `triton` target。当前输出目录已对准 `python/triton/_C` 时，从第二条命令开始。

```bash
cd "${CORAL_WORKSPACE:-$HOME/work/coral}/triton-coral"

cmake -S "$PWD" -B "$PWD/build/coral-llvm24" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY:PATH="$PWD/python/triton/_C"

cmake --build "$PWD/build/coral-llvm24" --target triton --parallel 4
```

Ninja 链接完成时，输出应指向 `python/triton/_C/libtriton.so`。只改 Python 测试时可以直接运行。新建 `build/coral-llvm24` 时需要先按 1.1 完成 SDK、虚拟环境和后端配置。

### B. 测试 `third_party/coral/unittest/L02/scalar_full.py`

用现有的 `scalar_full.py`。不带 `--case` 执行全部三个用例，带参数时只编译一个 kernel。先检查 LLVM IR，再保存 `/tmp/coral-ch02/<name>.ll`。

```python
import argparse
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def mask_offset_copy_f32(X, Y, idx, cond):
    value = tl.load(X + idx, mask=cond, other=0.0)
    tl.store(Y + idx, value, mask=cond)


@triton.jit
def scalar_sum_positive(X, Y, N):
    acc = 0
    for i in range(0, N):
        value = tl.load(X + i)
        if value > 0:
            acc += value
    tl.store(Y, acc)


@triton.jit
def scalar_hypot_f32(X, Y, Out):
    a = tl.load(X)
    b = tl.load(Y)
    tl.store(Out, tl.sqrt(a * a + b * b))


cases = {
    "mask_offset_copy_f32": (
        mask_offset_copy_f32,
        {"X": "*fp32", "Y": "*fp32", "idx": "i32", "cond": "i1"},
        ("getelementptr float", "br i1", "load float", "phi float", "store float"),
    ),
    "scalar_sum_positive": (
        scalar_sum_positive,
        {"X": "*i32", "Y": "*i32", "N": "i32"},
        ("icmp sgt i32", "phi i32"),
    ),
    "scalar_hypot_f32": (
        scalar_hypot_f32,
        {"X": "*fp32", "Y": "*fp32", "Out": "*fp32"},
        ("fmul float", "llvm.sqrt.f32"),
    ),
}

parser = argparse.ArgumentParser()
parser.add_argument("--case", choices=cases)
args = parser.parse_args()

target = GPUTarget("coral", "coral-rv32", 1)
out_dir = Path("/tmp/coral-ch02")
out_dir.mkdir(parents=True, exist_ok=True)

for name in (args.case,) if args.case else cases:
    fn, signature, expected = cases[name]
    compiled = triton.compile(ASTSource(fn, signature), target=target)
    llir = compiled.asm["llir"]
    for token in expected:
        assert token in llir, f"{name} missing {token!r}\n{llir}"
    (out_dir / f"{name}.ll").write_text(llir, encoding="utf-8")
    print(f"PASS: {name} LLVM IR verified")
```

### C. 回归 `third_party/coral/unittest/L02/2-4.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
sdk_bin="${LLVM_SYSPATH:-../coralnpu-compiler/out/llvm-zvt/install}/bin"

bash "$PWD/third_party/coral/unittest/L02/2-1.sh" > /dev/null
bash "$PWD/third_party/coral/unittest/L02/2-2.sh" > /dev/null
bash "$PWD/third_party/coral/unittest/L02/2-3.sh" > /dev/null
echo "PASS: 2.1 ~ 2.3 regression OK"

TRITON_ALWAYS_COMPILE=1 "$PWD/.venv/bin/python" "$PWD/third_party/coral/unittest/L02/scalar_full.py"

"$sdk_bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/scalar_hypot_f32.ll -o - | grep -wF fsqrt.s
```

从仓库根目录运行 `bash "$PWD/third_party/coral/unittest/L02/2-4.sh"`。预期旧回归通过、三个 kernel 各打印一条 `PASS`、最后显示 `fsqrt.s`。这是编译验证。真、假掩码的实际读写行为在 [2.6 仿真测试](06-single-core-execution.md) 中用空指针和输出断言进一步验证。

## 4. 用转换日志调试 2.4

### 第一步：只复现一个 kernel

在仓库根目录执行：

```bash
TRITON_ALWAYS_COMPILE=1 TRITON_LLVM_DEBUG_ONLY=dialect-conversion \
  "$PWD/.venv/bin/python" "$PWD/third_party/coral/unittest/L02/scalar_full.py" \
  --case mask_offset_copy_f32 > /tmp/coral-2.4.log 2>&1

rg -n 'Failure :|failed to legalize|: error:' /tmp/coral-2.4.log
```

这个开关在当前启用 LLVM assertions 的 SDK 下可显示 pattern 失败理由。单独运行 `--case scalar_hypot_f32` 可以检查无掩码 FP32 读写，用 `--case scalar_sum_positive` 可以核对 i32 循环。先看第一条具体的错误和该 op 的操作数类型，最后的 `PassManager::run failed` 表示整个转换已停止。

### 第二步：看 pattern 拒绝了输入，还是生成了非法操作

| 日志里的信号 | 对应的检查 |
| --- | --- |
| `0 compatible backends for target (coral)` | 看 `scalar_full.py` 是否在导入 Triton 前设置 `TRITON_BACKENDS_IN_TREE=1`。2.3 和 2.4 是两个 Python 进程。 |
| `Coral scalar arithmetic support i32 constant and unflagged addi` | `other=0.0` 生成合法的 `arith.constant ... : f32`。这条旧文案来自 2.3 的预检，先核对当前工作区和 Python 加载的扩展。 |
| `expected a global scalar i32 pointer` | 对照 TTIR 的 `!tt.ptr<f32>`，再看判断条件。`LoadLowering`、`StoreLowering` 都应使用 `isGlobalScalarPointer()`，诊断文字也应同步去掉 `i32`。 |
| `unsupported Coral scalar load options` 或同类 store 错误 | 检查入口是否沿用了 2.2 的 mask/other 拒绝条件。放行这两个操作数后，补齐 load 的 `then`（加载并 yield）和 `else`（yield `other`）。store 保留 cache policy 与 `ignore_cta` 检查。 |
| `failed to legalize generated operation 'scf.yield'` | 展开对应的 `StoreLowering` trace。若 `notifyOperationInserted` 的顺序是 `scf.yield → scf.if`，换成本文的显式 builder，使 `scf.if → llvm.store → scf.yield` 按顺序登记。 |
| `llc: Could not open … scalar_hypot_f32.ll` | 单跑平方根用例，看 `cases` 后是否实际调用了 `triton.compile`、LLVM IR 是否保存。旧回归的 PASS 只覆盖 2.1–2.3。 |

如果怀疑加载了旧库，在仓库根目录核对实际路径，再用诊断原文搜当前源码：

```bash
"$PWD/.venv/bin/python" -c 'from triton._C import libtriton; print(libtriton.__file__)'
rg -nF 'Coral scalar arithmetic support i32 constant and unflagged addi' \
  "$PWD/third_party/coral"
```

`TRITON_ALWAYS_COMPILE=1` 让当前进程重新编译 kernel，C++ 实现仍来自打印出的 `.so`。如果路径错了，回到本节的 CMake 输出配置。若指向正确的文件但该文件仍有旧诊断，重建 `triton` target 后再开新进程。

### 第三步：看生成的 LLVM IR

```bash
rg -n 'getelementptr|br i1|load float|phi float|store float' /tmp/coral-ch02/mask_offset_copy_f32.ll
```

沿 `br i1` 的目标标签读 IR。读内存的 `load float` 应在第一个真分支，假分支直接进入汇合块。汇合块的 `phi float` 从真分支取加载结果，从假分支取 `0.0`。继续看第二个条件分支，`store float` 应只位于真分支。可以在分支外计算地址，内存访问本身必须受掩码保护。

单个用例通过后，重跑 `2-4.sh` 做全节回归。下一节用这些 LLVM IR 接上裸机入口并链接静态 RV32 ELF。[2.5 裸机入口与 ELF](05-runtime-wrapper-and-elf.md)
