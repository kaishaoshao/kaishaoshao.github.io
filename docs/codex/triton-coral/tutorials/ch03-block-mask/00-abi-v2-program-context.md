# 3.0 节：在 core0 接通运行时参数与逻辑坐标

## 1. 这节课做什么

开始前先跑通 2.5 的静态 RV32 ELF 检查。如果 `make_elf()` 仍返回 `dummy_elf`，先按 2.5 接通入口包装和链接。

在 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 中，我们已经建立了 `backend/entry_codegen.py`（带 `with_context` 开关）和 `metadata["coral_arg_kinds"]`。但第 2 章生成的标量 kernel 还无法读取逻辑坐标 `tl.program_id(axis)` 与 `tl.num_programs(axis)`。

本节直接基于 2.4/2.5 的代码做两步轻量增量升级（**不改字段名、不推翻 `entry_codegen.py`、完整保留 2.4 的全部标量类型支持**）：

| 改动位置 | 相对 2.4/2.5 的增量变动 |
| --- | --- |
| `third_party/coral/backend/compiler.py` | 把 2.5 `make_elf()` 中 `emit_entry(..., with_context=False)` 的这一行改为 `with_context=True`（把 ABI 帧指针作为隐藏末参传入 kernel）。 |
| `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 在 2.4 完整版上新增 `#include "mlir/Interfaces/FunctionInterfaces.h"`、`appendAbiContextArgument()` 与 `ContextFieldLowering`，接通 `tt.get_program_id`（偏移 word 2）与 `tt.get_num_programs`（偏移 word 5）。 |

> **对第 2 章 LLVM IR 签名的预期影响（重要）**：
> 从本节起，`appendAbiContextArgument()` 会给每个公开 void `tt.func` 的参数列表末尾追加一个隐藏的 ABI 帧指针（`!llvm.ptr`）。因此 `scalar_copy(X, Y)` / `scalar_add(X, Y)` 生成的 LLVM IR 签名会从 `(ptr %0, ptr %1)` 变为 `(ptr %0, ptr %1, ptr %2)`。
> - `2-1.sh` ~ `2-4.sh`（检查 IR/汇编与 `fsqrt.s`）和 `build_elf.py` 全部继续正常通过；
> - 因为 `make_elf()` 同步改为了 `with_context=True`，ELF 入口会自动把 `args` 传进最后一个参数，与新签名严格对齐。

## 2. 在 `backend/compiler.py` 打开 `with_context=True`

因为 2.5 已经统一走 `backend/entry_codegen.py` 并在 `make_ttir()` 记录了 `metadata["coral_arg_kinds"]`，本节在 `backend/compiler.py` 中只需要改 **`make_elf()` 里的 1 行**：

```python
      # [3.0 升级] 将 2.5 的 with_context=False 切换为 True，
      # 把 `const NcKernelArgs *args` 作为隐藏末参传给 kernel，与 appendAbiContextArgument() 严格对齐。
      entry_src = work / "entry.c"
      entry_src.write_text(
          emit_entry(name, kinds, version=2, with_context=True),
          encoding="utf-8",
      )
```

> `entry_codegen.py` 与链接命令均无需修改——2.5 已经同时兼容 MLIR `get_function_signature()` 返回的 `'*f32'` / `'f32'` 与 Triton 拼写 `'*fp32'` / `'fp32'`，并预留了 `with_context=True`。

## 3. 完整合并版 `TritonCoralToLLVM.cpp`（2.1–2.4 + 3.0，已通过 LLVM 24 编译验证）

> **两个实测避坑设计**：
> 1. **为什么用 `FunctionOpInterface` 而不是 `op->getParentRegion()->getParentOp()`？** 如果用户在 `if` 或 `for` 循环体内调用 `tl.program_id(0)`，直接父 Op 是 `scf.if` / `scf.for` 而不是函数；`op->template getParentOfType<FunctionOpInterface>()` 可以穿透任意层嵌套控制流，且同时兼容尚未转换的 `tt.func` 和已经转换的 `llvm.func`！
> 2. **为什么用 `getTypeConverter()->materializeTargetConversion(...)`？** `UnrealizedConversionCastOp` 是可变结果 Op，在 LLVM 24 中不能调用单结果版 `rewriter.createOrFold<UnrealizedConversionCastOp>`（会报编译错误）；通过 `materializeTargetConversion` 构造的类型桥接既能过编译，又会被 `applyFullConversion` 自动消解。

下面给出 **3.0 完成时的完整 `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`**（完整保留 2.1–2.4 全部标量代码，新增部分已用 `[3.0 新增]` 标出）：

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"             // [沿用 2.3]
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h" // [沿用 2.4]
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"        // [沿用 2.1]
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"         // [沿用 2.1]
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"          // [沿用 2.1]
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"            // [沿用 2.1]
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"               // [沿用 2.4]
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"   // [沿用 2.4]
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"                   // [沿用 2.4]
#include "mlir/Dialect/Arith/IR/Arith.h"                         // [沿用 2.3]
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"             // [沿用 2.4]
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"                     // [沿用 2.1]
#include "mlir/Dialect/Math/IR/Math.h"                           // [沿用 2.4]
#include "mlir/Dialect/SCF/IR/SCF.h"                             // [沿用 2.4]
#include "mlir/Dialect/UB/IR/UBOps.h"                            // [沿用 2.4]
#include "mlir/IR/BuiltinOps.h"                                  // [沿用 2.1]
#include "mlir/Interfaces/FunctionInterfaces.h"                  // [3.0 新增] FunctionOpInterface
#include "triton/Dialect/Triton/IR/Dialect.h"                    // [沿用 2.1]
#include "llvm/IR/DataLayout.h"                                  // [沿用 2.1]

#include <optional>
#include <utility>

namespace mlir::triton::coral {
#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
#include "TritonCoralToLLVM/Passes.h.inc"

namespace tt = mlir::triton;

namespace {

// [沿用 2.1] RV32 ILP32 目标三元组与数据布局（注意大写 -S128）。
constexpr llvm::StringLiteral coralTriple = "riscv32-unknown-unknown-elf";
constexpr llvm::StringLiteral coralDataLayout = "e-m:e-p:32:32-i64:64-n32-S128";

// [沿用 2.4] 标量值类型与全局标量指针检查。
bool isSupportedScalarType(Type type) {
  if (auto intTy = dyn_cast<IntegerType>(type)) {
    unsigned width = intTy.getWidth();
    return width == 1 || width == 8 || width == 16 || width == 32 || width == 64;
  }
  return type.isF32();
}

bool isGlobalScalarPointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer &&
         pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         isSupportedScalarType(pointer.getPointeeType());
}

// [沿用 2.1] Pattern 1：tt.func -> llvm.func。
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

// [沿用 2.1] Pattern 2：tt.return -> llvm.return。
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

// [沿用 2.4] Pattern 3：标量指针偏移 tt.addptr -> llvm.getelementptr。
struct AddPtrLowering : OpConversionPattern<tt::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::AddPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrType = dyn_cast<tt::PointerType>(op.getPtr().getType());
    if (!isGlobalScalarPointer(ptrType))
      return rewriter.notifyMatchFailure(op, "expected a global scalar pointer");
    if (!isa<IntegerType>(op.getOffset().getType()))
      return rewriter.notifyMatchFailure(op, "expected a scalar integer offset");

    Type elemType = getTypeConverter()->convertType(ptrType.getPointeeType());
    if (!elemType)
      return failure();

    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        op, adaptor.getPtr().getType(), elemType,
        adaptor.getPtr(), ValueRange{adaptor.getOffset()});
    return success();
  }
};

// [沿用 2.4] Pattern 4：标量 LoadLowering（支持多类型与 scf.if mask/other 保护）。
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

    if (!op.getMask()) {
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
          op, resultType, adaptor.getPtr(), /*alignment=*/1);
      return success();
    }

    Location loc = op.getLoc();
    Value mask = adaptor.getMask();
    Value fallback = adaptor.getOther();

    auto ifOp = scf::IfOp::create(
        rewriter, loc, TypeRange{resultType}, mask, /*withElseRegion=*/true);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      Value loaded = LLVM::LoadOp::create(
          rewriter, loc, resultType, adaptor.getPtr(), /*alignment=*/1);
      scf::YieldOp::create(rewriter, loc, ValueRange{loaded});
    }
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
      if (!fallback)
        fallback = LLVM::ZeroOp::create(rewriter, loc, resultType);
      scf::YieldOp::create(rewriter, loc, ValueRange{fallback});
    }

    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

// [沿用 2.4] Pattern 5：标量 StoreLowering（支持多类型与 scf.if mask 保护）。
struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalScalarPointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar pointer");
    if (op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    if (!op.getMask()) {
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
          op, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
      return success();
    }

    Location loc = op.getLoc();
    // 先插入父 scf.if，再在 then 块写入 store 和显式终结指令。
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

// [沿用 2.4] 标量 arith / math 范围预检。
bool hasOnlySupportedScalarTypes(Operation *op) {
  auto isLegalType = [](Type t) {
    return isSupportedScalarType(t) || isGlobalScalarPointer(t) || t.isIndex();
  };
  return llvm::all_of(op->getOperandTypes(), isLegalType) &&
         llvm::all_of(op->getResultTypes(), isLegalType);
}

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

// [3.0 新增] 前置步骤：在执行 Dialect Conversion 之前，为每个公开 void kernel 的末尾追加
// 一个隐藏的 ABI context 参数（类型先写 !tt.ptr<i32>，后续 LLVMTypeConverter 会自动转成 !llvm.ptr）。
// 好处：
//   1. 与 entry_codegen.py（with_context=True）传入的最后一个参数 `const NcKernelArgs *args` 严格对齐；
//   2. 彻底避免 ContextFieldLowering 与 FuncLowering 之间的遍历顺序竞态。
LogicalResult appendAbiContextArgument(ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  auto ctxPtrTy = tt::PointerType::get(IntegerType::get(ctx, 32), tt::PtrAddrSpace::Global);
  for (tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if (!func.isPublic() || func.isExternal() || !func.getResultTypes().empty())
      continue;
    if (failed(func.insertArgument(func.getNumArguments(), ctxPtrTy,
                                   DictionaryAttr{}, func.getLoc())))
      return failure();
  }
  return success();
}

// [3.0 新增] Pattern 6：把 tt.get_program_id (firstWord=2) 和 tt.get_num_programs (firstWord=5)
// 映射为从隐藏 ABI context 指针按 32 位字偏移读取的 llvm.load。
//
// 偏移对照（见 1.2 节 NcKernelArgs 结构体）：
//   word 0 (byte  0): abi
//   word 1 (byte  4): size
//   word 2..4 (byte  8..16): program_id[0..2]  --> firstWord = 2
//   word 5..7 (byte 20..28): grid[0..2]        --> firstWord = 5
template <typename Op, int firstWord>
struct ContextFieldLowering : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  using typename OpConversionPattern<Op>::OpAdaptor;

  LogicalResult
  matchAndRewrite(Op op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // 使用 FunctionOpInterface 向上查找外层函数：
    // 1) 即使 tl.program_id() 写在 if/for 循环内部也能正确找到函数；
    // 2) 同时兼容尚未转换的 tt.func 和已转换的 llvm.func。
    auto func = op->template getParentOfType<FunctionOpInterface>();
    if (!func || func.getFunctionBody().empty())
      return rewriter.notifyMatchFailure(op, "expected op inside a function");

    Block &entryBlock = func.getFunctionBody().front();
    if (entryBlock.getNumArguments() == 0)
      return rewriter.notifyMatchFailure(op, "missing ABI context argument");
    Value context = entryBlock.getArguments().back();

    // 校验坐标轴：Triton 逻辑 Grid 仅包含 x(0), y(1), z(2)。
    const int axis = static_cast<int>(op.getAxis());
    if (axis < 0 || axis > 2)
      return rewriter.notifyMatchFailure(op, "expected axis in [0, 2]");

    auto i32 = rewriter.getI32Type();
    auto llvmPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext());

    // 若外层 tt.func 尚未被 FuncLowering 改写，context 仍是 !tt.ptr<i32>；
    // 通过标准 TypeConverter::materializeTargetConversion 桥接为 !llvm.ptr，
    // Dialect Conversion 结束时会自动消解掉临时类型转换。
    if (!isa<LLVM::LLVMPointerType>(context.getType())) {
      context = this->getTypeConverter()->materializeTargetConversion(
          rewriter, op.getLoc(), llvmPtrTy, context);
      if (!context)
        return failure();
    }

    // 生成 llvm.getelementptr %ctx[firstWord + axis]（按 i32 步长自动乘 4 字节），
    // 再按 4 字节对齐读取对应的 uint32_t 字段（NcKernelArgs 保证 4 字节对齐）。
    auto addr = LLVM::GEPOp::create(rewriter, op.getLoc(), llvmPtrTy, i32, context,
                                    ArrayRef<LLVM::GEPArg>{firstWord + axis});
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, i32, addr.getResult(), /*alignment=*/4);
    return success();
  }
};

struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();

    // 1. [沿用 2.4] 标量范围预检。
    if (failed(verifyScalarArithmeticAndMath(module))) {
      signalPassFailure();
      return;
    }

    // 2. [3.0 新增] 为所有公开 kernel 追加隐藏 ABI context 指针参数。
    if (failed(appendAbiContextArgument(module))) {
      signalPassFailure();
      return;
    }

    // 3. [沿用 2.4] RV32 DataLayout + 32-bit index + 标量指针转换。
    LowerToLLVMOptions options(&context);
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(&context, options);

    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalScalarPointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<tt::TritonDialect,
                             arith::ArithDialect,
                             math::MathDialect,
                             scf::SCFDialect,
                             cf::ControlFlowDialect,
                             ub::UBDialect>();

    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering,
                 AddPtrLowering, LoadLowering, StoreLowering>(converter, &context);
    // [3.0 新增] 注册逻辑坐标与 Grid 尺寸降级规则。
    patterns.add<ContextFieldLowering<tt::GetProgramIdOp, 2>,
                 ContextFieldLowering<tt::GetNumProgramsOp, 5>>(converter, &context);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateSCFToControlFlowConversionPatterns(patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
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

## 4. 用真实 Triton Kernel 在 Coral RTL 上端到端跑通坐标读取

```bash
cmake --build build/coral-llvm24 --target triton --parallel 4
```

执行 `mkdir -p third_party/coral/unittest/L03`，把下面存为 `third_party/coral/unittest/L03/pid_only.py` 并运行。脚本不仅检查生成的 LLVM IR，还直接复用 2.6 的 `rtl_transport.py` 在真实 `coral-rvv-sim` RTL 上以 `program_id=(2, 0, 0), num_programs=(7, 1, 1)` 实跑并回读结果：

```python
import os
import struct
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource


@triton.jit
def pid_only(Y):
    # 读取逻辑 program_id(0)（偏移 8 字节）和 num_programs(0)（偏移 20 字节）并写入 Y。
    tl.store(Y, tl.program_id(0) + tl.num_programs(0) * 100)


source = ASTSource(pid_only, {"Y": "*i32"})
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
llir = compiled.asm["llir"]
elf = compiled.asm["elf"]

# 1. 检查 LLVM IR 签名与偏移读取
assert "define void @pid_only(ptr %0, ptr %1)" in llir
for word in (2, 5):
    assert f"getelementptr i32, ptr %1, i32 {word}" in llir
assert elf.startswith(b"\x7fELF")

out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "pid_only.ll").write_text(llir, encoding="utf-8")
(out_dir / "pid_only.elf").write_bytes(elf)

# 2. 直接在真实 Coral RTL (coral-rvv-sim) 上执行并回读硬件结果！
for pid_x, grid_x in ((0, 1), (2, 7), (4, 5)):
    res = run_abi_v2_elf(
        elf,
        bindings=[IO_BASE_ADDR],
        io_payload=struct.pack("<i", -1),
        program_id=(pid_x, 0, 0),
        num_programs=(grid_x, 1, 1),
    )
    (y,) = res.read_struct(IO_BASE_ADDR, "<i")
    expected = pid_x + grid_x * 100
    assert res.done == 1 and y == expected, (pid_x, grid_x, res.done, y)
    print(f"PASS pid_only(pid={pid_x}, grid={grid_x}): y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")
```

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/pid_only.py
```

预期输出（真实 `coral-rvv-sim` Verilator RTL 实测）：

```text
PASS pid_only(pid=0, grid=1): y=100, done=1, insns=44, cycles=84
PASS pid_only(pid=2, grid=7): y=702, done=1, insns=44, cycles=84
PASS pid_only(pid=4, grid=5): y=504, done=1, insns=44, cycles=84
```

> **常见踩坑排查**：如果 `done=1` 但回读 `y` 是随机大数（而不是 `100` / `702` / `504`），请立刻用 `llvm-objdump -d /tmp/coral-ch03/pid_only.elf` 检查 `<kernel_entry>` 调用 `<pid_only>` 前是否把 `args` 传进了寄存器 `a1`——最常见原因是忘了把 `backend/compiler.py` 第 2 节中的 `with_context=False` 改成 `with_context=True`！

下一节实现一维 Block 与 Mask 降级并直接在 RTL 上跑通真正的 `vector_add`：[3.1 将规则 block 降低成有界循环](01-vector-add-loop.md)。
