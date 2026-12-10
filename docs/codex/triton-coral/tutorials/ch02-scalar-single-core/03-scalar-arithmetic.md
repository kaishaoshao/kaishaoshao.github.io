# 2.3 节：标量算术：constexpr 常量与 i32 整数加法

## 1. 这节课做什么

接着 [2.2 节](02-scalar-load-store.md) 的标量拷贝，本节以真实提交 `3704741e997e67ffdb1c6bbb4fb8745ca25c68ac`（`[Coral] Lower scalar i32 constant and addi ops to RV32 LLVM IR`）为蓝本，实现 `tl.store(Y, tl.load(X) + DELTA)`，并补齐对应的单元测试脚本 `unittest/L02/scalar_add.py` 与 `unittest/L02/2-3.sh`。

- `DELTA: tl.constexpr` 在 Python 前端生成 TTIR 时直接内联成 `arith.constant`，**不会**出现在最终函数形参中（函数依然只有 `X` 和 `Y` 两个 `*i32` 指针参数）。
- `+` 生成 `arith.addi`，先经过一次标量 `i32` 白名单预检，再交给 MLIR 上游现成的 `ArithToLLVM` 转换库降成 `llvm.add`（LLVM IR 的 `add i32`，不含 `nsw`/`nuw`，保留 32 位补码回绕语义）。

### 相对 2.2 基线的改动总览（对应提交 `3704741e`）

| 文件（位于 `third_party/coral/`） | 角色 | 本节改动内容 |
| --- | --- | --- |
| `lib/TritonCoralToLLVM/CMakeLists.txt` | 修改 | 在 `LINK_LIBS` 追加 `MLIRArithDialect` 与 `MLIRArithToLLVM`。 |
| `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 修改 | 沿用 2.1/2.2 的 `FuncLowering`、`ReturnLowering`、`isGlobalI32Pointer`、`LoadLowering`、`StoreLowering`；新增 Arith 头文件、标量 `i32` 白名单预检与 `populateArithToLLVMConversionPatterns`。 |
| `unittest/L02/scalar_add.py` | 新增 | 编译 `scalar_add(X, Y, DELTA: tl.constexpr)`，打印 TTIR/LLIR 并保存到 `/tmp/coral-ch02/scalar_add.ll`。 |
| `unittest/L02/2-3.sh` | 新增 | 一键跑通 `scalar_add.py` → `llc` 生成 RV32 汇编/目标文件 → `llvm-objdump -d -M no-aliases` 核对机器码。 |

## 2. 核心代码实现（附逐行注释与 2.1–2.3 完整合并版）

### Step 1 更新 `lib/TritonCoralToLLVM/CMakeLists.txt`

在 2.2 的基础上增加 `MLIRArithDialect`（提供 `arith::ArithDialect` / `arith::ConstantOp` / `arith::AddIOp` 符号）和 `MLIRArithToLLVM`（提供 `arith::populateArithToLLVMConversionPatterns`）：

```cmake
add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
    TritonCoralConversionPassIncGen

  LINK_LIBS
    TritonIR
    MLIRArithDialect          # [2.3 新增] 提供 arith::ArithDialect / ConstantOp / AddIOp
    MLIRArithToLLVM           # [2.3 新增] 提供 arith::populateArithToLLVMConversionPatterns
    MLIRFuncToLLVM
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRTransforms
)
```

> 注：在提交 `3704741e` 中先加了 `MLIRArithToLLVM`（它传递依赖 `MLIRArithDialect` 也能链过），但在 `CMakeLists.txt` 中把直接 `#include` 的 `MLIRArithDialect` 显式写出来更规范，后续增量编译更稳妥。

### Step 2 完整版 `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`（2.1 + 2.2 + 2.3 合并）

下面给出 **2.3 完成时的完整文件**，每段都明确标注了 `[沿用 2.1]`、`[沿用 2.2]` 与 `[2.3 新增]`，方便直接对照你已提交的 `3704741e`：

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"     // [2.3 新增] arith::populateArithToLLVMConversionPatterns
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h" // [沿用 2.1] convertFuncOpToLLVMFuncOp
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"  // [沿用 2.1] LLVMConversionTarget
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"   // [沿用 2.1] LowerToLLVMOptions
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"     // [沿用 2.1] LLVMTypeConverter
#include "mlir/Dialect/Arith/IR/Arith.h"                  // [2.3 新增] arith::ArithDialect / ConstantOp / AddIOp
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"              // [沿用 2.1] LLVM::ReturnOp / LoadOp / StoreOp / LLVMPointerType
#include "mlir/IR/BuiltinOps.h"                           // [沿用 2.1] mlir::ModuleOp
#include "triton/Dialect/Triton/IR/Dialect.h"             // [沿用 2.1] tt::FuncOp / ReturnOp / LoadOp / StoreOp / PointerType
#include "llvm/IR/DataLayout.h"                           // [沿用 2.1] llvm::DataLayout

#include <optional>
#include <utility>

namespace mlir::triton::coral {
#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
#include "TritonCoralToLLVM/Passes.h.inc"

namespace tt = mlir::triton;

namespace {

// [沿用 2.1] 锁定 Coral SDK 的 RV32 ILP32 三元组与数据布局。
// 坑点检查：末尾必须是【大写 -S128】（表示 128-bit 自然栈对齐），
// 若在 3704741e 中误写成小写 -s128，请一并修正为 -S128。
constexpr llvm::StringLiteral coralTriple = "riscv32-unknown-unknown-elf";
constexpr llvm::StringLiteral coralDataLayout = "e-m:e-p:32:32-i64:64-n32-S128";

// [沿用 2.1] Pattern 1：将公开 void tt.func 降级为 llvm.func。
struct FuncLowering : OpConversionPattern<tt::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPublic() || op.isExternal() || !op.getResultTypes().empty())
      return rewriter.notifyMatchFailure(op, "expected a public void kernel");

    const auto &converter = *getTypeConverter<LLVMTypeConverter>();
    // 上游辅助函数按 converter 重写函数签名，并把函数体搬移进新 llvm.func。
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

// [沿用 2.2] 签名转换与访存 Pattern 共用这条约束：只接受全局地址空间的 *i32 指针。
bool isGlobalI32Pointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer && pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         pointer.getPointeeType().isInteger(32);
}

// [沿用 2.2] Pattern 3：无掩码标量 i32 读（tt.load -> llvm.load）。
struct LoadLowering : OpConversionPattern<tt::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getMask() || op.getOther() || op.getCachePolicy() || op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar load options");

    // 用转换后的不透明指针读取 i32；地址保守设为 1 字节对齐。
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        op, op.getResult().getType(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};

// [沿用 2.2] Pattern 4：无掩码标量 i32 写（tt.store -> llvm.store）。
struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getMask() || op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    // adaptor.getValue() / adaptor.getPtr() 已经自动重映射为转换后的 LLVM SSA 值。
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
        op, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};

struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();

    // [2.3 新增] 上游 ArithToLLVM 认识减法、浮点与张量等多种运算；
    // 本节先用 module.walk 把允许集合严格收敛在“标量 i32 常量 + 无溢出标志的 i32 加法”，
    // 2.4 节再统一升级为完整标量算术、浮点与控制流。
    WalkResult arithmetic = module.walk([](Operation *op) {
      if (op->getName().getDialectNamespace() !=
          arith::ArithDialect::getDialectNamespace())
        return WalkResult::advance();

      // 允许标量 i32 常量（如 DELTA=7 内联后生成的 arith.constant 7 : i32）。
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        if (constant.getType().isInteger(32))
          return WalkResult::advance();
      }

      // 允许普通 i32 加法（保留 32 位补码回绕语义，要求溢出标志为 none，不含 nsw/nuw）。
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (add.getType().isInteger(32) &&
            add.getOverflowFlags() == arith::IntegerOverflowFlags::none)
          return WalkResult::advance();
      }

      // 遇到未开放的 arith 操作：
      // 坑点检查：这里必须返回 WalkResult::interrupt()（不能写 advance()！），
      // 否则外层 arithmetic.wasInterrupted() 永远为 false，非法算子不会被拦截。
      op->emitOpError("Coral scalar arithmetic supports i32 constant and unflagged addi");
      return WalkResult::interrupt();
    });
    if (arithmetic.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    // [沿用 2.1] 配置 RV32 DataLayout 与类型转换器。
    LowerToLLVMOptions options(&context);
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    LLVMTypeConverter converter(&context, options);

    // [沿用 2.1/2.2] 全局 *i32 指针统一降成地址空间 0 的不透明 !llvm.ptr。
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalI32Pointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<tt::TritonDialect>();
    // [2.3 新增] 把 arith 方言也标为非法，确保通过预检的 constant/addi 必须全部降成 llvm 方言。
    target.addIllegalDialect<arith::ArithDialect>();

    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering, LoadLowering, StoreLowering>(
        converter, &context);
    // [2.3 新增] 注册上游 Arith->LLVM 转换规则，自动改写 arith.constant 与 arith.addi。
    arith::populateArithToLLVMConversionPatterns(converter, patterns);

    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // [沿用 2.1] 写回 RV32 target triple 与 data layout，供后续 llvm.to_module() 导出文本 IR。
    StringAttr triple = StringAttr::get(&context, coralTriple);
    StringAttr layout = StringAttr::get(&context, coralDataLayout);
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), triple);
    module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(), layout);
  }
};

} // namespace

} // namespace mlir::triton::coral
```

> **提交 `3704741e` 自检备忘**：如果你是从 `3704741e` 继续往 2.4 演进，进入 2.4 前请确认上面注释里标出的两处小修正已同步到你的本地仓库：
> 1. `coralDataLayout` 末尾使用大写 `-S128`（非 `-s128`）；
> 2. 预检报错分支返回 `WalkResult::interrupt()`（非 `WalkResult::advance()`）。

## 3. 单元测试与一键验证（对应 `unittest/L02/scalar_add.py` 与 `2-3.sh`）

本节验收在宿主完成（Triton 编译与宿主工具链检查），不启动 Coral 设备；执行与 ABI 验收见 [2.6 节](06-single-core-execution.md)。

### A. 编译测试脚本：`third_party/coral/unittest/L02/scalar_add.py`

与你提交 `3704741e` 保持完全一致的目录和写法（在脚本内设置 `TRITON_BACKENDS_IN_TREE=1`，打印 TTIR 与 LLIR，并保存 `/tmp/coral-ch02/scalar_add.ll`）：

```python
import os
from pathlib import Path

# Triton 在导入时发现后端，这里让它扫描当前源码树里的 Coral。
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    value = tl.load(X) + DELTA
    tl.store(Y, value)


# ASTSource 提供参数类型，constexprs 传入编译期常量 DELTA=7（可改为 -5 验证负立即数）。
source = ASTSource(
    scalar_add,
    {"X": "*i32", "Y": "*i32"},
    constexprs={"DELTA": 7},
)

target = GPUTarget("coral", "coral-rv32", 1)
compiled = triton.compile(source, target=target)
print("\n####################### ttir ##########################")
print(compiled.asm["ttir"])
print("\n####################### llir ##########################")
print(compiled.asm["llir"])

# 用 kernel 名保存 LLVM IR，下一步交给 llc 生成 RV32 汇编与目标文件。
llvm_ir = Path("/tmp/coral-ch02") / f"{compiled.metadata.name}.ll"
llvm_ir.parent.mkdir(parents=True, exist_ok=True)
llvm_ir.write_text(compiled.asm["llir"], encoding="utf-8")
print(f"Saved LLVM IR to {llvm_ir}")
```

### B. 一键验证脚本：`third_party/coral/unittest/L02/2-3.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

# 回到 Triton 仓库根目录，让虚拟环境和 SDK 的相对路径从同一处解析。
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."
sdk_bin="${LLVM_SYSPATH:-../coralnpu-compiler/out/llvm-zvt/install}/bin"
kernel=scalar_add

echo "------------ LLVM IR ------------"
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/${kernel}.py

echo "------------   ASM  ------------"
"$sdk_bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/${kernel}.ll -o /tmp/coral-ch02/${kernel}.s
cat /tmp/coral-ch02/${kernel}.s

echo "------------ OBJDUMP ------------"
"$sdk_bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=obj \
  /tmp/coral-ch02/${kernel}.ll -o /tmp/coral-ch02/${kernel}.o
# 关闭指令别名，从机器码确认 lw / addi / sw 与 ret 对应的 jalr。
"$sdk_bin/llvm-objdump" -d -M no-aliases /tmp/coral-ch02/${kernel}.o
```

### C. 运行与验收标准

```bash
./scripts/build-coral.sh
bash third_party/coral/unittest/L02/2-3.sh
```

验收要点：
1. **TTIR**：函数签名只有 `(%X: !tt.ptr<i32>, %Y: !tt.ptr<i32>)`，`DELTA` 已内联为 `%c7_i32 = arith.constant 7 : i32`。
2. **LLIR**：`define void @scalar_add(ptr %0, ptr %1)` 中出现 `add i32 %..., 7`（**无 `nsw`/`nuw`**）。
3. **RV32 汇编与反汇编**：看到 `lw` → `addi a0, a0, 7` → `sw` → `jalr zero, 0x0(ra)`；若把 `DELTA` 临时改成 `-5`，应看到 `addi a0, a0, -5`。

完成 2.3 后，下一节以这份 2.3 代码为直接基线做增量扩展，扩展标量类型和指针偏移，并接通带掩码的访存与 `scf` 控制流：[2.4 节：多类型标量访存、掩码与 SCF 控制流](04-full-scalar-and-scf.md)。
