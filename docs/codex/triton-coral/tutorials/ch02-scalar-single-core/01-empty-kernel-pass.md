# 2.1 节：空 kernel 的 LLVM 降级与编译接入

## 1. 这节课做什么

**S1-01a**。把已能生成 TTIR 的 `empty_kernel(X, Y)` 接到现有的 `CoralBackend.make_llir()`。函数签名、两个全局 `*i32` 参数和空返回走 `tt.func / tt.return → LLVM 方言 → RV32 LLVM IR`。做完后，`scalar_copy` 会在 `tt.load` 处报未合法化，2.2 节再实现访存。

这是当前第一项实际降低工作。开始前用 [1.3 节](../ch01-skeleton/03-frontend-options.md) 在你正在改的 checkout 生成 5 份 TTIR。在 WSL 尚未补齐选项时先完成 1.3 的两处 Python 修改。

本节改动集中在 `triton-coral/third_party/coral/`。如果已有空的 `TritonCoralToLLVM.h` 和 `TritonCoralToLLVM.cpp`，直接填进去。接好 A 的原生 pass、Python 绑定和 B 的 `make_llir()` 后，直接编译 `empty_kernel` 验收函数转换。`scalar_copy` 在本节是负例，在 2.2 才成为正例。

## 2. 核心代码实现

### A. 构建原生转换库

先让转换独立通过，下一步再接入 `make_llir`。以下路径均相对于 `third_party/coral/`。

| 文件 | 改动 |
| --- | --- |
| `include/TritonCoralToLLVM/Passes.td` | 新建，声明 pass 名称和依赖方言。 |
| `include/TritonCoralToLLVM/TritonCoralToLLVM.h` | 填入完整头文件，公开生成的 factory 声明。 |
| `include/TritonCoralToLLVM/CMakeLists.txt` | 新建，在 build 目录生成 `Passes.h.inc`。 |
| `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 填入完整 pass，实现类型转换、改写和合法性检查。 |
| `lib/TritonCoralToLLVM/CMakeLists.txt` | 新建，编译该转换库并声明依赖。 |
| `CMakeLists.txt`、`triton_coral.cc` | 修改现有文件，接通组件构建和 binding。 |

#### 声明和生成 pass

`include/TritonCoralToLLVM/Passes.td` 内容如下。

```tablegen
include "mlir/Pass/PassBase.td"

def ConvertTritonCoralToLLVM
    : Pass<"convert-triton-coral-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert scalar Coral TTIR to the LLVM dialect";
  // 声明本 pass 需要的 LLVM 方言，PassManager 会在运行前加载它。
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}
```

`include/TritonCoralToLLVM/TritonCoralToLLVM.h` 内容如下。

```cpp
#ifndef TRITON_CORAL_TO_LLVM_H
#define TRITON_CORAL_TO_LLVM_H

#include "mlir/Pass/Pass.h"

namespace mlir::triton::coral {

// 公开 TableGen 生成的 factory 声明，供 Python 绑定调用。
#define GEN_PASS_DECL
#include "TritonCoralToLLVM/Passes.h.inc"

} // namespace mlir::triton::coral

#endif // TRITON_CORAL_TO_LLVM_H
```

`include/TritonCoralToLLVM/CMakeLists.txt` 内容如下。

```cmake
set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls --name TritonCoralToLLVM)
add_public_tablegen_target(TritonCoralConversionPassIncGen)
```

#### 实现转换

把下面的代码放进 `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`。

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"

#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/IR/DataLayout.h"

#include <optional>
#include <utility>

namespace mlir::triton::coral {

// 引入生成的 pass 基类，下面的实现负责实际改写。
#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
#include "TritonCoralToLLVM/Passes.h.inc"

namespace tt = mlir::triton;

namespace {

// This matches the locked Coral SDK for riscv32-unknown-elf, ILP32.
constexpr llvm::StringLiteral coralTriple = "riscv32-unknown-unknown-elf";
constexpr llvm::StringLiteral coralDataLayout = "e-m:e-p:32:32-i64:64-n32-S128";

struct FuncLowering : OpConversionPattern<tt::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPublic() || op.isExternal() || !op.getResultTypes().empty())
      return rewriter.notifyMatchFailure(op, "expected a public void kernel");

    const auto &converter = *getTypeConverter<LLVMTypeConverter>();
    // 复用 FuncToLLVM 改写参数类型，并将原函数体移到新函数。
    auto function = convertFuncOpToLLVMFuncOp(op, rewriter, converter);
    if (failed(function))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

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

struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();
    LowerToLLVMOptions options(&context);
    // MLIR 类型转换和后续 LLVM 导出采用同一 RV32 布局。
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    LLVMTypeConverter converter(&context, options);
    // 本节接受全局 i32 指针，降低后由 LLVM 的 opaque ptr 表示地址。
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (type.getAddressSpace() != tt::PtrAddrSpace::Global ||
          !type.getPointeeType().isInteger(32))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    // 留在 module 中的 TTIR 操作仍然非法，便于发现尚缺的 pattern。
    target.addIllegalDialect<tt::TritonDialect>();
    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering>(converter, &context);

    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    StringAttr triple = StringAttr::get(&context, coralTriple);
    StringAttr layout = StringAttr::get(&context, coralDataLayout);
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), triple);
    module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(), layout);
  }
};

} // namespace

} // namespace mlir::triton::coral
```

#### 接到 Coral 构建与绑定

`lib/TritonCoralToLLVM/CMakeLists.txt` 内容如下。`add_triton_library` 会按仓库的编译器库选项编译 pass，和当前 LLVM SDK 一样关闭 RTTI 和异常。

```cmake
add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
    TritonCoralConversionPassIncGen

  LINK_LIBS
    TritonIR
    MLIRFuncToLLVM
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRTransforms
)
```

`third_party/coral/CMakeLists.txt` 整体替换为下面的内容。公开头与生成头分别来自源码和构建目录。

```cmake
if(TRITON_BUILD_PYTHON_MODULE)
  include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
  include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
  add_subdirectory(include/TritonCoralToLLVM)
  add_subdirectory(lib/TritonCoralToLLVM)

  add_triton_plugin(TritonCoral
    ${CMAKE_CURRENT_SOURCE_DIR}/triton_coral.cc

    DEPENDS
      TritonCoralConversionPassIncGen

    LINK_LIBS
      TritonCoralToLLVM
  )
  target_link_libraries(TritonCoral PRIVATE Python3::Module nanobind-static)
endif()
```

在 `triton_coral.cc` 的 include 区添加下面两行。

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"
#include "mlir/Pass/PassManager.h"
```

在 `init_triton_coral` 末尾、`hello()` 注册之后插入下面三行。

```cpp
  m.def_submodule("passes").def("add_to_llvmir", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::coral::createConvertTritonCoralToLLVM());
  });
```

### B. 接入 make_llir

只替换 `backend/compiler.py` 的 `make_llir`。现有 `add_stages()` 已注册 `llir`。编译阶段通过 pass 得到 LLVM 方言，再由 `llvm.to_module()` 导出 LLVM IR 文本。编译好 A 的 C++ 扩展后，改好这里即可用第 4 节的空函数测试。

```python
  @staticmethod
  def make_llir(src, metadata, options):
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    # binding 将 C++ pass 加入流水线，pm.run 执行改写。
    coral.passes.add_to_llvmir(pm)
    pm.run(src, "coral_make_llir")

    # 将改写后的 LLVM 方言导出成 llc 可读取的文本。
    context = llvm.context()
    return str(llvm.to_module(src, context))
```

## 3. 解释说明与注释

- `convertFuncOpToLLVMFuncOp()` 使用类型转换器转换函数签名，将原函数体转移到 `llvm.func`。`ReturnLowering` 只转换没有值的 `tt.return`。上下文中的其他操作仍由各自的 pattern 处理。[Triton 函数转换](https://github.com/triton-lang/triton/blob/main/lib/Conversion/TritonGPUToLLVM/FuncOpToLLVM.cpp)
- `applyFullConversion()` 检查完整 module。合法的 TTIR 如果出现当前阶段未支持的操作，pass 会失败并报告源位置。[MLIR Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)
- `add_triton_library` 沿用 LLVM SDK 的编译设置关闭 RTTI 和异常。`triton_coral.cc` 只暴露添加 pass 的接口。TableGen 负责生成 factory 声明和 pass 基类，生成头位于构建目录。[MLIR Pass Infrastructure](https://mlir.llvm.org/docs/PassManagement/#declarative-pass-specification)
- 全局设备指针暂时映射到地址空间 0。模块上的 RV32 triple 和 ILP32 data layout 决定指针位宽与 ABI，后续链接与运行入口继续使用同一目标设置。

### 从调用入口追到转换结果

| 想确认什么 | 从哪行代码看起 |
| --- | --- |
| Python 能不能把 pass 加到流水线 | `coral.passes.add_to_llvmir(pm)` 进入 nanobind lambda，factory 创建 pass，`pm.addPass` 只登记。实际改写从 `pm.run` 开始。 |
| 原函数如何迁到 LLVM | `FuncLowering` 检查 public、定义和 void 返回，标准工具转换签名并接管函数体，随后删除旧函数。`ReturnLowering` 把函数体结尾改成 `llvm.return`。 |
| load 为什么在本节失败 | 合法性属于整份 module。`tt.load` 既属于非法源方言，又没有匹配的改写；即使外层函数可转换，pass 仍失败。 |
| 两种产物如何区分 | `pm.run` 后的 `src` 是 LLVM 方言 module。`compiled.asm["llir"]` 是 `llvm.to_module()` 导出的文本，可保存后交给 `opt` 或 `llc`。 |

如果 `createConvertTritonCoralToLLVM` 编译时找不到，先核对生成头与 CMake 的 `DEPENDS`。如果编译通过而 Python 报没有 `coral.passes`，先确认实际加载的 `triton._C.libtriton` 路径，再检查构建产物是否同步到该包。这个故障发生在 pass 运行之前。

## 4. 测试与验证代码

这章沿着同一个两指针 kernel 往下走。2.1 只看返回，2.2 加一读一写，2.3 再加一个常量。每次先看 IR 多了哪一条指令，后面才链接和启动 core0。

在 WSL 的 `triton-coral` 根目录执行。修改了 C++ 后先增量编译，后面只改测试 Python 时直接重跑。

```bash
./scripts/build-coral.sh
mkdir -p /tmp/coral-ch02
```

如果用的是独立构建目录，按 [1.1 固定工具链](../ch01-skeleton/01-toolchain-discovery.md) 的命令更新扩展。

### 直接编译 Triton 空函数

把下面存为 `/tmp/coral-ch02/empty.py`。函数体只有 `pass`。保留两个指针参数可以顺便验证签名转换，2.2 还会沿用这两个参数做拷贝。`triton.compile()` 从这段源码生成 TTIR，再经 Coral 的 `make_llir()` 调用 C++ pass。

```python
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def empty_kernel(X, Y):
    pass


# 先只验收两个指针的函数签名和 void 返回，编译时提供参数类型。
source = ASTSource(empty_kernel, {"X": "*i32", "Y": "*i32"})
target = GPUTarget("coral", "coral-rv32", 1)
compiled = triton.compile(source, target=target)
print(compiled.asm["ttir"])
print(compiled.asm["llir"])
# 用 kernel 名保存文本 LLVM IR，下一步把这个文件交给 llc。
Path(f"/tmp/coral-ch02/{compiled.metadata.name}.ll").write_text(compiled.asm["llir"])
```

```bash
TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1 .venv/bin/python /tmp/coral-ch02/empty.py
```

`TRITON_BACKENDS_IN_TREE` 让 Python 从源码树发现 Coral，`TRITON_ALWAYS_COMPILE` 让每次运行都走当前编译器。先在 TTIR 找到 `tt.return`，再看 `llir`。它应出现 `riscv32-unknown-unknown-elf` 和下列函数。参数编号可以不同。

```llvm
define void @empty_kernel(ptr %0, ptr %1) {
  ret void
}
```

如果只想检查空函数返回，2.1 也可以用无参的 `empty_kernel()`，并把 `ASTSource` 的签名设为 `{}`。后续沿用上面的两指针版本测试访存和 ABI。

想看到 C++ pass 刚转换完成的 LLVM 方言，可以在 `make_llir()` 的 `pm.run(...)` 后临时加一行 `print(src)`，再跑同一个 `empty.py`。这时会看到 `llvm.func`、`!llvm.ptr` 和 `llvm.return`。确认后删掉打印。

### 用 LLVM 生成 RISC-V 指令

跑完 `empty.py`，就有了 `/tmp/coral-ch02/empty_kernel.ll`。在 Triton 根目录直接用 Coral LLVM SDK 的 `llc` 生成汇编。

```bash
../coralnpu-compiler/out/llvm-zvt/install/bin/llc \
  -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/empty_kernel.ll -o /tmp/coral-ch02/empty_kernel.s
cat /tmp/coral-ch02/empty_kernel.s
```

`llc` 读取 `.ll` 中的 `riscv32` target triple 来选择 RISC-V 后端。`+m,+f` 对应本章的整数乘除和单精度浮点指令扩展，`ilp32` 是本章的调用 ABI。看 `empty_kernel:` 下方，应只有一条用于返回的 `ret` 指令。

再把 `-filetype=asm` 改成 `-filetype=obj`，让 LLVM 写出已经编码的目标文件。`-M no-aliases` 让反汇编器显示实际指令。

```bash
# 直接生成可重定位目标文件，再查看 ret 对应的机器码。
../coralnpu-compiler/out/llvm-zvt/install/bin/llc \
  -mattr=+m,+f -target-abi=ilp32 -filetype=obj \
  /tmp/coral-ch02/empty_kernel.ll -o /tmp/coral-ch02/empty_kernel.o
../coralnpu-compiler/out/llvm-zvt/install/bin/llvm-objdump \
  -d -M no-aliases /tmp/coral-ch02/empty_kernel.o
```

反汇编里会看到这条机器指令。

```text
00000000 <empty_kernel>:
       0: 00008067    jalr zero, 0x0(ra)
```

`00008067` 是编码，`jalr zero, 0x0(ra)` 跳回返回地址寄存器 `ra`。这里得到的是可重定位对象，2.5 会把 kernel 指令和启动入口链接进可运行的 ELF。

下一节在这两个指针之间加一次读写。还没实现访存时，那段代码会报 `failed to legalize operation 'tt.load'`。 [2.2 标量访存](02-scalar-load-store.md)
