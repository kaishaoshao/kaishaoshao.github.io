# 2.1 节：空 Kernel 的 LLVM 降级 Pass 与流水线接入

## 1. 这节课做什么

把已经能生成 TTIR 的空函数 `empty_kernel(X, Y)` 接入 `CoralBackend.make_llir()`，打通第一条完整的 **TTIR → MLIR LLVM 方言 → 文本 RV32 LLVM IR → RV32 机器码** 链路：

```text
@triton.jit empty_kernel(X, Y)
  ──▶ TTIR: tt.func public @empty_kernel(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) { tt.return }
  ──▶ C++ Pass (ConvertTritonCoralToLLVM): llvm.func @empty_kernel(!llvm.ptr, !llvm.ptr) { llvm.return }
  ──▶ llvm.to_module(): define void @empty_kernel(ptr %0, ptr %1) { ret void }
  ──▶ llc -mattr=+m,+f: jalr zero, 0x0(ra) (0x00008067)
```

开始前建议先读 [0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](../ch00-triton-ir/02-mlir-tablegen-and-passes.md)，并确认 [1.3 节](../ch01-skeleton/03-frontend-options.md) 已完成。做完本节后，`empty_kernel` 可以导出合法 RV32 LLVM IR；而带 `tl.load` 的 `scalar_copy` 会明确报 `failed to legalize operation 'tt.load'`，由 2.2 节接手实现。

## 2. 核心代码实现（附逐行注释）

本节改动全部位于 `triton-coral/third_party/coral/`：

| 文件 | 职责 |
| --- | --- |
| `include/TritonCoralToLLVM/Passes.td` | 用 TableGen 声明 Pass 名称、作用对象（`ModuleOp`）和依赖方言。 |
| `include/TritonCoralToLLVM/TritonCoralToLLVM.h` | 公开 TableGen 生成的工厂函数声明 `createConvertTritonCoralToLLVM()`。 |
| `include/TritonCoralToLLVM/CMakeLists.txt` | 调用 `mlir-tblgen` 在构建目录生成 `Passes.h.inc`。 |
| `lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 编写 `FuncLowering`、`ReturnLowering` 和 Pass 主体。 |
| `lib/TritonCoralToLLVM/CMakeLists.txt` | 把 C++ 源码编译成静态/对象库 `TritonCoralToLLVM`。 |
| `CMakeLists.txt`、`triton_coral.cc` | 把转换库接入插件构建，并用 `nanobind` 暴露给 Python。 |
| `backend/compiler.py` | 在 `make_llir()` 里调用 C++ Pass 并导出 LLVM IR 文本。 |

### A. 用 TableGen 声明并生成 Pass 框架

#### 1) `include/TritonCoralToLLVM/Passes.td`

```tablegen
// 引入 MLIR 官方 Pass 基类定义。
include "mlir/Pass/PassBase.td"

// 声明一个名为 ConvertTritonCoralToLLVM 的 Pass：
// - 第一个字符串是命令行标志名（供 triton-opt / mlir-opt 使用）；
// - 第二个字符串 "mlir::ModuleOp" 表示该 Pass 作用在整份模块（module）上，
//   因为我们需要改写模块里的函数签名并给 module 挂上 target triple / data layout。
def ConvertTritonCoralToLLVM
    : Pass<"convert-triton-coral-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert scalar Coral TTIR to the LLVM dialect";

  // 告诉 MLIR PassManager：运行本 Pass 前必须先加载 LLVMDialect，
  // 否则 Pass 内部创建 llvm.func / llvm.return 时会报方言未加载。
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}
```

#### 2) `include/TritonCoralToLLVM/TritonCoralToLLVM.h`

```cpp
#ifndef TRITON_CORAL_TO_LLVM_H
#define TRITON_CORAL_TO_LLVM_H

#include "mlir/Pass/Pass.h"

namespace mlir::triton::coral {

// 仅展开 Pass 的“声明”（即 std::unique_ptr<Pass> createConvertTritonCoralToLLVM()）。
// 外部文件（例如 triton_coral.cc）包含本头文件即可创建 Pass，而不需要看到内部实现细节。
#define GEN_PASS_DECL
#include "TritonCoralToLLVM/Passes.h.inc"

} // namespace mlir::triton::coral

#endif // TRITON_CORAL_TO_LLVM_H
```

#### 3) `include/TritonCoralToLLVM/CMakeLists.txt`

```cmake
# 指定 TableGen 的输入文件为当前目录的 Passes.td。
set(LLVM_TARGET_DEFINITIONS Passes.td)
# 调用 mlir-tblgen 生成构建目录下的 Passes.h.inc（含 DECL 和 DEF 两组宏）。
mlir_tablegen(Passes.h.inc -gen-pass-decls --name TritonCoralToLLVM)
# 注册一个公开构建目标名；凡是 #include "Passes.h.inc" 的库都必须 DEPENDS 它，
# 否则并行编译时可能在头文件还没生成前就开始编译 .cpp。
add_public_tablegen_target(TritonCoralConversionPassIncGen)
```

### B. 编写 C++ 转换 Pass：`lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h"

#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h" // convertFuncOpToLLVMFuncOp 工具函数
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"  // LLVMConversionTarget（默认将 LLVM 方言标为合法）
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"   // LowerToLLVMOptions（配置 DataLayout 等）
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"     // LLVMTypeConverter（类型映射中心）
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"              // LLVM::ReturnOp、LLVM::LLVMPointerType
#include "mlir/IR/BuiltinOps.h"                           // mlir::ModuleOp
#include "triton/Dialect/Triton/IR/Dialect.h"             // tt::FuncOp、tt::ReturnOp、tt::PointerType
#include "llvm/IR/DataLayout.h"                           // llvm::DataLayout 解析字符串

#include <optional>
#include <utility>

namespace mlir::triton::coral {

// 展开 TableGen 生成的 Pass 基类 impl::ConvertTritonCoralToLLVMBase<Derived>
// 以及工厂函数 createConvertTritonCoralToLLVM() 的定义。
#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM
#include "TritonCoralToLLVM/Passes.h.inc"

namespace tt = mlir::triton;

namespace {

// 目标三元组与数据布局，必须与锁定的 RV32 ILP32 Coral SDK 严格一致：
// - e       : 小端字节序（little-endian）
// - m:e     : ELF 符号修饰规则
// - p:32:32 : 指针宽度 32 bit，对齐 32 bit
// - i64:64  : 64 位整数按 64 bit 对齐
// - n32     : 原生整数寄存器宽度 32 bit
// - S128    : 栈自然对齐 128 bit（16 字节）—— 注意必须是大写 S！
constexpr llvm::StringLiteral coralTriple = "riscv32-unknown-unknown-elf";
constexpr llvm::StringLiteral coralDataLayout = "e-m:e-p:32:32-i64:64-n32-S128";

// Pattern 1：把 Triton 函数定义 tt.func 改写成 LLVM 方言函数 llvm.func。
struct FuncLowering : OpConversionPattern<tt::FuncOp> {
  // 继承构造函数，使 patterns.add<FuncLowering>(converter, &context) 可以自动绑定 TypeConverter。
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // 只接受公开的、带函数体（非外部声明）、且无返回值的 Triton kernel。
    // notifyMatchFailure 会在 MLIR 调试日志中记录可读的拒绝原因。
    if (!op.isPublic() || op.isExternal() || !op.getResultTypes().empty())
      return rewriter.notifyMatchFailure(op, "expected a public void kernel");

    // 取出本 Pass 注册的 LLVMTypeConverter，用来把参数类型（如 !tt.ptr<i32>）转为 !llvm.ptr。
    const auto &converter = *getTypeConverter<LLVMTypeConverter>();

    // MLIR 上游现成的工具函数：
    // 1) 按 converter 改写函数签名并创建新的 llvm.func；
    // 2) 把原 tt.func 的函数体（Region）原封不动迁移进新函数，并自动更新入口块参数类型。
    auto function = convertFuncOpToLLVMFuncOp(op, rewriter, converter);
    if (failed(function))
      return failure();

    // 函数体已迁走，删除旧的 tt.func。
    rewriter.eraseOp(op);
    return success();
  }
};

// Pattern 2：把 Triton 空返回 tt.return 改写成 llvm.return。
struct ReturnLowering : OpConversionPattern<tt::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // kernel 入口函数不能返回值；若出现带返回值的 tt.return 则拒绝。
    if (!adaptor.getOperands().empty())
      return rewriter.notifyMatchFailure(op, "expected a void return");

    // 用空的 llvm.return 原地替换旧的 tt.return。
    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{});
    return success();
  }
};

// Pass 主体：继承 TableGen 生成的基类，只需实现 runOnOperation()。
struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();

    // 1. 构造 LLVMTypeConverter，并显式绑定 RV32 DataLayout（决定指针位宽和对齐）。
    LowerToLLVMOptions options(&context);
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    LLVMTypeConverter converter(&context, options);

    // 2. 注册自定义类型转换规则：告诉 converter 如何处理 Triton 的指针类型 !tt.ptr<T>。
    //    返回 std::nullopt 表示“拒绝转换该类型”，从而触发诊断报错。
    //    本节先只开放全局地址空间的 i32 指针，2.2 节再扩展到全部标量类型。
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (type.getAddressSpace() != tt::PtrAddrSpace::Global ||
          !type.getPointeeType().isInteger(32))
        return std::nullopt;
      // LLVM 18+ 统一使用不透明指针 !llvm.ptr（地址空间 0）。
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    // 3. 配置合法性目标（ConversionTarget）：
    //    - LLVMConversionTarget 默认把所有 llvm.* 操作标记为合法；
    //    - builtin.module 容器本身必须标记为合法；
    //    - 把整个 tt（TritonDialect）标记为非法：只要转换后还残留任何 tt.* 操作
    //      （例如本节尚未实现的 tt.load），applyFullConversion 就会立刻失败报错。
    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<tt::TritonDialect>();

    // 4. 注册本 Pass 的改写规则集合。
    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering>(converter, &context);

    // 5. 执行全量转换（Full Conversion）。如果任何非法 Op 无法合法化，标记 Pass 失败。
    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // 6. 给整份 MLIR module 写上 LLVM 目标三元组和 DataLayout 属性。
    //    后续 llvm.to_module() 翻译成文本 LLVM IR 时，会自动把它们写成
    //    `target triple = ...` 和 `target datalayout = ...`，供 llc 识别为 RV32。
    StringAttr triple = StringAttr::get(&context, coralTriple);
    StringAttr layout = StringAttr::get(&context, coralDataLayout);
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), triple);
    module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(), layout);
  }
};

} // namespace

} // namespace mlir::triton::coral
```

### C. 接入 CMake 构建与 `nanobind` Python 绑定

#### 1) `lib/TritonCoralToLLVM/CMakeLists.txt`

```cmake
# 使用 Triton 提供的宏编译 C++ Pass 库（自动对齐 LLVM SDK 的 -fno-rtti -fno-exceptions）。
add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp

  DEPENDS
    # 确保先跑 mlir-tblgen 生成 Passes.h.inc，再编译 .cpp。
    TritonCoralConversionPassIncGen

  LINK_LIBS
    TritonIR                  # tt::FuncOp / tt::ReturnOp / tt::PointerType
    MLIRFuncToLLVM            # convertFuncOpToLLVMFuncOp
    MLIRLLVMCommonConversion  # LLVMTypeConverter / LLVMConversionTarget
    MLIRLLVMDialect           # LLVM::ReturnOp / LLVM::LLVMPointerType
    MLIRTransforms            # applyFullConversion / DialectConversion 框架
)
```

#### 2) `third_party/coral/CMakeLists.txt`

```cmake
if(TRITON_BUILD_PYTHON_MODULE)
  # 源码目录放手写头文件，构建目录放 TableGen 生成的 Passes.h.inc。
  include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
  include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)

  # 先进入 include 生成 .h.inc，再进入 lib 编译 TritonCoralToLLVM。
  add_subdirectory(include/TritonCoralToLLVM)
  add_subdirectory(lib/TritonCoralToLLVM)

  # 把 triton_coral.cc 编译为插件对象库，并链接上面的转换库。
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

#### 3) `triton_coral.cc`

在文件顶部 include 区增加两行：

```cpp
#include "TritonCoralToLLVM/TritonCoralToLLVM.h" // 声明 createConvertTritonCoralToLLVM()
#include "mlir/Pass/PassManager.h"               // mlir::PassManager 类型定义
```

在 `init_triton_coral(nb::module_ &m)` 末尾、`hello()` 注册之后加入子模块 `passes`：

```cpp
  // 在 Python 侧暴露 triton._C.libtriton.coral.passes.add_to_llvmir(pm)。
  // 调用它只负责把 C++ Pass 放进 PassManager 队列，真正执行改写是在 Python 调 pm.run() 时。
  m.def_submodule("passes").def("add_to_llvmir", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::coral::createConvertTritonCoralToLLVM());
  });
```

### D. 接入 Python 编译器阶段：`backend/compiler.py`

替换 `CoralBackend.make_llir()`：

```python
  @staticmethod
  def make_llir(src, metadata, options):
    # 1. 创建绑定到当前 MLIRContext 的 PassManager。
    pm = ir.pass_manager(src.context)
    # 2. 开启调试转储支持（配合环境变量 MLIR_ENABLE_DUMP=1 可打印 Pass 前后 IR）。
    pm.enable_debug()
    # 3. 通过 nanobind 把我们刚写的 C++ Pass 注册进流水线。
    coral.passes.add_to_llvmir(pm)
    # 4. 就地执行改写：运行后 src 从 TTIR 变成了 MLIR LLVM 方言。
    pm.run(src, "coral_make_llir")

    # 5. 将 MLIR LLVM 方言翻译为标准 LLVM IR，再转为字符串文本供 llc/clang 读取。
    context = llvm.context()
    return str(llvm.to_module(src, context))
```

## 3. 理解整条调用链

| 想确认什么 | 从哪行代码看起 |
| --- | --- |
| Python 如何调到 C++ Pass | `coral.passes.add_to_llvmir(pm)` → `triton_coral.cc` 的 lambda → `createConvertTritonCoralToLLVM()` → `pm.run()` 触发 `runOnOperation()`。 |
| 为什么 `tt.load` 会在本节失败 | `applyFullConversion` 检查整份 module 的合法性；`tt` 方言被标记为非法且没有 `LoadLowering`，即使外层函数合法也会整体报错。 |
| MLIR LLVM 方言与 LLVM IR 的区别 | `pm.run()` 结束后的 `src` 是 **MLIR LLVM 方言**（`llvm.func`、`!llvm.ptr`）；`llvm.to_module()` 导出后的字符串才是标准 **LLVM IR**（`define void`、`ptr`），可以交给 `llc` 或 `clang` 生成机器码。 |

常见编译排错：
- 如果 C++ 报找不到 `createConvertTritonCoralToLLVM`：检查 `Passes.h.inc` 是否已通过 `DEPENDS TritonCoralConversionPassIncGen` 生成，且 `TritonCoralToLLVM.h` 写了 `#define GEN_PASS_DECL`。
- 如果 C++ 编译通过但 Python 报 `module 'coral' has no attribute 'passes'`：检查实际加载的 `triton._C.libtriton` 是否同步更新（重新跑 `./scripts/build-coral.sh`）。

## 4. 测试与验证代码

本节验收在宿主完成（Triton 编译与宿主工具链检查），不启动 Coral 设备；执行与 ABI 验收见 [2.6 节](06-single-core-execution.md)。

在 `triton-coral` 根目录增量构建扩展：

```bash
./scripts/build-coral.sh
mkdir -p /tmp/coral-ch02
```

### 验证 1：直接编译 Triton 空函数，导出 RV32 LLVM IR

把下面代码存为 `/tmp/coral-ch02/empty.py`：

```python
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def empty_kernel(X, Y):
    pass


# 用 ASTSource 离线编译：指定两个 *i32 指针参数类型，不触发设备执行。
source = ASTSource(empty_kernel, {"X": "*i32", "Y": "*i32"})
target = GPUTarget("coral", "coral-rv32", 1)
compiled = triton.compile(source, target=target)

print("=== TTIR ===")
print(compiled.asm["ttir"])
print("=== LLVM IR ===")
print(compiled.asm["llir"])

# 保存文本 LLVM IR，供下一步 llc 编译成 RISC-V 指令。
Path(f"/tmp/coral-ch02/{compiled.metadata.name}.ll").write_text(compiled.asm["llir"])
```

```bash
TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1 .venv/bin/python /tmp/coral-ch02/empty.py
```

在 `llir` 中应看到 `target triple = "riscv32-unknown-unknown-elf"` 以及：

```llvm
define void @empty_kernel(ptr %0, ptr %1) {
  ret void
}
```

### 验证 2：用锁定 LLVM SDK 生成 RV32 汇编与机器码

```bash
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"

# 生成可读汇编，应只看到一条 ret 指令
"$sdk/bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=asm   /tmp/coral-ch02/empty_kernel.ll -o /tmp/coral-ch02/empty_kernel.s
cat /tmp/coral-ch02/empty_kernel.s

# 生成可重定位目标文件并反汇编（-M no-aliases 显示真实指令而非伪指令）
"$sdk/bin/llc" -mattr=+m,+f -target-abi=ilp32 -filetype=obj   /tmp/coral-ch02/empty_kernel.ll -o /tmp/coral-ch02/empty_kernel.o
"$sdk/bin/llvm-objdump" -d -M no-aliases /tmp/coral-ch02/empty_kernel.o
```

反汇编结果：

```text
00000000 <empty_kernel>:
       0: 00008067    jalr zero, 0x0(ra)
```

`0x00008067` 是 `jalr zero, 0x0(ra)`（即 `ret`）的 RV32 机器码。下一步进入 [2.2 标量访存：无掩码 i32 load/store 转换](02-scalar-load-store.md)。

---

## 导航

- 上一节：[1.3 节：让正式 Coral 前端生成整数加法 TTIR](../ch01-skeleton/03-frontend-options.md)
- 下一节：[2.2 节：标量访存：无掩码 i32 load/store 转换](02-scalar-load-store.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

### 关联验证脚本

完成本节后可结合 [check.py](../../examples/ch02/check.py)（宿主 ABI/编译）与 [check_device.py](../../examples/ch02/check_device.py)（RV32 设备执行）一起回归。
