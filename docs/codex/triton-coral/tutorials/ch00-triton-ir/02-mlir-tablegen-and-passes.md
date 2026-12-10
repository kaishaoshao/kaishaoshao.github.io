# 0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制

> **适用章节**：第 1–3 章（后端骨架、C++ 降级 Pass、Block/Mask 构造）及第 5/7/9/10 章（自定义方言）。

Triton 的中后端构建在 **MLIR（Multi-Level Intermediate Representation）** 之上，并通过 CMake + `nanobind` 把 C++ Pass 暴露给 Python。搞懂下面五块概念，读第 1–3 章的 C++ 和 CMake 代码就不会迷路。

## 1. MLIR 的五层嵌套结构

```text
ModuleOp (builtin.module)
 └─ Region（区域，可包含多个基本块）
     └─ Block（基本块，带块参数 BlockArgument，以 Terminator 结尾）
         └─ Operation（操作，例如 tt.load / arith.addi / scf.for）
             ├─ Operands（输入 SSA 值）
             ├─ Results（输出 SSA 值，带 Type）
             ├─ Attributes（编译期常量元数据，如 alignment = 4 : i64）
             └─ Regions（可选嵌套区域，例如 scf.for / scf.if / tt.reduce 的循环体或分支体）
```

- **Dialect（方言）**：命名空间 + 一组自定义 Type / Attribute / Operation 的集合。例如 `tt`（Triton）、`arith`（标量/张量算术）、`scf`（结构化控制流）、`linalg`（张量/内存代数）、`llvm`（LLVM 方言）。
- **MLIRContext**：所有 Dialect、Type、Attribute 的内存池与注册中心。使用某方言前必须先加载（`context.loadDialect<...>()` 或在 Pass 的 `dependentDialects` 声明）。
- **SSA 与显式块参数**：MLIR 没有传统 LLVM 的 `phi` 节点，而是用 **BlockArgument**（基本块参数）或 `scf.for` 的 `iter_args` + `scf.yield` 表达汇聚值。

## 2. TableGen 如何生成 Pass 和 Dialect 代码

手写 MLIR Pass 样板很繁琐，工程里用 `.td`（TableGen）文件描述元数据，构建时由 `mlir-tblgen` 自动生成 `.h.inc`：

```tablegen
// include/TritonCoralToLLVM/Passes.td
include "mlir/Pass/PassBase.td"

def ConvertTritonCoralToLLVM
    : Pass<"convert-triton-coral-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert scalar Coral TTIR to the LLVM dialect";
  // PassManager 运行前会自动加载这里列出的目标方言。
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}
```

阅读 C++ 头文件和源文件时，记住两个宏的分工：
1. **头文件（`.h`）** 用 `#define GEN_PASS_DECL` + `#include ".../Passes.h.inc"`：只展开工厂函数声明（`createConvertTritonCoralToLLVM()`），供外部（如 `triton_coral.cc`）调用。
2. **源文件（`.cpp`）** 用 `#define GEN_PASS_DEF_CONVERTTRITONCORALTOLLVM` + `#include ".../Passes.h.inc"`：展开基类 `impl::ConvertTritonCoralToLLVMBase<Derived>`，你只需继承它并实现 `runOnOperation()`。
3. **CMake 依赖**：`add_public_tablegen_target(TritonCoralConversionPassIncGen)` 生成构建目标；编译 `.cpp` 的库必须把该目标加进 `DEPENDS`，否则增量编译会报找不到 `Passes.h.inc`。

## 3. Dialect Conversion 框架（第 2–3 章核心）

把一种方言（如 `tt`）降级到另一种方言（如 `llvm`），MLIR 提供了统一的 **Dialect Conversion** 基础设施，核心是四个组件：

| 组件 | 作用 | 本教程常见用法 |
| --- | --- | --- |
| `LLVMTypeConverter` | 负责把源类型映射为 LLVM 类型 | 把 `!tt.ptr<i32>` 转成不透明指针 `!llvm.ptr`，并绑定 RV32 `DataLayout`（`e-m:e-p:32:32-i64:64-n32-S128`）。 |
| `OpConversionPattern<OpT>` | 针对单个源 Op 的改写规则 | `FuncLowering`、`ReturnLowering`、`LoadLowering`、`StoreLowering`。 |
| `ConversionTarget` | 声明哪些方言/Op 合法、哪些非法 | `target.addIllegalDialect<tt::TritonDialect>()`、`target.addLegalOp<ModuleOp>()`。 |
| `applyFullConversion` | 执行改写并验证是否还有非法 Op 残留 | 只要有一个未覆盖的 `tt.*` Op（如第 2.1 节的 `tt.load`），整份 Pass 立即报错，防止悄悄漏降。 |

### 初学者最容易踩的 3 个坑

1. **`op.getX()` 与 `adaptor.getX()` 的区别**：
   - 在 `matchAndRewrite(OpT op, OpAdaptor adaptor, ...)` 中，**`op` 持有原方言的类型和值**（用来检查 `!tt.ptr<i32>` 地址空间和指向类型）；**`adaptor` 持有已被 `TypeConverter` 转换后的操作数**（如 `!llvm.ptr`，用来构造新的 `LLVM::LoadOp` / `LLVM::StoreOp`）。混用会导致类型断言失败。
2. **LLVM DataLayout 大小写敏感**：
   - RV32 ILP32 的自然栈对齐是 **`-S128`**（大写 `S` 表示 128-bit 栈对齐）；误写成小写 `-s128` 会导致 DataLayout 不合法或与锁定 SDK 不匹配。
3. **C++ 匿名命名空间中的声明顺序**：
   - 在同一个 `.cpp` 中，辅助函数（如 `isGlobalI32Pointer()`）必须定义或前向声明在调用它的 `LoadLowering` / `StoreLowering` 之前，且别忘了把新写好的 Pattern 注册进 `patterns.add<...>()`！

## 4. `nanobind` 与 Triton 插件发现链路

Triton 支持**树内第三方后端插件**（`third_party/<backend>/`），无需改动上游核心源码即可挂载自定义后端：

```text
环境变量 TRITON_BACKENDS_IN_TREE=1
  ↓
triton/backends/__init__.py 扫描 third_party/*/backend/
  ↓ 读取 name.conf ("coral")，发现 backend/compiler.py 与 backend/driver.py
CoralBackend(BaseBackend)
  ├─ supports_target(GPUTarget("coral", arch, warp_size=1))  ← 目标选择门卫
  ├─ parse_options(dict) → CoralOptions                      ← 前端/后端选项
  ├─ load_dialects(context)                                  ← 加载自定义方言 (如 tts)
  └─ add_stages(stages, options, lang):
       ttir (make_ttir) → llir (make_llir) → elf (make_elf)
           │                    │                 │
      前端 AST→TTIR      调用 nanobind C++ Pass  调用锁定 Clang/LLD
                         coral.passes.add_to_llvmir(pm)
```

- **C++ 暴露给 Python**：`triton_coral.cc` 通过 `nanobind::module_ &m` 注册子模块（如 `m.def_submodule("passes").def("add_to_llvmir", ...)`），构建后链接进 `triton._C.libtriton`。
- **缓存键（`CoralBackend.hash()` 与 `CoralOptions.hash()`）**：Triton 默认按 `hash()` 复用磁盘和内存缓存。只要改动了 `start.S`、`entry.c`、`link.ld`、SDK 或后端 Python 代码，都必须把它们纳入 `hash()`，开发调试期可加 `TRITON_ALWAYS_COMPILE=1` 强制重编。

延伸阅读：[MLIR Dialect Conversion 官方文档](https://mlir.llvm.org/docs/DialectConversion/) · [MLIR Pass Management](https://mlir.llvm.org/docs/PassManagement/)。

下一步学习 [0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](03-structured-ir-linalg-bufferization.md)。

---

## 导航

- 上一节：[0.1 节：读懂 Triton 源码、TTIR 与后端中间产物](01-triton-ir-basics.md)
- 下一节：[0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization](03-structured-ir-linalg-bufferization.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
