# 5.6 节：收敛到结构化主线（triton-shared + TTS 完整降级路线）

## 1. 这节课做什么

`S4-06` 把第 5 章的规则 view、循环和结构化计算接入同一个 Triton 后端。第 2、3 章的标量 load/store 和掩码循环仍是基础 lowering。在同一 pass 中复用这些合法规则，二维和循环状态走本章新增规则。过渡期间用已有实现做数值差分，退出 G4 前删除按用例或 kernel 名选择旧路径的分支。

## 2. 用 stage 保存中间形态

先跑 5.5 的 SDK 实验，确认标准下降链能工作。接通 `make_structured()` 时只开启已验证的模式。先生成 `structured`，再验证 `bufferized` 和 `llir`，最后核对 ABI 入口与 RTL 或 QEMU 运行结果。

为了在过渡期**完全不破坏第 2–4 章已经跑通的标量/一维 Block 测试**，先在 `CoralOptions` 增加一个显式开关 `use_structured_pipeline: bool = False`（默认继续走第 2–4 章的 `ConvertTritonCoralToLLVM` 3 阶段路径；开启 `use_structured_pipeline=True` 时走第 5 章的 5 阶段结构化主线，待 G4 全部旧用例在结构化主线上回归通过后再切为默认 `True`）。

在 `third_party/coral/backend/compiler.py` 中升级 `add_stages()` 与 `make_llir()`：

```python
  # 在 CoralOptions 中新增过渡期开关（第 4 章已有字段全部保留）：
  #   use_structured_pipeline: bool = False

  def add_stages(self, stages, options, language):
    stages["ttir"] = lambda mod, meta: self.make_ttir(mod, meta, options)
    if options.use_structured_pipeline:
      # [5.6 新增] 5 阶段结构化主线：ttir -> structured -> bufferized -> llir -> elf
      stages["structured"] = lambda mod, meta: self.make_structured(mod)
      stages["bufferized"] = lambda mod, meta: self.make_bufferized(mod)
    stages["llir"] = lambda mod, meta: self.make_llir(mod, meta, options)
    stages["elf"] = lambda ll, meta: self.make_elf(ll, meta, options)

  @staticmethod
  def make_structured(src):
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    # 封装 5.1–5.4 的结构化组件（StructuredBuilders / ResolveStructuredState /
    # StaticTransposeLowering，以及第 7 章追加的 DotToLinalg），退出时消除 TTS 占位。
    coral.passes.add_to_structured(pm)
    pm.run(src, "coral_make_structured")
    return src

  @staticmethod
  def make_bufferized(src):
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    coral.passes.add_bufferize(pm)
    pm.run(src, "coral_make_bufferized")
    return src

  @staticmethod
  def make_llir(src, metadata, options):
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    if options.use_structured_pipeline:
      # [5.6 新增] 结构化路径：输入已是 bufferized IR，先挂 RV32 target 再跑标准 LLVM 降级。
      coral.set_structured_target(src)
      coral.passes.add_standard_llvm(pm)
      pm.run(src, "coral_make_structured_llir")
    else:
      # [沿用 2.1–4.3] 标量 + 1D Block 直接降级路径（含 BlockLowering 与 ContextFieldLowering）。
      coral.passes.add_to_llvmir(pm)
      pm.run(src, "coral_make_llir")
    context = llvm.context()
    return str(llvm.to_module(src, context))
```

`add_to_structured` 在 `lib/TritonCoralToLLVM/` 中把 5.1–5.4 组件（[StructuredBuilders.cpp](../../examples/ch05/StructuredBuilders.cpp)、[ResolveStructuredState.cpp](../../examples/ch05/ResolveStructuredState.cpp)、[StaticTransposeLowering.cpp](../../examples/ch05/StaticTransposeLowering.cpp)）汇总成单个 `ModuleOp` Pass 并暴露的正式 binding，做法沿用 2.1 的 `m.def_submodule("passes")` 与 TableGen Pass Factory。下方的 `createConvertTritonToStructured()` 需要由这个转换 pass 提供。当前构造器和参考 runner 已能验证代表模式，仍需由该 pass 识别实际 TTIR 并接到正式后端。

### 注册、生成和链接是三个插入点

在 `third_party/coral/triton_coral.cc` 的结构化上下文加载函数中注册 Linalg 和 MemRef。在 CMake 给实际编译这段 C++ 的目标链接 `MLIRLinalgDialect`、`MLIRMemRefDialect`，并保留下节列出的转换库。注册方言后，结构化 pass 仍须读取真实 TTIR 的 shape、stride 和 mask，才有信息生成相应操作。

```cpp
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

// 放入 loadCoralStructuredDialects(mlir::MLIRContext &context) 函数体。
context.getOrLoadDialect<mlir::linalg::LinalgDialect>();
context.getOrLoadDialect<mlir::memref::MemRefDialect>();
```

使用 TableGen 定义结构化 pass 时，把它会生成的 Linalg 和 MemRef dialect 写入 `dependentDialects`，保证独立运行 pass 时也会加载。构造操作的代码放在转换组件。Python 的 `make_structured()` 调用 pass，`make_bufferized()` 保存内存化结果。先按 5.5 对照三个 IR 产物，再把同一个实际 Triton 输入接进这条链。

## 3. 把 5.5 的标准 pass 接到 C++ binding

在 `triton_coral.cc` 的 include 区添加下列头文件。若把 pass 批次定义移入现有转换库，在对应 CMake 链接它们的库。`MLIRBufferizationTransforms`、`MLIRLinalgTransforms`、`MLIRMathToLibm`、`MLIRMathToLLVM`、`MLIRSCFToControlFlow`、`MLIRMemRefToLLVM`、`MLIRArithToLLVM`、`MLIRFuncToLLVM`、`MLIRControlFlowToLLVM`、`MLIRUBToLLVM`、`MLIRReconcileUnrealizedCasts`、`MLIRAffineToStandard`、`MLIRMemRefTransforms`、`MLIRArithTransforms`、`MLIRTensorTransforms`、`MLIRSCFTransforms` 应由该组件链接。

```cpp
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassManager.h"
```

把下面的函数放在同一个编译单元的匿名命名空间。当前只给所需 op 注册 Bufferizable 接口。`func` 边界采用标准描述符，公开 kernel 的 ABI 适配由已有入口与内部函数的桥接负责。

```cpp
void registerCoralBufferization(mlir::MLIRContext &context) {
  mlir::DialectRegistry registry;
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  context.appendDialectRegistry(registry);
}

void addCoralBufferize(mlir::PassManager &pm) {
  mlir::bufferization::OneShotBufferizePassOptions options;
  options.bufferizeFunctionBoundaries = true;
  pm.addPass(mlir::bufferization::createOneShotBufferizePass(options));
}

void addCoralStandardLLVM(mlir::PassManager &pm) {
  // [第 7 章挂接位] 启用 coral 方言后在此行之前插入 createLowerCoralTilePass()。
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());

  // [衔接第 8 章数学库] 超越函数（math.exp/log/erf/sin/cos/tanh 等）先降为标准 C99 调用
  // （expf/logf/...），不触碰 math.sqrt/absf/fma，留给下方 MathToLLVM 生成硬件指令。
  pm.addPass(mlir::createConvertMathToLibmPass());

  // [第 6 章挂接位] 启用 RVV 向量化后在此处追加 createConvertVectorToLLVMPass()。
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::memref::createExpandStridedMetadataPass());
  pm.addPass(mlir::createLowerAffinePass());

  // 所有使用 index 的转换统一用 RV32 位宽，避免描述符和地址运算变成 i64。
  mlir::FinalizeMemRefToLLVMConversionPassOptions memrefOptions;
  mlir::ArithToLLVMConversionPassOptions arithOptions;
  mlir::ConvertFuncToLLVMPassOptions funcOptions;
  mlir::ConvertControlFlowToLLVMPassOptions cfOptions;
  memrefOptions.indexBitwidth = arithOptions.indexBitwidth = 32;
  funcOptions.indexBitwidth = cfOptions.indexBitwidth = 32;
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass(memrefOptions));
  pm.addPass(mlir::createArithToLLVMConversionPass(arithOptions));
  pm.addPass(mlir::createConvertMathToLLVMPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass(funcOptions));
  pm.addPass(mlir::createConvertControlFlowToLLVMPass(cfOptions));
  pm.addPass(mlir::createUBToLLVMConversionPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
}
```

下面是 **5.6 收口时的 `init_triton_coral()` 完整注册视图**（完整沿用 2.1 的 `hello` / `add_to_llvmir`、5.1 的 `load_structured_dialects`，并追加 5.6 的结构化 Pass 绑定）：

```cpp
void init_triton_coral(py::module_ &m) {
  m.doc() = "Python bindings to the Coral Triton backend";

  // [沿用 2.1]
  m.def("hello", []() { return "Hello from Coral backend!"; });

  // [5.1 + 5.6] 加载 TTS/Linalg/Tensor/Bufferization 方言并注册 BufferizableOpInterface 外部模型。
  m.def("load_structured_dialects", [](mlir::MLIRContext &context) {
    loadCoralStructuredDialects(context);
    registerCoralBufferization(context);
  });

  // [5.6 新增] 给结构化模块挂载 RV32 target triple 与 data layout。
  m.def("set_structured_target", &setCoralStructuredTarget);

  auto passBindings = m.def_submodule("passes");
  // [沿用 2.1–4.3] 标量 + 1D Block 直接降级 Pass。
  passBindings.def("add_to_llvmir", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::coral::createConvertTritonCoralToLLVM());
  });
  // [5.6 新增] 结构化 3 段 Pass 入口（第 6/7 章将直接在 addCoralStandardLLVM 中插入向量化与 coral.tile_mma）。
  passBindings.def("add_to_structured", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::coral::createConvertTritonToStructured());
  });
  passBindings.def("add_bufferize", &addCoralBufferize);
  passBindings.def("add_standard_llvm", &addCoralStandardLLVM);
}
```
将下面的函数和上面的 pass helper 放到同一个编译单元，确保声明位于注册函数之前。完整 C++ 可直接对照 [StandardPipeline.cpp](../../examples/ch05/StandardPipeline.cpp)。

```cpp
void setCoralStructuredTarget(mlir::ModuleOp module) {
  // Same RV32/ILP32 target as the scalar conversion in Chapter 2.
  auto *context = module.getContext();
  module->setAttr(mlir::LLVM::LLVMDialect::getTargetTripleAttrName(),
                  mlir::StringAttr::get(context, "riscv32-unknown-unknown-elf"));
  module->setAttr(mlir::LLVM::LLVMDialect::getDataLayoutAttrName(),
                  mlir::StringAttr::get(context, "e-m:e-p:32:32-i64:64-n32-S128"));
}
```

在上面的 `make_llir()` 新路径分支中，输入已经是 `bufferized` 模块；在调用 `coral.passes.add_standard_llvm(pm)` 之前插入 5.5 的 DTCM scratch 预算与生命周期检查，随后导出文本 LLVM IR。

保留 `make_elf()` 的静态链接流程。MemRef 内部函数由 5.5 的 wrapper 桥接，逐 kernel 核对描述符和公开 ABI。开始替换前可保留旧 AOT/JIT 路径做数值差分。切换后用累计用例验证旧语法也能走结构化主线。

## 3.5 融合路线指南：采用 `triton-shared`（`TritonToLinalg`）+ `triton-ascend`（`tts`）

如果你希望以最小工程量一次性覆盖 FlagTree / FlagGems 中大量标准 Triton 算子（而非逐个手写降级），推荐将 **`triton-ascend` 的最小 `tts` 方言**与 **微软 `triton-shared` 的通用 `TritonToLinalg`** 融合进同一个结构化主线——统一检查指针布局、mask、shape 和转换后的合法操作，再接入 Coral 目标降级。

### 完整 6 步融合流水线

```text
[Step 1] TTIR 规范化 (inliner + canonicalize + cse)
  │
[Step 2] 指针结构化（triton-ascend 最小 tts + triton-shared PtrAnalysis）
  │  - 规则 1D/2D/ND 指针与 scf.for 跨迭代指针 ──▶ tts.make_tensor_ptr / tts.load / tts.store
  │  - 经 CoralTTSToMemRef 转为 memref.reinterpret_cast / memref.subview + tensor slice
  │  - 非规则间接访存（gather/scatter，如 ptr + loaded_idx）──▶ 走 scf.for 逐元素回退，不强求 tts
  │
[Step 3] 通用计算降级（triton-shared TritonArithToLinalg + Coral 扩展）
  │  - 张量 arith/math/broadcast/reduce/scan/trans ──▶ linalg.generic / reduce / transpose
  │  - tt.extern_elementwise（来自 Ch08 libdevice.py）──▶ linalg.generic { func.call @asinf/... }
  │  - tt.dot ──▶ linalg.matmul（带 cast_signed，直接对接 Ch07 coral.tile_mma）
  │  - tt.get_program_id / num_programs ──▶ 沿用 Ch03 的末尾隐藏 NcKernelArgs* 指针！
  │
[Step 4] One-Shot Bufferize + DTCM 资源检查
  │  - tensor ──▶ memref；小静态 memref.alloc 转为 memref.alloca / DTCM arena，严禁调宿主 malloc
  │
[Step 5] Coral 专属方言优化与向量化（零冲突直接复用！）
  │  ├─ [Ch07 coral 方言]     linalg.matmul ──▶ coral.tile_mma ──▶ Zvt / FP16 微内核
  │  ├─ [Ch06 RVV 向量化]     linalg.generic / reduce ──▶ vector.*
  │  └─ [Ch09/10 控制方言]    大张量切分 ──▶ coral_mem.copy + coral_rt.launch ──▶ 控制器固件队列
  │
[Step 6] Standard MLIR → RV32 LLVM IR (indexBitwidth = 32) → make_elf()
     ConvertLinalgToLoops ──▶ ConvertMathToLibm (超越函数 -> C99 expf/logf/erff/...)
     ──▶ ConvertVectorToLLVM ──▶ SCF/Affine/MemRef(32)/Arith(32)/MathToLLVM(硬件 sqrt/fma)/Func(32)/CF(32)/UB
     ──▶ make_elf(): clang + ld.lld --gc-sections + start.S + entry_codegen + link.ld + libcoral_math.a
```

### 移植 `triton-shared` 到 Coral RV32 的 4 处必做本地化改造

| 改造项 | `triton-shared` 默认行为（64 位 CPU 假设） | Coral RV32 裸机本地化改造（确保 Ch02–Ch10 连续） |
| --- | --- | --- |
| **1. 函数签名与坐标 ABI** | 把公开函数改成 64 位展开 MemRef 描述符，并在末尾追加 6 个 `i32`（`grid_x/y/z, pid_x/y/z`）。 | **沿用 3.0 的末尾隐藏 `const NcKernelArgs *args`**，公开入口仍走 Ch02–Ch04 的裸指针 `entry_codegen.py`（或薄 C MemRef 桥接），不占用 ABI v2/v3 的 `scalars[]` 槽位。 |
| **2. `index` 位宽** | 默认 64 位（`i64` 描述符 offset/size/stride）。 | 所有 `*ToLLVM` Pass 统一设 **`indexBitwidth = 32`**，与 RV32 寄存器和 `uint32_t` ABI 帧一致。 |
| **3. 动态堆分配拦截** | 允许 `memref.alloc` 降成外部宿主 `malloc()` / `free()`。 | Coral 裸机无堆分配器：Bufferize 后将小静态分配转为 `memref.alloca` 或 5.5 的 DTCM 静态 arena，超预算直接报 `NC_DTCM_CAPACITY`（交由 Ch09 DMA 切小 tile）。 |
| **4. 数学函数两级顺序** | 依赖宿主 glibc/libm，未区分裸机硬件指令与超越函数。 | **先跑 `ConvertMathToLibmPass`**（把 `exp`/`log`/`erf`/`sin`/`cos`/`tanh` 降成 C99 `expf`/`logf`/...），**再跑 `ConvertMathToLLVMPass`**（把 `sqrt`/`absf`/`fma` 降成 RV32F 硬件指令），最后在 `make_elf()` 静态链接 `libcoral_math.a --gc-sections`（详见 [8.1 节](../ch08-single-core-coverage/01-type-op-extension.md)）。 |

### 对四个方言的影响核对

| 方言 | 在 `triton-shared + tts` 主线中的影响 | 唯一需对齐的接口契约 |
| --- | --- | --- |
| **`tts`（移植）** | **原生互补**：作为 `TritonToLinalg` 前置指针状态层，补强 `scf.for` 迭代指针分析。 | 退出 `structured` 阶段前清除全部 `tts` 占位。 |
| **`coral`（Ch07）** | **零冲突直接复用**：工作在 `OneShotBufferize` 之后、`ConvertLinalgToLoops` 之前。 | 确认 `tt.dot -> linalg.matmul` 保留 `cast_signed` 属性（或继续由 7.1 的 `DotToLinalg.cpp` 接管 `tt.dot`）。 |
| **`coral_mem`（Ch09）** | **零冲突直接复用**：工作在 `bufferized` 后的控制面/DMA 计划分支。 | 不依赖前端采用哪种 TTIR→Linalg 转换器。 |
| **`coral_rt`（Ch10）** | **零冲突直接复用**：工作在多核调度与事件依赖层。 | 与计算核 ELF 完全解耦。 |

> **LLVM 24 适配提示**：上游 `triton-shared` / `triton-ascend` 多基于较旧版本的 LLVM/Triton，移植时不要整仓照搬，只抽最小 `TritonStructured (tts)` 方言 + `TritonToLinalg` 核心 Pass 适配到锁定 LLVM 24 API（如 `Op::create(rewriter, ...)`）。

## 4. 运行完整参考测试

从教程仓库根目录执行。使用同一 Triton venv 和锁定 SDK，数值测试在 x86-64 Linux/WSL 运行。

```bash
cd "${CORAL_DOCS:-$PWD}"
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
py="$workspace/triton-coral/.venv/bin/python"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
examples="$PWD/docs/codex/triton-coral/examples"
out=$(mktemp -d /tmp/coral-chapters-XXXXXX)

"$py" -B "$examples/ch05/run.py" --sdk "$sdk" --out "$out" --qemu qemu-riscv32
```

预期先看到 `PASS TTIR/FileCheck, structured→bufferized→LLVM verifier and RV32 object`，最后是 `PASS ch05: 7 numerical cases`。脚本把 `structured.mlir`、两种布局配置的 bufferized IR、`llvm-dialect.mlir`、`kernel.ll`、`kernel-rv32.o` 以及 `summary.json` 写到报告目录。使用 `--qemu` 时另外生成 `strided-bias.elf` 与 `strided-bias-linux.elf`，执行两个逻辑 program 并验证 v2 帧的完成字和输出 padding。省略参数可以只跑宿主对照。

| 检查 | 预期 |
| --- | --- |
| `S4.stride-broadcast` | 用 11/9 两套 stride 处理 5×7，有效区逐项正确，Y 的 padding 保持原值，空 tile 没有输出修改。 |
| `S4.loop.r0/r1/r3` | 三种循环次数均正确。0 次返回初始累加值，不读取输入。 |
| `S4.while.0/1` | 同一运行时 while 分别得到 6 和 15。 |
| `S4.transpose` | 从真实 TTIR 生成 `linalg.transpose`，读回 `[-7,5,-4,8,-1,11,2,14]`。 |
| 暂存预算 | 对齐后 44 字节通过，43 字节返回 `NC_DTCM_CAPACITY`。 |

[run.py](../../examples/ch05/run.py) 从全部七个 Triton 源码正例生成 TTIR。二维广播和转置分别由 [strided_lowering.py](../../examples/ch05/strided_lowering.py) 和 [transpose_lowering.py](../../examples/ch05/transpose_lowering.py) 匹配实际 TTIR。动态循环仍使用独立的 SCF 示例。宿主核对七组数值，RV32/QEMU 核对二维 stride 的 ABI 和回读。正式后端接入时，在同样的导出点对照实际 pass 输出，不用参考 IR 替换适配器返回的产物。

### 可选的 TTS 和 C++ 检查

已有 Triton C++ 构建后执行。指定的 Ascend checkout 需包含第 5.1 节固定的提交，可复用该节的 `src` 目录。

```bash
triton="$workspace/triton-coral"
ascend_src="$src"
"$py" -B "$examples/ch05/check_native.py" --sdk "$sdk" \
  --triton "$triton" --triton-build "$triton/build/coral-llvm24" \
  --ascend-src "$ascend_src"
```

预期 `PASS ch05 native: TableGen and 6 C++ translation units (syntax)`。正式注册在 [5.1](01-tts-subset.md) 按项目构建验证。

## 5. 正式后端的 G4 设备门禁

```bash
# 从 Triton 仓库根目录执行，重建新增 C++ 注册和 pass。
cmake --build build/coral-llvm24 --target triton --parallel 4

"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S4 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g4"
```

实际适配器为 `S4.stride-broadcast.jit` 保存 structured、bufferized、LLVM 和 ELF，分别检查动态 stride、物理 padding、是否出现意外的 alloc/copy，以及输出。再对照 `S1.copy.jit` 和 `S2.inplace.jit`。阶段名只说明编译经过了哪个入口，G4 还要核对生成的 IR、真实设备结果和能力范围。
