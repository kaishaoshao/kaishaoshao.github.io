# 5.6 节：把早期 kernel 收敛到结构化主线

## 1. 这节课做什么

`S4-06` 把第 5 章的规则 view、循环和结构化计算接入同一个 Triton 后端。第 2、3 章的标量 load/store 和掩码循环仍是基础 lowering。在同一 pass 中复用这些合法规则，二维和循环状态走本章新增规则。过渡期间用已有实现做数值差分，退出 G4 前删除按用例或 kernel 名选择旧路径的分支。

## 2. 用 stage 保存中间形态

在 `third_party/coral/backend/compiler.py` 中，将 `add_stages()` 改为下面的顺序。方法返回经过验证的 module 或最终产物，Triton 会按阶段名保存快照。调试时用 [第 0 章](../ch00-triton-ir/README.md) 的 dump 选项。

```python
  def add_stages(self, stages, options, language):
    stages["ttir"] = lambda mod, meta: self.make_ttir(mod, meta, options)
    stages["structured"] = lambda mod, meta: self.make_structured(mod)
    stages["bufferized"] = lambda mod, meta: self.make_bufferized(mod)
    stages["llir"] = lambda mod, meta: self.make_llir(mod, meta, options)
    stages["elf"] = lambda ll, meta: self.make_elf(ll, meta, options)

  @staticmethod
  def make_structured(src):
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    # 将 5.1–5.4 的本地转换注册为 pass。退出此 pass 时消除 TTS 占位。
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
```

`add_to_structured` 是在原 conversion 库中接入 5.1–5.4 改写的正式 binding，做法沿用 2.1 的 `m.def_submodule("passes")` 与 pass factory。它把函数接口改为目标可转换的形式，按现有 SCF、Tensor、Linalg 和 LLVM 指针规则处理受支持子集。形成 `structured` 后可继续做 canonicalize 和 CSE。该 binding 随实际 TTIR 改写实现构建。

## 3. 把 5.5 的标准 pass 接到 C++ binding

在 `triton_coral.cc` 的 include 区添加下列头文件。若把 pass 批次定义移入现有转换库，在对应 CMake 链接它们的库。`MLIRBufferizationTransforms`、`MLIRLinalgTransforms`、`MLIRSCFToControlFlow`、`MLIRMemRefToLLVM`、`MLIRArithToLLVM`、`MLIRFuncToLLVM`、`MLIRControlFlowToLLVM`、`MLIRReconcileUnrealizedCasts`、`MLIRAffineToStandard`、`MLIRMemRefTransforms`、`MLIRArithTransforms`、`MLIRTensorTransforms`、`MLIRSCFTransforms` 应由该组件链接。

```cpp
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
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
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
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
  pm.addPass(mlir::createConvertFuncToLLVMPass(funcOptions));
  pm.addPass(mlir::createConvertControlFlowToLLVMPass(cfOptions));
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
}
```

在既有 `coral.load_structured_dialects(context)` 中调用 `registerCoralBufferization(context)`。把 2.1 的子模块声明改成 `auto passBindings = m.def_submodule("passes");`，保留其已有 `add_to_llvmir` 注册，再加入：

```cpp
passBindings.def("add_bufferize", &addCoralBufferize);
passBindings.def("add_standard_llvm", &addCoralStandardLLVM);
```
`make_llir()` 改为消费 `bufferized`，执行 [5.5](05-bufferization-llvm.md) 的容量检查与布局收尾后调用 `add_standard_llvm`。保持 ch02 的 RV32 triple、data layout 和 `llvm.to_module()` 导出。若需要新建内部 memref 函数，先落实其设备描述符桥接和最终签名检查。

## 4. 重建与验收

```bash
# 从 Triton 仓库根目录执行，重建新增 C++ 注册和 pass。
./scripts/build-coral.sh

"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S4 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g4"
```

实际适配器为 `S4.stride-broadcast.jit` 保存 structured、bufferized、LLVM 和 ELF，分别检查动态 stride、物理 padding、是否出现意外的 alloc/copy，以及输出。再对照 `S1.copy.jit` 和 `S2.inplace.jit`。阶段名只说明编译经过了哪个入口，G4 还要核对生成的 IR、真实设备结果和能力范围。
