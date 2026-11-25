# 2.2 节：标量访存，把 i32 拷贝降低到 LLVM

## 1. 这节课做什么

**S1-01b**。让 `scalar_copy(X, Y)` 通过 `triton.compile()`，在原来的 Coral pass 中将无 mask 的标量 `tt.load`、`tt.store` 降成 `llvm.load`、`llvm.store`，再导出 RV32 LLVM IR。开始前先完成 [2.1 节](01-empty-kernel-pass.md)，确认 `empty_kernel` 已能生成 LLVM IR，而 `scalar_copy` 仍在 `tt.load` 失败。

现有正例在 [examples/kernels/s1_scalar.py](../../examples/kernels/s1_scalar.py)，`ASTSource` 将 `X` 和 `Y` 声明成 `*i32`。

```python
@triton.jit
def scalar_copy(X, Y):
    value = tl.load(X)
    tl.store(Y, value)
```

## 2. 只改转换实现文件

改 `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`。沿用 2.1 的 CMake、binding 和 `make_llir()`。三个插入位置按下面顺序操作。

### Step 1 抽出全局 i32 指针的判断

在匿名命名空间内、`FuncLowering` 之前加入下面的函数。函数签名转换与访存转换用同一规则。

```cpp
bool isGlobalI32Pointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer && pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         pointer.getPointeeType().isInteger(32);
}
```

### Step 2 加入 load 和 store 两条 pattern

把下面完整代码插到 `ReturnLowering` 和 `ConvertTritonCoralToLLVM` 之间。

```cpp
struct LoadLowering : OpConversionPattern<tt::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getMask() || op.getOther() || op.getCachePolicy() ||
        op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar load options");

    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        op, op.getResult().getType(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};

struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getMask() || op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
        op, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};
```

### Step 3 在现有 pass 注册

在 `runOnOperation()` 中替换 `converter.addConversion(...)` 的整个代码块。

```cpp
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalI32Pointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });
```

把原有的 `patterns.add<FuncLowering, ReturnLowering>(...)` 替换为下面两行。继续使用已有的 `applyFullConversion()`。

```cpp
    patterns.add<FuncLowering, ReturnLowering, LoadLowering, StoreLowering>(
        converter, &context);
```

## 3. 看清三个转换细节

- 用 `op.getPtr()` 看 TTIR 原始类型和地址空间，用 `adaptor.getPtr()` 建立 LLVM 访存。签名转换后，`adaptor` 中的是已重映射的 `!llvm.ptr`。store 同样通过 `adaptor.getValue()` 接到转换后的 load 结果。[MLIR Conversion Patterns](https://mlir.llvm.org/docs/DialectConversion/#conversion-patterns)
- 两条访存显式写 `align 1`。类型为 `i32` 只能说明访问宽度是四字节。这里还没有来源证明指针至少四字节对齐。未来由 ABI 或地址分析提供证据后，可以提高到 `align 4`。RV32 工具链在保守对齐下可能拆成字节指令。[LLVM load](https://llvm.org/docs/LangRef.html#load-instruction) · [LLVM store](https://llvm.org/docs/LangRef.html#store-instruction)
- mask 会改变访问是否发生，volatile 和访存策略也有自己的语义。此阶段只接受没有这些选项的标量全局访存。超出该范围时保留原操作的失败位置，`applyFullConversion()` 会报告未合法化的 op。

以 `scalar_copy(X,Y)` 为例，按 `X → load → i32 SSA 值 → store → Y` 追踪两个 pattern。`replaceOpWithNewOp` 在重写 load 时用新结果替换原 SSA 的所有使用，store pattern 收到的 `adaptor.getValue()` 因而连接到该 i32。LLVM IR 的关键两行如下。具体的 SSA 名字由导出器决定。

```llvm
%value = load i32, ptr %x, align 1
store i32 %value, ptr %y, align 1
```

这两行先证明 lowering 保留了数据流。`align 1` 是对允许地址的约定，指令数由最终目标决定。负例要分开检查。带 mask 的标量指针和张量指针分别在 `unsupported Coral scalar load options` 与 `expected a global scalar i32 pointer` 的检查点被挡住；外层异常可能统一表现为 pass 失败。

## 4. 增量编译与验证

在 Triton 根目录执行。[测试入口](../../examples/ch02/check.py) 直接从 `scalar_copy` 源码生成 IR，同时回归上一节的空 kernel。

```bash
./scripts/build-coral.sh
.venv/bin/python /home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral/examples/ch02/check.py copy
```

预期打印 `PASS ch02 copy`。打开脚本打印目录里的 `copy.ll`，应该能看到从 `X` 读出一个 `i32`，再把同一个值写到 `Y`。SSA 编号可能不同。

```llvm
define void @scalar_copy(ptr %0, ptr %1) {
  %3 = load i32, ptr %0, align 1
  store i32 %3, ptr %1, align 1
  ret void
}
```

`copy.llvm.mlir` 对应 LLVM 方言。两个带运行时 mask 的负例分别检查 `tt.load` 和 `tt.store` 的诊断，可以在 `masked_load.log` 和 `masked_store.log` 查看失败位置。这两个负例使用三个参数，在 [2.4 的二指针入口约束](04-runtime-wrapper.md) 加入前运行。

如果当前的正例仍报 `tt.load` 未合法化，先检查 `LoadLowering` 和 `StoreLowering` 是否都已注册，再确认 Python 用的是刚构建的扩展。通过后进入 [2.3 标量算术](03-scalar-arithmetic.md)。
