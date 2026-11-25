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
// 签名转换和访存 pattern 共用这条约束。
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

    // 用转换后的指针读取 i32。地址只保证 1 字节对齐。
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

    // adaptor 中的值和地址已经重映射，store 接到改写后的 load 结果。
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

先把 [2.1 的 `empty.py`](01-empty-kernel-pass.md#直接编译-triton-空函数) 复制成 `/tmp/coral-ch02/scalar_copy.py`。增加 `tl` 导入，再把原来的 kernel 和 `source = ...` 换成下面这几行。`target`、`triton.compile()` 和打印、保存 IR 的代码沿用上一节。

```python
import triton.language as tl


@triton.jit
def scalar_copy(X, Y):
    value = tl.load(X)
    tl.store(Y, value)


# 沿用 2.1 的签名，便于单独观察新加入的读写操作。
source = ASTSource(scalar_copy, {"X": "*i32", "Y": "*i32"})
```

### 编译拷贝并查看 LLVM IR

改好 2.2 的 C++ pattern 后，在 Triton 根目录运行。

```bash
./scripts/build-coral.sh
TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1 .venv/bin/python /tmp/coral-ch02/scalar_copy.py
```

先在 TTIR 找到 `tt.load` 和 `tt.store`。再在 LLVM IR 找到下面这两行。输入 **X** 读出的同一个 `%value` 被写到了输出 **Y**。具体 SSA 名字可能不同。

```llvm
%value = load i32, ptr %0, align 1
store i32 %value, ptr %1, align 1
```

### 用 LLVM 看拷贝指令

上一条 Python 命令会保存 `scalar_copy.ll`。像 2.1 一样，直接交给 `llc`。

```bash
../coralnpu-compiler/out/llvm-zvt/install/bin/llc \
  -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/scalar_copy.ll -o /tmp/coral-ch02/scalar_copy.s
cat /tmp/coral-ch02/scalar_copy.s
```

用本课的 `align 1` 和锁定 SDK，`scalar_copy` 的指令是下面这样。`a0` 和 `a1` 起初分别持有 `X` 和 `Y` 的地址。

```asm
scalar_copy:
    lbu a2, 0(a0)
    lbu a3, 1(a0)
    lbu a4, 2(a0)
    lbu a0, 3(a0)
    sb  a2, 0(a1)
    sb  a3, 1(a1)
    sb  a4, 2(a1)
    sb  a0, 3(a1)
    ret
```

**通过标准**  LLVM IR 中的 `store` 使用同一个 `load` 的结果。汇编从 `X` 读四个字节，按原顺序写到 `Y`。在 `align 1` 下，LLVM 可以拆成字节访存。

若仍报 `tt.load` 未合法化，核对 `LoadLowering` 的注册与已构建的扩展。通过后把 `scalar_copy.py` 留下来，2.5 会给这份代码加上保存 ELF 的几行。 [2.3 标量算术](03-scalar-arithmetic.md)
