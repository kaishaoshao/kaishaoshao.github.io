# 2.2 节：标量访存：无掩码 i32 load/store 转换

## 1. 这节课做什么

在 [2.1 节](01-empty-kernel-pass.md) 已经跑通空函数 `empty_kernel(X, Y)` 的基础上，本节迈出第二步：让最简标量拷贝 `scalar_copy(X, Y)` 通过 `triton.compile()`，把无 `mask` 的标量 `tt.load` 和 `tt.store` 改写成 `llvm.load` 与 `llvm.store`。

```python
@triton.jit
def scalar_copy(X, Y):
    value = tl.load(X)   # TTIR: %0 = tt.load %X : !tt.ptr<i32>
    tl.store(Y, value)   # TTIR: tt.store %Y, %0 : !tt.ptr<i32>
```

本节只改一个文件：`third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`（沿用 2.1 的 CMake、TableGen、binding 和 `make_llir()`）。多类型、指针偏移和带 `mask/other` 的完整标量访存会在 2.3 接通 `arith` 后于 [2.4 节](04-full-scalar-and-scf.md) 统一增量扩展。

## 2. 核心代码实现（附逐行注释）

在 `TritonCoralToLLVM.cpp` 中按下面 3 个步骤插入代码。

### Step 1 抽出全局 `i32` 指针的统一判断函数

把下面函数放在匿名命名空间内、**`LoadLowering` 和 `StoreLowering` 之前**（否则 C++ 编译器在解析两个 Pattern 时会报 `isGlobalI32Pointer` 未声明）：

```cpp
// 统一校验：类型必须是 Triton 指针 !tt.ptr<T>，且位于全局地址空间、指向 32 位整数 i32。
// 签名类型转换（TypeConverter）与访存 Pattern（Load/Store）共用这条规则，保证范围一致。
bool isGlobalI32Pointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer &&
         pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         pointer.getPointeeType().isInteger(32);
}
```

### Step 2 加入 `LoadLowering` 与 `StoreLowering`

插在 `ReturnLowering` 和 `ConvertTritonCoralToLLVM` 之间：

```cpp
// Pattern 3：把无掩码的标量 tt.load 改写成 llvm.load。
struct LoadLowering : OpConversionPattern<tt::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // 1. 注意看清 op 和 adaptor 的分工：
    //    - 用原始 op.getPtr() 检查转换前的 !tt.ptr<i32> 类型和地址空间；
    //    - adaptor.getPtr() 已经被 LLVMTypeConverter 变成不透明指针 !llvm.ptr，丢失了点类型。
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");

    // 2. 本节只开放最简单的无选项标量读取；
    //    遇到 mask / other / cache policy / volatile 时明确拒绝，交给 applyFullConversion 报错。
    if (op.getMask() || op.getOther() || op.getCachePolicy() ||
        op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar load options");

    // 3. 用 adaptor.getPtr()（已转换好的 !llvm.ptr）构造 llvm.load。
    //    alignment=1 是保守契约：仅靠类型 i32 无法证明运行时指针一定 4 字节对齐，
    //    后续由 ABI/启动器保证 4 字节对齐后再提高到 align 4。
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        op, op.getResult().getType(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};

// Pattern 4：把无掩码的标量 tt.store 改写成 llvm.store。
struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // 1. 同样从原始 op.getPtr() 校验全局标量 i32 指针。
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");

    // 2. 拒绝带 mask、cache policy 或 ignore_cta 的 store（mask 留到 2.4 节用 scf.if 保护）。
    if (op.getMask() || op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    // 3. LLVM::StoreOp 参数顺序是 (value, ptr, alignment)：
    //    adaptor.getValue() 自动接到上一步 LoadLowering 改写后的新 SSA 值；
    //    adaptor.getPtr() 是转换后的目标 !llvm.ptr。
    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
        op, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};
```

### Step 3 在 `ConvertTritonCoralToLLVM::runOnOperation()` 注册

替换原有的 `converter.addConversion(...)` 与 `patterns.add<...>()`：

```cpp
    // 复用 Step 1 的 isGlobalI32Pointer，把全局 *i32 映射为不透明指针 !llvm.ptr。
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalI32Pointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });
```

```cpp
    // 别漏掉把新写的 LoadLowering、StoreLowering 注册进 patterns！
    // 否则即使写了结构体，applyFullConversion 也不会调用它们。
    patterns.add<FuncLowering, ReturnLowering, LoadLowering, StoreLowering>(
        converter, &context);
```

## 3. 三个最容易看晕的 MLIR 细节

1. **`op.getX()` 和 `adaptor.getX()` 到底有什么区别？**
   - 在 MLIR Dialect Conversion 中，框架不会立刻把旧 Op 的操作数原地改类型，而是把已经转换好的新操作数打包进 `OpAdaptor adaptor`。
   - 所以**做类型检查看 `op`**（此时还能看到 `!tt.ptr<i32>`），**构造新 LLVM 指令传 `adaptor`**（此时已经是 `!llvm.ptr` 和改写后的 SSA 值）。
2. **`replaceOpWithNewOp` 做了什么？**
   - 它一口气完成三件事：在旧 `op` 的位置插入新 `LLVM::LoadOp` → 把所有用到旧 `op` 结果的地方（如后面的 `tt.store`）重连到新结果 → 删除旧 `op`。
3. **为什么 `align 1` 在汇编里可能看到多条 `lbu`/`sb`？**
   - 在不支持非对齐访问或保守调度的 RV32 目标上，`align 1` 的 32 位读写可能被 LLVM 拆成字节指令。这是有意为之的保守正确性；第 3–4 章加上地址对齐检查后即可改为 `align 4`，直接生成单条 `lw`/`sw`。

## 4. 增量编译与验证

本节验收在宿主完成（Triton 编译与宿主工具链检查），不启动 Coral 设备；执行与 ABI 验收见 [2.6 节](06-single-core-execution.md)。

在 `triton-coral` 根目录增量构建并编译 `scalar_copy`：

```bash
./scripts/build-coral.sh
```

把下面存为 `/tmp/coral-ch02/scalar_copy.py`：

```python
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def scalar_copy(X, Y):
    value = tl.load(X)
    tl.store(Y, value)


source = ASTSource(scalar_copy, {"X": "*i32", "Y": "*i32"})
target = GPUTarget("coral", "coral-rv32", 1)
compiled = triton.compile(source, target=target)

print(compiled.asm["llir"])
Path("/tmp/coral-ch02/scalar_copy.ll").write_text(compiled.asm["llir"])
```

```bash
TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1 .venv/bin/python /tmp/coral-ch02/scalar_copy.py
```

在 `scalar_copy.ll` 中应看到：

```llvm
define void @scalar_copy(ptr %0, ptr %1) {
  %3 = load i32, ptr %0, align 1
  store i32 %3, ptr %1, align 1
  ret void
}
```

下一节在此基础上加入 `constexpr` 常量与 `i32` 整数加法：[2.3 标量算术：constexpr 常量与 i32 整数加法](03-scalar-arithmetic.md)。

### 关联验证脚本

完成本节后可结合 [check.py](../../examples/ch02/check.py) 与 [check_pack.py](../../examples/ch02/check_pack.py) 验证标量访存与参数打包。
