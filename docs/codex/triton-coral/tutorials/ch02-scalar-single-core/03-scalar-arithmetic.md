# 2.3 节：标量算术、constexpr 常量与整数加法

## 1. 这节课做什么

接着 2.2 的访存，实现 `tl.store(Y, tl.load(X) + DELTA)`。`DELTA: tl.constexpr` 在生成 TTIR 时已经确定，LLVM 函数仍然只有 `X` 和 `Y` 两个指针参数。这节对应 `S1-01c`，完成后用 LLVM verifier 检查真实源码生成的 IR。

## 2. 改两处原生转换代码

### A. 在 `third_party/coral/lib/TritonCoralToLLVM/CMakeLists.txt` 链接标准转换库

在现有 `LINK_LIBS` 的 `MLIRFuncToLLVM` 前增加一行。

```cmake
    MLIRArithToLLVM
```

### B. 在 `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` 接入 pattern

加入两个头文件。

```cpp
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
```

在 `runOnOperation()` 取得 `module` 后、构造 `LowerToLLVMOptions` 前插入下面的范围检查。标准转换库还认识减法、浮点和额外类型，本节只开放标量 i32 常量和无溢出承诺的加法。

```cpp
    // 先约束本节开放的 Arith 子集，再交给标准转换库。
    WalkResult arithmetic = module.walk([](Operation *op) {
      if (op->getName().getDialectNamespace() !=
          arith::ArithDialect::getDialectNamespace())
        return WalkResult::advance();
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        if (constant.getType().isInteger(32))
          return WalkResult::advance();
      }
      // 普通 i32 加法保留回绕语义，检查原操作的溢出标志。
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (add.getType().isInteger(32) &&
            add.getOverflowFlags() == arith::IntegerOverflowFlags::none)
          return WalkResult::advance();
      }
      op->emitOpError("Coral scalar arithmetic supports i32 constant and unflagged addi");
      return WalkResult::interrupt();
    });
    if (arithmetic.wasInterrupted()) {
      signalPassFailure();
      return;
    }
```

在 `LLVMConversionTarget` 的目标配置中把 Arith 标为非法源方言。在 `patterns.add<...>()` 后、`applyFullConversion()` 前注册现成的转换。

```cpp
    target.addIllegalDialect<arith::ArithDialect>();
    // 注册已有 Arith pattern，将通过检查的常量和加法改写为 LLVM 操作。
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
```

把第一行放在 `target.addIllegalDialect<tt::TritonDialect>()` 后，第二行放在自有 pattern 注册后。i32 操作按 32 位模运算处理，所以 `2147483647 + 1` 的结果位模式为 `0x80000000`。在 LLVM IR 中应看到普通的 `add i32`，有 `nsw` 或 `nuw` 会给溢出引入额外语义。

### 顺着 DELTA 看两次特化

在 Python 里，`signature["DELTA"] = "constexpr"` 声明参数性质，`constexprs["DELTA"] = delta` 赋予本次编译的实际值。因此 `add7.ttir` 和 `add_neg5.ttir` 的可调用形参相同，计算里的常量不同。之后 `populateArithToLLVMConversionPatterns()` 只负责把这些已存在的 Arith op 改写成 LLVM op。

两步校验各负责一件事。`module.walk()` 约束本课接受的 Arith 子集，`applyFullConversion()` 检查剩余操作都完成了降级。减法负例能发现把标准库的所有 pattern 误当成教程开放范围的情况。验证回绕时，LLVM verifier 只能证明 IR 形式正确，最终的 `0x80000000` 需要在设备上读回。

## 3. 从 Triton 源码编译并保存产物

把 `/tmp/coral-ch02/scalar_copy.py` 复制成 `/tmp/coral-ch02/scalar_add.py`。这一次给同样的拷贝加上 `DELTA`。把 kernel 和 `source` 换成下面这段，保留 `target`、打印和保存 `.ll` 的代码。

```python
@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    value = tl.load(X)
    tl.store(Y, value + DELTA)


source = ASTSource(
    scalar_add,
    {"X": "*i32", "Y": "*i32", "DELTA": "constexpr"},
    # DELTA 参与编译期特化，设备入口只需要传 X 和 Y。
    constexprs={"DELTA": 7},
)
```

```bash
./scripts/build-coral.sh
TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1 .venv/bin/python /tmp/coral-ch02/scalar_add.py
```

LLVM IR 在 `load` 和 `store` 之间多出一条 `add i32 %value, 7`。函数参数仍只有两个指针。结果保存在 `scalar_add.ll`。

### 用 LLVM 看加法立即数

```bash
../coralnpu-compiler/out/llvm-zvt/install/bin/llc \
  -mattr=+m,+f -target-abi=ilp32 -filetype=asm \
  /tmp/coral-ch02/scalar_add.ll -o /tmp/coral-ch02/scalar_add.s
grep -w addi /tmp/coral-ch02/scalar_add.s
```

```asm
    addi a0, a0, 7
```

## 4. 通过标准

只把 `constexprs={"DELTA": 7}` 改成 `constexprs={"DELTA": -5}`，重新运行 Python 和上面的 `llc` 命令。`scalar_add.ll` 的 `add i32` 和汇编的 `addi` 都应使用 `-5`，函数参数仍是两个指针。

数值和整数回绕留到 core0 读回时验证。下一节先给生成的两指针函数准备启动入口。 [2.4 运行时入口](04-runtime-wrapper.md)
