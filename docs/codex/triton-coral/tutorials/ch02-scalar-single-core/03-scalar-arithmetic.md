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
    WalkResult arithmetic = module.walk([](Operation *op) {
      if (op->getName().getDialectNamespace() !=
          arith::ArithDialect::getDialectNamespace())
        return WalkResult::advance();
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        if (constant.getType().isInteger(32))
          return WalkResult::advance();
      }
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
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
```

把第一行放在 `target.addIllegalDialect<tt::TritonDialect>()` 后，第二行放在自有 pattern 注册后。i32 操作按 32 位模运算处理，所以 `2147483647 + 1` 的结果位模式为 `0x80000000`。在 LLVM IR 中应看到普通的 `add i32`，有 `nsw` 或 `nuw` 会给溢出引入额外语义。

### 顺着 DELTA 看两次特化

在 Python 里，`signature["DELTA"] = "constexpr"` 声明参数性质，`constexprs["DELTA"] = delta` 赋予本次编译的实际值。因此 `add7.ttir` 和 `add_neg5.ttir` 的可调用形参相同，计算里的常量不同。之后 `populateArithToLLVMConversionPatterns()` 只负责把这些已存在的 Arith op 改写成 LLVM op。

两步校验各负责一件事。`module.walk()` 约束本课接受的 Arith 子集，`applyFullConversion()` 检查剩余操作都完成了降级。减法负例能发现把标准库的所有 pattern 误当成教程开放范围的情况。验证回绕时，LLVM verifier 只能证明 IR 形式正确，最终的 `0x80000000` 需要在设备上读回。

## 3. 从 Triton 源码编译并保存产物

在 Triton 根目录执行。[测试入口](../../examples/ch02/check.py) 会重跑空 kernel 和拷贝，并分别编译 `DELTA=7、-5、1` 三个特化。

```bash
./scripts/build-coral.sh
.venv/bin/python /home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral/examples/ch02/check.py add
```

## 4. 通过标准

预期打印 `PASS ch02 add`。在脚本打印的目录里查看 `add7.ll`、`add_neg5.ll` 和 `add1.ll`。每份 IR 都应使用两个指针参数，并含对应的普通 `add i32`，保留加法回绕。`scalar_sub.log` 应保存减法不在本节开放范围内的诊断。

加法结果和 INT32_MAX 回绕留到 [2.8 的 core0 报告](08-scalar-report.md) 读回。下一节 [2.4](04-runtime-wrapper.md) 先检查设备入口的参数绑定。
