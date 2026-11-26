# 7.1 节：提供 Coral 真实 dot 形状和类型契约

## 1. 这节课做什么

`S8-01` 在现有 `backend/compiler.py` 暴露 INT8 dot 的目标下界，让标准 Triton 生成真实 `tt.dot`。区分 `tl.dot` 的逻辑 tile 和芯片实际计算子块。

## 2. 接入前端与后端 verifier

把 [dot_contract.py](../../examples/ch07/dot_contract.py) 的两个函数放到 `backend/compiler.py` 的模块级作用域。前端回调给出目标下界，转换时再用形状检查限制首版叶函数支持的组合。

```python
import triton.language as tl

MIN_DOT = (16, 16, 32)
HW_STEP = (16, 16, 4)


def min_dot_size(lhs, rhs):
    if lhs.scalar != tl.int8 or rhs.scalar != tl.int8:
        raise ValueError("NC_UNSUPPORTED_DTYPE")
    return MIN_DOT


def verify_tile(m, n, k):
    if (m, n, k) != MIN_DOT:
        raise ValueError("NC_UNSUPPORTED_SHAPE")
```

在 `get_codegen_implementation()` 保留已有字典，加入同名回调。

```python
implementation["min_dot_size"] = min_dot_size
```

当前首批逻辑 tile 固定为 `16×16×32`。在 matrix conversion 再调用等价的 `verify_tile()`，检查实际形状、操作数 signed INT8、累加器 INT32。硬件 Zvt 每个叶函数处理 `16×16×4`，因此逻辑 K=32 会发生多个 K 子块的累加。运行时 M/N/K 的最后一块允许不整除。

### 在结构化转换中处理真实的 `tt.dot`

把 [DotToLinalg.cpp](../../examples/ch07/DotToLinalg.cpp) 放到现有 `third_party/coral/lib/TritonCoralToLLVM/`，加到同目录的库目标，并链接 `MLIRLinalgDialect`。在第 5 章的结构化 pass 增加下面的声明和注册，保留原有的指针、mask、循环及函数规则。Linalg 方言需加入 `getDependentDialects()`。

```cpp
// 文件作用域。声明对应 DotToLinalg.cpp 中的定义。
void addCoralDotPatterns(mlir::TypeConverter &, mlir::RewritePatternSet &);

// 在既有 conversion target 和 rules 创建后，applyPartialConversion 之前。
target.addLegalDialect<mlir::linalg::LinalgDialect>();
target.addIllegalOp<mlir::triton::DotOp>();
addCoralDotPatterns(converter, patterns);
```

`DotToLinalg` 读取 `tt.dot` 的 A、B、C 三个 SSA operand。第一批接受 `16×16×32` 的有符号 INT8 累加到 I32。返回的 tensor 以输入的 C 为 destination，循环第二次执行时继续加到旧值。编译器只在明确匹配的输入类型和形状上启用这条路径。8.5 复用这里的转换接 FP16。

## 3. 验证

先跑 [7.4](04-single-core-matrix.md#3-运行参考代码与设备验收) 的独立参考，观察真实 TTIR 和 `BK=16` 负例。移入正式后端以后，改用正式 options 生成 TTIR：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S8 \
  --case S8.dot.16x16x32.mask1 --backend-options --output "$CORAL_TEST_OUT/s8-dot-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=DOT \
  --input-file="$CORAL_TEST_OUT/s8-dot-ir/S8.dot.16x16x32.mask1.0.ttir"
```

参考脚本含 `--tutorial-dot-contract`，只用于已确定的 dot 下界预览。正式编译应由本节 callback 生效。
