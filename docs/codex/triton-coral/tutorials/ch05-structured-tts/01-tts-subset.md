# 5.1 节：移植 Triton Ascend 的最小 tts 子集

## 1. 这节课做什么

本节是独立的 TTS 移植练习。5.6 的首批正式结构化模式使用标准 SCF、Linalg 和 MemRef。任务 `S4-01` 从 `strided_bias` 的二维 stride 和 `loop_sum` 的循环访存出发，分析地址如何从 TTIR 转到 SCF、Tensor 和 Linalg。`tts` 在这里承担结构化指针分析与下一步 IR 重写之间的状态交接。

`TritonStructured` 定义在 **Triton Ascend** 的 `third_party/ascend/include/Dialect/TritonStructured/IR/TritonStructuredDialect.td`，注册名为 `tts`，C++ 命名空间为 `mlir::tts`。`tts.get_structured_state` 是指针分析用的占位操作，携带结构化值以及 offset、stride。AscendNPU-IR 的架构文档另列 HFusion、HIVM、HACC、Annotation 和 Scope。 [Triton Ascend 的 tts 定义](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/include/Dialect/TritonStructured/IR/TritonStructuredDialect.td) · [AscendNPU-IR 架构](https://github.com/Ascend/AscendNPU-IR/blob/master/docs/source/zh_cn/introduction/architecture.md)

在 Coral 工程中可以把移植代码放在 `third_party/coral/include/Dialect/TritonStructured/` 和配套的 `lib/Dialect/TritonStructured/`。目录归 Coral 后端维护，方言名由 TableGen 的 `let name = "tts"` 决定。在本节独立练习中由加载接口注册 `tts`。`tts.get_structured_state` 与后续 `coral.tile_mma` 各属自己的命名空间。如果按计划把两者都注册，`tts` 计作移植进来的方言，`coral` 计作 Coral 自研目标方言。

## 2. 先定位完整代码与测试

本章的 IR、lowering 与测试在 [examples/ch05/run.py](../../examples/ch05/run.py) 中，可以按 [5.6 的完整命令](06-converge-structured.md#4-运行完整参考测试) 验证。先用 [check_native.py](../../examples/ch05/check_native.py) 核对移植源码与 TableGen；数值实验可以先独立运行。5.2 用真实 TTIR 验证矩形地址模式，5.6 用锁定 SDK 验证 TTS TableGen 和 C++ 源码。

## 3. 固定并注册最小方言

以下操作在 `triton-coral` 根目录执行。固定来源 `5a0947cc96edfdca91b986cb3f82f02cc2e54262`，只移植方言声明、op 与 verifier。保留来源提交和上游许可声明。`PtrAnalysis` 的 Coral 子集从 5.2 开始写。

```bash
src=$(mktemp -d /tmp/coral-tts-source-XXXXXX)
git -C "$src" init -q
git -C "$src" fetch --depth 1 https://github.com/triton-lang/triton-ascend.git \
  5a0947cc96edfdca91b986cb3f82f02cc2e54262
git -C "$src" checkout --detach FETCH_HEAD

for side in include lib; do
  dest="third_party/coral/$side/Dialect/TritonStructured/IR"
  mkdir -p "$dest"
  cp "$src"/third_party/ascend/"$side"/Dialect/TritonStructured/IR/* "$dest/"
done
```

锁定的 LLVM 24 已不提供方言级 `usePropertiesForAttributes` 字段。移植后在 `TritonStructuredDialect.td` 删掉这一行，其余 `AttrSizedResultSegments` 和 verifier 都保留。保持仓库现有的 C++20 编译设置。

```diff
-  let usePropertiesForAttributes = 1;
```

移植前确认这些目标名在本项目唯一。在 Coral 根 `CMakeLists.txt` 中，由 include 和 lib 两棵树各进入一次，再从插件链接 `TritonStructuredIR`。放在现有 `if(TRITON_BUILD_PYTHON_MODULE)` 内，先添加 include、lib，再创建插件。

```cmake
# 生成文件路径与上游头文件 #include 一致。
add_subdirectory(include/Dialect/TritonStructured/IR)
add_subdirectory(lib/Dialect/TritonStructured/IR)
# 在现有 add_triton_plugin(TritonCoral ...) 的 LINK_LIBS 添加：
#   TritonStructuredIR
```

在 `triton_coral.cc` 增加头文件，然后在初始化 Coral 模块的函数里暴露加载接口。验证这一条 TTS 移植路线时，`backend/compiler.py` 的 `load_dialects()` 调用 `coral.load_structured_dialects(context)`。增量编译后启用这个方法。在 `CoralBackend` 中替换原来的空实现。

```python
  def load_dialects(self, context):
    # 载入结构化转换要生成的方言，随后按 5.6 注册 Bufferization 接口。
    coral.load_structured_dialects(context)
```

```cpp
#include "Dialect/TritonStructured/IR/TritonStructuredDialect.h"

// 放到现有 init_triton_coral 的函数体。
m.def("load_structured_dialects", [](mlir::MLIRContext &context) {
  context.loadDialect<mlir::tts::TritonStructuredDialect>();
});
```

移植头里若带有全局 `using namespace`，可改用局部限定名，避免污染其他 conversion 头文件。先检查 TableGen、库与绑定，再接指针重写。

```bash
cmake --build build/coral-llvm24 --target triton --parallel 4
.venv/bin/python - <<'PY'
from triton._C.libtriton import coral, ir

context = ir.context()
ir.load_dialects(context)
coral.load_structured_dialects(context)
print("loaded Coral TTS dialect")
PY
```

## 4. 在转换流水线里放在哪里

```text
TTIR 地址表达
    → 结构化指针分析，供重写使用的 offset/stride 可经 tts 暂存
    → SCF 显式传递循环状态
    → Tensor/Linalg 表达计算，Bufferization 落到 memref
```

先看真实 TTIR 中的 `tt.addptr`、mask 和循环。固定 Triton Ascend 源码提交后，在 Coral 的转换组件中接所需的最小接口。分析和重写要约定偏移单位。本例用元素偏移，最后由类型大小换算字节地址。重写后，跨迭代状态应当是可追踪的 SSA 值。`tts` 属于这个交接点。对已经能还原成基址和规则 stride 的访存，可用标准 `memref` view 表达物理布局。间接索引以及不能折成规则边界的 mask 继续用显式索引和逐 lane 谓词表达。

下面只展示 offset 的递推，实际访存还要用基址和 mask。

```mlir
// offset 是元素偏移。循环体用本轮值，回边再传递下一轮的 offset。
%last = scf.for %i = %c0 to %rows step %c1
    iter_args(%offset = %initial_offset) -> (index) {
  %next = arith.addi %offset, %row_stride : index
  scf.yield %next : index
}
```

解析出实际状态后，用已分析的值替换占位 op 的每个结果。下面的 helper 放在 `TritonCoralToLLVM.cpp` 的结构化转换里，包含本节的 TTS 头与 `mlir/IR/PatternMatch.h`。匹配时只在已验证的地址模式上调用，offset 与 stride 的段长由 op 的结果分段记录。

```cpp
static mlir::LogicalResult resolveStructuredState(
    mlir::tts::GetStructuredStateOp op, mlir::Value structured,
    mlir::ValueRange offsets, mlir::ValueRange strides,
    mlir::PatternRewriter &rewriter) {
  if (structured.getType() != op.getStructured().getType() ||
      !llvm::equal(offsets.getTypes(), op.getOffsets().getTypes()) ||
      !llvm::equal(strides.getTypes(), op.getStrides().getTypes()))
    return rewriter.notifyMatchFailure(op, "inconsistent structured pointer state");

  // 结果顺序与 TableGen 一致。替换后 scf.for 直接引用真实 offset/stride。
  llvm::SmallVector<mlir::Value> replacements{structured};
  llvm::append_range(replacements, offsets);
  llvm::append_range(replacements, strides);
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}
```

匹配失败时保留诊断或走已定义的显式索引路径。每个成功渡过这一步的 module 进入 Bufferization 前都应清除所有状态占位。

## 5. 测试与验证

按 [第一次运行](../../README.md#第一次运行) 配好环境，先观察两个已有标准 Triton kernel 的 TTIR。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 \
  --case S4.stride-broadcast --case S4.loop.r3 \
  --output "$CORAL_TEST_OUT/s4-structured-inputs"
```

预期：打印 `FRONTEND ONLY (coral): 2 TTIR specializations verified.`；输出目录含 `S4.stride-broadcast.0.ttir` 与 `S4.loop.r3.0.ttir`。

转换组件注册后，用 lit 核对四点：二维行步长仍由运行时参数决定，循环回边携带 offset，零次迭代保留初值，进入 Bufferization 前结构状态占位已经消除。设备测试沿用相同源码和参考值，分别检查二维 padding 与循环结果。 [阶段用例与参考](../../examples/stage_cases/s4_structured.py)

接下来做 [5.2 二维地址分析](02-stride-layout.md)。Coral 自己的拟议方言从 [ch07 的核内 tile 表示](../ch07-matrix-zvt/02-tile-representation.md) 开始。
