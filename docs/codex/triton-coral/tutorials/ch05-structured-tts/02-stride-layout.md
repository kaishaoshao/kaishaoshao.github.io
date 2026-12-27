# 5.2 节：分析二维指针的基址、偏移、步长和有效范围

```text
tts.make_tptr 如何把扁平指针算术还原成二维结构化窗口（例：rows=2, cols=3, row_stride=5）：

  逻辑二维 Tile (2×3)                 物理一维连续内存（步长 row_stride = 5，每行后 2 格为 padding）
  ┌────┬────┬────┐                    ┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
  │ 00 │ 01 │ 02 │  ──── 映射到 ────►  │ 00 │ 01 │ 02 │pad │pad │ 10 │ 11 │ 12 │pad │pad │
  ├────┼────┼────┤                    └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
  │ 10 │ 11 │ 12 │                     ▲                        ▲
  └────┴────┴────┘                     base + offset            base + offset + 5 (stride[0])

  对应 IR：tts.make_tptr %base to sizes: [2, 3] strides: [%row_stride, 1] offsets: [%off0, %off1]
           ──► 经 StructuredToMemref 精确降级为 1 条零拷贝 memref.subview！
```

## 1. 这节课做什么

`S4-02` 把 `strided_bias` 的二维地址分解为基址、行列坐标和元素步长。输入 X 每行 stride 为 11，输出 Y 为 9，逻辑列数都是 7。第 5.4 节可以共用一个逻辑计算，而物理 stride 由 view 保留。

| 修改位置 | 责任 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/` 的结构化转换组件 | 从 `tt.addptr` 向上查看 `tt.splat`、`tt.expand_dims`、广播和算术，识别 `base + row*stride + col`。 |
| 同一组件的 mask 重写 | 从行和列的比较得到有效矩形。拿不到规则矩形时继续使用带掩码路径。 |

## 2. 写转换后必须形成的 strided view

完整文件是 [strided-bias.mlir](../../examples/ch05/strided-bias.mlir)。[5.6 的脚本](06-converge-structured.md#4-运行完整参考测试) 会自动读取它。若单独执行下文命令，先将文件复制到 `"$CORAL_TEST_OUT/strided-bias.mlir"`。本例只匹配 unit column stride、正行 stride、矩形 mask 和独立 X/Bias/Y 缓冲。入参描述符的逻辑尺寸须与 `m/n` 一致，`pid` 来自 3.0 的逻辑坐标。为避免算术溢出，launch 校验保证 `pid*4` 和真实缓冲访问范围可表示。未覆盖的布局继续走合法的显式索引路径或报告相应诊断。

```mlir
func.func @strided_bias(%x: memref<?x?xi32, strided<[?, 1], offset: ?>>,
                        %bias: memref<?xi32>,
                        %y: memref<?x?xi32, strided<[?, 1], offset: ?>>,
                        %m: index, %n: index, %pid: index) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %row = arith.muli %pid, %c4 : index
  %rest = arith.subi %m, %row : index
  %rows = arith.minsi %rest, %c4 : index
  %cols = arith.minsi %n, %c8 : index
  %has_rows = arith.cmpi sgt, %rows, %c0 : index
  %has_cols = arith.cmpi sgt, %cols, %c0 : index
  %nonempty = arith.andi %has_rows, %has_cols : i1
  scf.if %nonempty {
    // 行偏移和列尺寸使用元素单位。subview 继承各自的动态行 stride。
    %xt = memref.subview %x[%row, 0] [%rows, %cols] [1, 1]
      : memref<?x?xi32, strided<[?, 1], offset: ?>>
      to memref<?x?xi32, strided<[?, 1], offset: ?>>
    %bt = memref.subview %bias[0] [%cols] [1]
      : memref<?xi32> to memref<?xi32, strided<[1]>>
    %yt = memref.subview %y[%row, 0] [%rows, %cols] [1, 1]
      : memref<?x?xi32, strided<[?, 1], offset: ?>>
      to memref<?x?xi32, strided<[?, 1], offset: ?>>
    linalg.generic {
      indexing_maps = [affine_map<(r, c) -> (r, c)>,
                       affine_map<(r, c) -> (c)>,
                       affine_map<(r, c) -> (r, c)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%xt, %bt : memref<?x?xi32, strided<[?, 1], offset: ?>>,
                    memref<?xi32, strided<[1]>>)
      outs(%yt : memref<?x?xi32, strided<[?, 1], offset: ?>>) {
    ^bb0(%xval: i32, %bval: i32, %old: i32):
      %sum = arith.addi %xval, %bval : i32
      linalg.yield %sum : i32
    }
  }
  return
}
```

5.1 的 `tts.get_structured_state` 是分析与重写的占位。真正的 view 只在分解成功、得到有效尺寸之后生成。这个示例直接展示可写入的 buffer 形式，5.4 还有 tensor 形式，用于先做计算变换再 bufferize。

## 3. 把地址分析接到转换代码

[完整 SSA 匹配代码](../../examples/ch05/strided_lowering.py) 从真实 Triton TTIR 取出唯一的 `tt.store`，逐层检查 mask、load、广播和实际基指针。它从 `tt.make_range` 推导 `BM/BN`，并分别验证 X 使用 `SX`、Y 使用 `SY`。例如，下列代码检查最外层的列偏移与内层的行偏移。两个源操作必须复用 mask 中的同一组行列 SSA。

```python
    def check_view(ptr, base, stride):
        address = producer(ptr, "tt.addptr", 2)
        same(axis_expand(unary(address.get_operand(1), "tt.broadcast"), 0), cols)
        row_ptr = producer(unary(address.get_operand(0), "tt.broadcast"), "tt.addptr", 2)
        same(unary(row_ptr.get_operand(0), "tt.splat"), base)
        offset = producer(row_ptr.get_operand(1), "arith.muli", 2)
        same(axis_expand(offset.get_operand(0), 1), rows)
        same(unary(offset.get_operand(1), "tt.splat"), stride)
```

教学 runner 用通过验证的参数实例化上面的 MLIR。在正式 C++ 转换中，把下面的 builder 放在结构化转换组件中。在非空分支分别给 X、Y 调用，传入 5.5 的内部描述符、计算好的行起点与有效尺寸。列偏移固定为 0，两个相对 stride 均为 1，底层行步长从各自原视图保留。CMake 链接 `MLIRMemRefDialect`，pass 声明依赖 `mlir::memref::MemRefDialect`。 [完整 C++ 文件](../../examples/ch05/StructuredBuilders.cpp)

```cpp
Value createRowMajorTile(OpBuilder &builder, Location loc, Value base,
                         Value row, Value rows, Value cols) {
  // Called inside the nonempty branch. Relative strides of 1 keep the
  // base descriptor's physical row stride, which may be dynamic.
  const auto zero = builder.getIndexAttr(0);
  const auto one = builder.getIndexAttr(1);
  return memref::SubViewOp::create(builder, loc, base,
                                  ArrayRef<OpFoldResult>{row, zero},
                                  ArrayRef<OpFoldResult>{rows, cols},
                                  ArrayRef<OpFoldResult>{one, one})
      .getResult();
}
```

## 4. 手算第二个 program

`M=5,N=7,BM=4,BN=8` 时，`pid=1` 得到 `row=4`。X 最后一行从元素 44 开始，Y 从元素 36 开始。切片形状 `1×7`，输入读到元素 50，输出写到 42。Y 下标 43、44 为本行 padding，保持初值。遇到全空 program，在创建 view 前退出，避免非法起始偏移。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/strided-bias.mlir" -o /dev/null
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S4 --case S4.stride-broadcast \
  --output "$CORAL_TEST_OUT/s4-stride"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=STRIDE \
  --input-file="$CORAL_TEST_OUT/s4-stride/S4.stride-broadcast.0.ttir"
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py \
  -k test_access_oracle_known_masks_and_strides -v
```

运行 [5.6 参考测试](06-converge-structured.md#4-运行完整参考测试) 后，打开 `strided-from-ttir.mlir` 查动态 stride 和 X/Y 的 `memref.subview`。将第一个 `arith.cmpi slt` 换成 `sge` 的合法 TTIR 会被矩形匹配拒绝。带 `--qemu` 运行时，从 RV32 执行结果核对所有 45 个物理输出位置。正式 pass 用同一输入与断言检查自己的产物。保留 `S4.stride-broadcast` 的 AOT/JIT 读回及 padding 断言。 [独立参考](../../examples/stage_cases/s4_structured.py)

## 4.5 完整 C++ 指针与掩码分析（`PtrAnalysis.cpp`）

为了不局限于手工模式匹配，教程在 [examples/ch05/PtrAnalysis.h](../../examples/ch05/PtrAnalysis.h) 与 [examples/ch05/PtrAnalysis.cpp](../../examples/ch05/PtrAnalysis.cpp) 提供了完整的 `triton-shared` 风格逆向分析实现（已用 LLVM 24 `-Wall -Wextra -Werror` 编过）：

- **`PtrState`（仿射指针状态）**：记录 `(source, sizes, strides, offsets, shape, order)`，通过 `addState()`（对应 `tt.addptr`/`arith.addi`）、`mulScalar()`（对应 `offs_m * stride_m`）、`expandDim()`（对应 `tt.expand_dims`）与 `broadcastTo()`（对应 `tt.broadcast`，广播维步长自动置 `0`）逐层回溯任意维度指针表达式，最终调用 `createMakeTensorPtrOp()` 发射 `tts.make_tptr`；若发现两个独立基指针相加或非仿射间接查表（如 `X[idx[i]]`），则置 `structured = false`，优雅回退到 `tts.gather` / `tts.scatter`。
- **`MaskState`（前缀掩码状态）**：`analyzePrefixBound()` 将 `start + arange(0, BLOCK) < bound` 归约为每维有效长度 `clamp(bound - start, 0, tileSize)`，`analyzeAnd()` 将二维 `(row < M) & (col < N)` 合并成逐维 `mask_dims = [valid_m, valid_n]`，直接喂给 `tts.load` / `tts.store`。

## 完整的 MemRef 视图构造代码

下面的构造器放在公开 ABI 到内部计算的桥接之后使用。转换 pass 先从 TTIR 证明父缓冲区、行起点和有效矩形，再把这些值交给构造器。5.3 用同一个编译单元中的循环构造器保留动态迭代。

### `StructuredBuilders.cpp`

```cpp
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::triton::coral {

Value createRowMajorTile(OpBuilder &builder, Location loc, Value base,
                         Value row, Value rows, Value cols) {
  // Called inside the nonempty branch. Relative strides of 1 keep the
  // base descriptor's physical row stride, which may be dynamic.
  const auto zero = builder.getIndexAttr(0);
  const auto one = builder.getIndexAttr(1);
  return memref::SubViewOp::create(builder, loc, base,
                                  ArrayRef<OpFoldResult>{row, zero},
                                  ArrayRef<OpFoldResult>{rows, cols},
                                  ArrayRef<OpFoldResult>{one, one})
      .getResult();
}

Value emitColumnSum(OpBuilder &builder, Location loc, Value input,
                    Value col, Value rounds, Value rowStride) {
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  Value initial = arith::ConstantIntOp::create(builder, loc, 0, 32);
  // Carry both the element offset and the value; zero rounds return initial.
  auto loop = scf::ForOp::create(
      builder, loc, zero, rounds, one, ValueRange{col, initial},
      [&](OpBuilder &body, Location at, Value, ValueRange state) {
        Value data = memref::LoadOp::create(body, at, input, ValueRange{state[0]});
        Value offset = arith::AddIOp::create(body, at, state[0], rowStride);
        Value sum = arith::AddIOp::create(body, at, state[1], data);
        scf::YieldOp::create(body, at, ValueRange{offset, sum});
      });
  return loop.getResult(1);
}

} // namespace mlir::triton::coral
```

## 正式结构化阶段的二维访存实现

将下面两个文件存入 `third_party/coral/backend/`。匹配器从真实 TTIR 检查 mask、地址、行列及小块大小，选择由已验证的 SSA 布局参数实例化的 MemRef/Linalg 模板。5.6 的标准 JIT 测试会核对五行、不同输入输出 stride 和尾部哨兵。

### `strided_lowering.py`

```python
"""Match the strided_bias TTIR dataflow and emit its bounded Linalg specialization."""
from pathlib import Path
import re

from triton._C.libtriton import ir

RUNTIME_SIGNATURE = ("*i32", "*i32", "*i32", "i32", "i32", "i32", "i32")
SIGNED_LT = 2


def lower_strided_bias(path, *, with_shape=False):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    name = module.get_entry_func_name()
    if not module.verify() or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("expected verified TTIR with one public entry")
    func = module.get_function(name)
    if tuple(module.get_function_signature(func)) != RUNTIME_SIGNATURE:
        raise ValueError("expected X, Bias, Y, M, N, SX and SY")

    operations = []
    module.walk(lambda op: operations.append(op))
    functions = [op for op in operations if op.get_name() == "tt.func"]
    body = [op for op in operations if op.get_name() not in ("builtin.module", "tt.func")]
    if len(functions) != 1 or not body or body[-1].get_name() != "tt.return":
        raise ValueError("expected a single straight-line kernel")
    entry = body[-1].get_block()
    args = [entry.get_argument(i) for i in range(len(RUNTIME_SIGNATURE))]
    x, bias, y, m, n, sx, sy = args
    if [str(arg.get_type()) for arg in args] != ["!tt.ptr<i32>"] * 3 + ["i32"] * 4:
        raise ValueError("expected global i32 buffers and i32 scalars")
    if any(op.get_num_regions() or op.get_block().id() != entry.id() for op in body):
        raise ValueError("expected straight-line operations in one block")
    stores = [op for op in body if op.get_name() == "tt.store"]
    if len(stores) != 1 or stores[0].get_num_operands() != 3:
        raise ValueError("expected one masked store")
    producer_by_value = {op.get_result(0).id(): op for op in body if op.get_num_results() == 1}
    used = set()

    def producer(value, kind, count):
        op = producer_by_value.get(value.id())
        if op is None or op.get_name() != kind or op.get_num_operands() != count:
            raise ValueError(f"expected {kind} in strided_bias dataflow")
        used.add(value.id())
        return op

    def same(value, expected):
        if value.id() != expected.id():
            raise ValueError("unexpected SSA operand in strided_bias")

    def unary(value, kind):
        return producer(value, kind, 1).get_operand(0)

    def axis_expand(value, axis):
        op = producer(value, "tt.expand_dims", 1)
        if op.get_int_attr("axis") != axis:
            raise ValueError("unexpected broadcast axis")
        return op.get_operand(0)

    def check_range(value):
        op = producer(value, "tt.make_range", 0)
        end = op.get_int_attr("end")
        if op.get_int_attr("start") != 0 or end is None or not 1 <= end <= 64:
            raise ValueError("expected a bounded zero-based tile")
        return end

    def less_than(value, limit):
        op = producer(value, "arith.cmpi", 2)
        if op.get_int_attr("predicate") != SIGNED_LT:
            raise ValueError("expected the signed rectangular mask")
        same(unary(op.get_operand(1), "tt.splat"), limit)
        return op.get_operand(0)

    def check_memory(op):
        if (op.get_bool_attr("isVolatile") or op.get_bool_attr("ignore_cta")
                or any(op.get_int_attr(name) not in (None, 0) for name in ("cache", "evict"))):
            raise ValueError("unsupported strided memory options")

    store = stores[0]
    check_memory(store)
    valid = store.get_operand(2)
    mask = producer(valid, "arith.andi", 2)
    # Establish shared logical row/column SSA values from the actual store mask.
    rows = axis_expand(less_than(unary(mask.get_operand(0), "tt.broadcast"), m), 1)
    cols = axis_expand(less_than(unary(mask.get_operand(1), "tt.broadcast"), n), 0)
    row_add = producer(rows, "arith.addi", 2)
    bm, bn = check_range(row_add.get_operand(1)), check_range(cols)
    row_base = producer(unary(row_add.get_operand(0), "tt.splat"), "arith.muli", 2)
    if (producer(row_base.get_operand(0), "tt.get_program_id", 0).get_int_attr("axis") != 0
            or producer(row_base.get_operand(1), "arith.constant", 0).get_constant_value() != bm):
        raise ValueError("expected pid.x times the row tile size")
    if valid.get_shape() != [bm, bn]:
        raise ValueError("mask dimensions must match the row and column ranges")

    def check_view(ptr, base, stride):
        # TTIR spells base + row*stride first, then broadcasts the column offset.
        address = producer(ptr, "tt.addptr", 2)
        same(axis_expand(unary(address.get_operand(1), "tt.broadcast"), 0), cols)
        row_ptr = producer(unary(address.get_operand(0), "tt.broadcast"), "tt.addptr", 2)
        same(unary(row_ptr.get_operand(0), "tt.splat"), base)
        offset = producer(row_ptr.get_operand(1), "arith.muli", 2)
        same(axis_expand(offset.get_operand(0), 1), rows)
        same(unary(offset.get_operand(1), "tt.splat"), stride)

    def masked_load(value):
        load = producer(value, "tt.load", 3)
        check_memory(load)
        if producer(load.get_operand(2), "arith.constant", 0).get_constant_value() != 0:
            raise ValueError("expected zero other on the supported load")
        return load

    added = producer(store.get_operand(1), "arith.addi", 2)
    data = masked_load(added.get_operand(0))
    same(data.get_operand(1), valid)
    check_view(data.get_operand(0), x, sx)
    check_view(store.get_operand(0), y, sy)
    bias_load = masked_load(axis_expand(unary(added.get_operand(1), "tt.broadcast"), 0))
    same(less_than(bias_load.get_operand(1), n), cols)
    bias_ptr = producer(bias_load.get_operand(0), "tt.addptr", 2)
    same(unary(bias_ptr.get_operand(0), "tt.splat"), bias)
    same(bias_ptr.get_operand(1), cols)

    for op in body:
        tag = op.get_name()
        if tag in ("tt.store", "tt.return"):
            continue
        if op.get_num_results() == 1 and op.get_result(0).id() in used:
            continue
        if tag == "arith.constant" and str(op.get_result(0).get_type()) == "i32" and op.get_constant_value() == 0:
            continue  # The front end may retain an unused scalar before splatting other.
        raise ValueError(f"unmatched TTIR operation {tag}")

    # Use the lesson's result shape, with sizes obtained from matched TTIR SSA.
    template = Path(__file__).with_name("strided-bias.mlir").read_text()
    source = (template.replace("@strided_bias(", f"@{name}(", 1)
            .replace("%c4 = arith.constant 4", f"%c4 = arith.constant {bm}", 1)
            .replace("%c8 = arith.constant 8", f"%c8 = arith.constant {bn}", 1))
    return (source, (bm, bn)) if with_shape else source
```

### `strided-bias.mlir`

完整 MLIR 内容已在本节 [第 2 节：写转换后必须形成的 strided view](#2-写转换后必须形成的-strided-view) 展示，对应源文件 [examples/ch05/strided-bias.mlir](../../examples/ch05/strided-bias.mlir)（此处不再重复粘贴）。

---

## 导航

- 上一节：[5.1 节：实现完整 6-Op `tts` 结构化方言（对标 triton-shared）](01-tts-subset.md)
- 下一节：[5.3 节：让循环状态与运行时分支保持源语义](03-loop-dynamic-branch.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

### 完整头文件 `PtrAnalysis.h`

对应 [examples/ch05/PtrAnalysis.h](../../examples/ch05/PtrAnalysis.h)（`PtrState` / `MaskState` / `resolveLoopStructuredState` 声明）：

```cpp
#ifndef CORAL_TTS_PTR_ANALYSIS_H
#define CORAL_TTS_PTR_ANALYSIS_H

#include "TritonStructured.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::tts {

/// Structured pointer descriptor recovered by backward PtrAnalysis (triton-shared aligned):
/// Represents a multi-dimensional view:
///   addr(i_0, ..., i_{r-1}) = source + sum_d (offsets[d] + i_d * strides[d])
struct PtrState {
  Value source;                       // Base memref pointer
  SmallVector<OpFoldResult> sizes;    // Static or dynamic tile extents per dim
  SmallVector<OpFoldResult> strides;  // Element stride per dim (0 = broadcast dim)
  SmallVector<OpFoldResult> offsets;  // Starting element offset per dim
  SmallVector<OpFoldResult> shape;    // Optional parent bounds (for modulo/wrap checks)
  SmallVector<int32_t> order;         // Minor-to-major layout order (e.g. [1, 0] row-major)
  bool structured = true;             // False -> fallback to tts.gather / tts.scatter

  int64_t getRank() const { return static_cast<int64_t>(sizes.size()); }
  bool isStructured() const { return structured && static_cast<bool>(source); }

  /// Combine two affine pointer/offset states (e.g. tt.addptr or arith.addi on ranges).
  LogicalResult addState(const PtrState &lhs, const PtrState &rhs,
                         Location loc, OpBuilder &builder);

  /// Scale an affine index state by a loop-invariant scalar (e.g. offs_m * stride_m).
  LogicalResult mulScalar(const PtrState &lhs, OpFoldResult scale,
                          Location loc, OpBuilder &builder);

  /// Insert a broadcast dimension of size 1 (tt.expand_dims).
  void expandDim(int64_t axis, OpBuilder &builder);

  /// Broadcast unit dimensions to targetShape (tt.broadcast), setting stride=0 on broadcast axes.
  LogicalResult broadcastTo(ArrayRef<int64_t> targetShape, OpBuilder &builder);

  /// Materialize `tts.make_tptr` from this analyzed PtrState.
  MakeTensorPtrOp createMakeTensorPtrOp(Location loc, OpBuilder &builder) const;
};

/// Structured prefix mask descriptor recovered by MaskAnalysis:
/// Matches `(offs_0 < bound_0) & (offs_1 < bound_1) & ...` into per-dimension valid extents.
struct MaskState {
  SmallVector<OpFoldResult> dims;     // Valid element count per dimension (0 <= dims[d] <= tile[d])
  bool structured = true;             // False -> irregular/holed mask; fallback to gather/scatter

  bool isStructured() const { return structured && !dims.empty(); }

  /// Analyze a 1D prefix comparison `start + range(0, tileSize) < bound`.
  LogicalResult analyzePrefixBound(OpFoldResult start, int64_t tileSize,
                                   OpFoldResult bound, Location loc, OpBuilder &builder);

  /// Combine two masks via logical AND (e.g. 2D `(row < M) & (col < N)`).
  LogicalResult analyzeAnd(const MaskState &lhs, const MaskState &rhs,
                           Location loc, OpBuilder &builder);
};

/// Resolve a `tts.get_structured_state` placeholder inside an `scf.for` loop once
/// PtrAnalysis has computed the loop-carried structured offsets and strides.
LogicalResult resolveLoopStructuredState(GetStructuredStateOp op, Value structured,
                                         ValueRange offsets, ValueRange strides,
                                         PatternRewriter &rewriter);

} // namespace mlir::tts

#endif // CORAL_TTS_PTR_ANALYSIS_H
```
