# 3.4 节：覆盖长度、布局别名和 BLOCK 的正负边界

## 1. 这节课做什么（编译期边界 vs 启动期边界）

`S2-04` 是第 3 章（单核 AOT 阶段 `G2`）的边界收口课。很多非法输入如果只靠测试脚本拦，正式后端就会产出错误 ELF 或在硬件上静默写坏内存；因此本节把正负边界明确拆成**编译器侧（C++ 编译期拦截）**与**宿主运行时侧（Python 启动期拦截）**两层：

| 边界类别 | 拦截时机 | 负责文件 | 典型用例 |
| --- | --- | --- | --- |
| 非 2 的幂 `BLOCK`、超过单核上界（`> 1024`）、高维张量（2D+）、混用不同 `BLOCK` 长度 | **编译期** | **C++ 编译器** `BlockLowering.cpp`（`get1DStaticLen`） | `S2.bad-block`（编译期直接报错，不产出非法 ELF） |
| `tl.constexpr` 编译期分支与逐 lane `tl.where` 选择 | **编译期** | Triton 前端 + `BlockLowering.cpp`（`arith.select`） | `S2.constexpr.0` / `S2.constexpr.1` |
| 运行时 `N < 0`、缓冲区越界/未 4B 对齐、部分重叠别名（`NC_PARTIAL_ALIAS`） | **启动期（Preflight）** | **宿主运行时** `backend/block_launch.py`（第 4 章接入 `driver.py`） | `S2.inplace`（允许精确重叠）、部分重叠拒绝、`N=0` |

## 1.5 强化 C++ 编译器：`BlockLowering.cpp` 的编译期形状与上界校验

回头看 [3.1 节的 `BlockLowering.cpp`](01-vector-add-loop.md#312-新建-blockloweringcpp)，初版 `get1DStaticLen()` 只检查了 `len > 0`，还没有拦截**非 2 的幂**或**超大 `BLOCK`**。在 `third_party/coral/lib/TritonCoralToLLVM/BlockLowering.cpp` 中把 `get1DStaticLen` 强化为（同步参考 [examples/ch03/BlockLowering.cpp](../../examples/ch03/BlockLowering.cpp)）：

```cpp
// [3.4 强化] 检查张量类型是否为支持的一维静态形状 tensor<BLOCK x Elem>：
// 必须满足 1 <= BLOCK <= 1024 且为 2 的幂；超限或高维张量在编译期直接拒绝。
constexpr int64_t kMaxCoral1DBlock = 1024;

static std::optional<int64_t> get1DStaticLen(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || tensor.getRank() != 1 || !tensor.hasStaticShape() ||
      tensor.getEncoding())
    return std::nullopt;
  int64_t len = tensor.getDimSize(0);
  if (len <= 0 || len > kMaxCoral1DBlock || (len & (len - 1)) != 0)
    return std::nullopt;
  return len;
}
```

修改后增量重建 `libtriton.so`：

```bash
cmake --build build/coral-llvm24 --target triton -j12
```

在 `triton-coral` 根目录立刻验证编译期负例拦截（`BLOCK=2048` 超出上界必须编译失败，而不是静默生成超长循环）：

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python - <<'PY'
import os
os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
import triton, triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

@triton.jit
def bad_big_block(X, Y, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs))

try:
    triton.compile(
        ASTSource(bad_big_block, {"X": "*i32", "Y": "*i32"}, constexprs={"BLOCK": 2048}),
        target=GPUTarget("coral", "coral-rv32", 1),
    )
except Exception as exc:
    print("PASS: compiler rejected BLOCK=2048 at compile time:", type(exc).__name__)
else:
    raise AssertionError("expected BlockLowering to reject BLOCK=2048")
PY
```

## 2. 写入启动期检查（运行时地址与别名 Preflight）

将下面的完整代码保存为 `third_party/coral/backend/block_launch.py`。它用于本章 AOT 的连续 i32 `vector_add` 路径。调用方传入已分配缓冲的设备地址和容量，在编译特化、写入 ABI 帧或启动前调用 `validate_vector_add_launch()`。当准备其他 kernel 的启动时，按各自的布局契约检查缓冲区。

本练习验收 `BLOCK=16` 和 `BLOCK=64`。(N=0) 时仍保留一次逻辑启动，用全假 mask 验证 kernel 不访问数据。这个约定与第 4 章直接传零 Grid 的情况分别测试。精确原地成立的前提是输入和输出用同一索引映射。

```python
"""Preflight for Chapter 3's contiguous, pointwise i32 vector_add."""


def validate_block(block):
    # This exercise uses the two specializations verified by its tests.
    if type(block) is not int or block not in (16, 64):
        raise ValueError("NC_UNSUPPORTED_SHAPE")
    return block


def checked_span(buffer, byte_count):
    address, capacity = buffer
    if (type(address) is not int or type(capacity) is not int or capacity < byte_count
            or not 0 <= address < 2**32 or address % 4 or address + byte_count > 2**32
            or (byte_count and address == 0)):
        raise ValueError("NC_BUFFER_RANGE")
    return address, address + byte_count


def validate_vector_add_launch(n, block, x, y, z):
    """Return a core0 Grid for three (device address, capacity in bytes) buffers."""
    block = validate_block(block)
    if type(n) is not int or not 0 <= n < 2**31:
        raise ValueError("NC_UNSUPPORTED_SHAPE")
    nx = max(1, (n + block - 1) // block)
    if nx * block - 1 >= 2**31:
        raise ValueError("NC_UNSUPPORTED_SHAPE")

    # For these kernels, lane i reads/writes exactly element i.
    reads = (checked_span(x, 4 * n), checked_span(y, 4 * n))
    target = checked_span(z, 4 * n)
    for source in reads:
        if source != target and max(source[0], target[0]) < min(source[1], target[1]):
            raise ValueError("NC_PARTIAL_ALIAS")
    return nx, 1, 1
```

## 3. 运行正例和负例

将下面的测试保存为 `third_party/coral/unittest/L03/check_block_launch.py`。前一组断言直接调用启动前检查，后一组用手算结果说明为何要拒绝部分重叠。

```python
from runpy import run_path

validate = run_path("third_party/coral/backend/block_launch.py")["validate_vector_add_launch"]
x, y, z = (0x1000, 148), (0x2000, 148), (0x3000, 148)
assert validate(37, 16, x, y, z) == (3, 1, 1)
assert validate(37, 64, x, y, z) == (1, 1, 1)
assert validate(37, 16, x, y, x) == (3, 1, 1)
assert validate(0, 16, (0, 0), (0, 0), z) == (1, 1, 1)

for args, expected in (
    ((37, 3, x, y, z), "NC_UNSUPPORTED_SHAPE"),
    ((-1, 16, x, y, z), "NC_UNSUPPORTED_SHAPE"),
    ((37, 16, (0x1000, 144), y, z), "NC_BUFFER_RANGE"),
    ((37, 16, x, (0x2001, 148), z), "NC_BUFFER_RANGE"),
    ((37, 16, x, y, (0xFFFFFFB0, 148)), "NC_BUFFER_RANGE"),
    ((37, 16, x, y, (0x1004, 148)), "NC_PARTIAL_ALIAS"),
):
    try:
        validate(*args)
    except ValueError as error:
        assert str(error) == expected
    else:
        raise AssertionError(f"accepted {args}")

data = [1, 2, 3, 4, 0]
ordered = data.copy()
ordered[1:5] = [value + 10 for value in ordered[0:4]]
interleaved = data.copy()
for lane in range(4):
    interleaved[lane + 1] = interleaved[lane] + 10
assert ordered == [1, 11, 12, 13, 14]
assert interleaved == [1, 11, 21, 31, 41]
print("PASS: core0 BLOCK, tail, buffer bounds and alias checks")
```

从 `triton-coral` 根目录运行：

```bash
.venv/bin/python third_party/coral/unittest/L03/check_block_launch.py
```

再运行 [3.3 的 Coral RTL 网格测试脚本](03-sequential-multi-program.md)（`test_grid_rtl.py`）。它会用同一份 `vector_add` ELF 在真实单核 RTL 上回读尾块、精确原地别名和全假掩码。设备路径上的精确别名只分配和初始化一份缓冲，帧里的输入、输出 binding 指向同一地址。

## 4. 分层跑完 G2

先按 [第一次运行](../../README.md#第一次运行) 设置环境，再跑宿主测试和真实源码前端。负例 `S2.bad-block` 用设备适配器的诊断接口核对。

```bash
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py -q
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S2 \
  --case S2.constexpr.0 --case S2.constexpr.1 --case S2.mask.n37.b64 \
  --output "${CORAL_TEST_OUT:?set CORAL_TEST_OUT first}/s2/boundary-ttir"
```

3.2 与 3.3 已经直接用你自己的 C++ 后端生成的静态 RV32 ELF 在真实 Coral 单核 RTL（`coral-rvv-sim`）上跑通了尾块、空掩码与 3D Grid 读回。（教程仓库仍保留 [examples/ch04/run.py](../../examples/ch04/run.py) 作为离线原型对照，正式学习无需再走 QEMU。）

下列命令使用 [协议 2 适配器](../../README.md#真实执行适配器协议版本2) 执行累计回归，要求返回真实设备产物、启动、访问轨迹和读回数据。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S2 --cumulative --adapter "$CORAL_ADAPTER" --output "${CORAL_TEST_OUT:?set CORAL_TEST_OUT first}/s2/g2"
```

| 重点用例 | 通过时看到什么 |
| --- | --- |
| `S2.mask.n0.b16` | `N=0` 仍启动一个 program，完成标志正确，kernel 不读写数据缓冲。零 Grid 留到 S3。 |
| `S2.mask.n37.b16` / `S2.mask.n37.b64` | 分别启动 3 次和 1 次，覆盖相同的 37 个元素，padding 未触碰。 |
| `S2.other` | load 只读 3 项。store 写满 16 项，尾部 13 项都是 7。 |
| `S2.inplace` | 两个 binding 指向同一地址，结果等于旧输入逐项加一。 |
| `S2.constexpr.0` / `S2.constexpr.1` | 两个编译期分支分别产生 `[-6,3,14]`、`[-10,-1,22]`；后者仍按输入做逐 lane 选择。 |
| `S2.bad-block` | 报 `NC_UNSUPPORTED_SHAPE`，无设备启动。 |

全部 S0–S2 用例及其证据核对通过后，再进入 [第 4 章的 JIT](../ch04-jit-runtime/01-driver-dispatch.md)。
