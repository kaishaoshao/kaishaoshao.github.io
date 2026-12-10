# 10.2 节：从 mask 与 stride 求出合法 tile 和 DMA 段

## 1. 这节课做什么

`S7-02` 把有效逻辑元素转换成合法 DMA 区间，本章先做 `i32` 和 core0。每个 program 的计算基址继续使用 `pid*BLOCK`，搬运计划只准备该段实际需要的数据。

## 2. 代码和边界

[plan.py](../../examples/ch10/plan.py) 用 `build_plan(n, block)` 生成四步任务，每步使用显式字节区间。`row_spans()` 处理二维 strided 矩形，生成逐行的连续区间。stride 以元素计，提交时乘 4 转成字节。对只有一项有效数据的尾块，四字节拷贝已经满足物理 DMA 粒度。

`N=257, BLOCK=16` 时，一共有 17 个逻辑 program，最后一个只访问索引 256。若改为 i8 访存，须先证明扩展后的 padding 落在同一合法分配或改走其他搬运方式。逻辑 mask 的权限保持不变。

这段代码可复制到存储计划转换中。先算每个 program 的有效元素数，再用 `row_spans()` 生成物理区间，交给 10.1 的区间、权限和 owner 检查。零列不生成 DMA。

```python
def row_spans(base, rows, columns, row_stride):
    """Convert a strided i32 rectangle into exact byte spans."""
    if rows < 0 or columns < 0 or row_stride < columns:
        raise ValueError("invalid positive row stride")
    if not columns:
        return []
    return [(base + row * row_stride * 4, columns * 4) for row in range(rows)]

assert row_spans(0x60000000, 2, 3, 7) == [(0x60000000, 12), (0x6000001c, 12)]
assert row_spans(0x60000000, 1, 0, 7) == []
```

上面的断言可直接交给 `python3` 运行。每行发起独立的字节区间，因此 stride 中间的 padding 不进入 DMA。

### 生成可提交的任务


把这一版本作为 `i32` 连续前缀测试。正式转换时从已有结构化 view 提取 `N/BLOCK`，先证明 mask 是连续前缀、元素为四字节、地址和容量满足窗口约束。二维 stride 和带洞 mask 继续保留在本节的区间规则，不能把第一个跨度到最后一个跨度之间的空洞一起搬走。

## 3. 验证

执行 [10.4 参考测试](04-single-core-tiered.md#2-生成计划与-coral-elf)。检查 `plan.json` 的 68 个任务，每个 tile 依次搬入、计算、回写，最后一个 DMA 只有 4 字节。二维参考使用两行、三列、stride=7，产生两个 12 字节段。非法 owner、越界和未对齐的操作在模型的 preflight 全部拒绝。

下一节落地 `coral_mem` 方言并把搬运、执行与写回串成有序计划：[10.3 节：把 copy、launch、wait 和回写串成有序计划](03-dma-ordering-visibility.md)。

```bash
"$CORAL_PYTHON" - "$CORAL_TUTORIAL/ch10" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from plan import build_plan, row_spans, validate

assert row_spans(0, 2, 3, 7) == [(0, 12), (28, 12)]
tasks = build_plan(16, 16)
validate(tasks)
assert [task.kind for task in tasks] == ["copy", "copy", "kernel", "copy"]
print("PASS: row spans and four-task plan")
PY
```

预期：`PASS: row spans and four-task plan`；两段各 12 字节，第二段从偏移 28 开始。

## 完整的单核 DMA 范围规划

这是 10.3 单核断言实际调用的文件。范围以字节计，逻辑 program 按 pid 排序，DTCM 的 owner 固定为 0。先运行 10.3 的单 program 断言，再运行 10.4 的 68 项串行计划和边界矩阵。

### `plan.py`

```python
"""Bounded HBF → 3D DRAM → core0 DTCM plan with explicit serial dependencies."""
from dataclasses import dataclass

WINDOWS = {
    "hbf": (0x80000000, 0xC0000000),
    "dram": (0x60000000, 0x70000000),
    "dtcm": (0x40010100, 0x40017000),  # core0 DMA view, excludes frame and stack
}
HBF = 0x80008000
STAGING, OUTPUT = 0x60010000, 0x60020000
INPUT_LOCAL, OUTPUT_LOCAL = 0x40010100, 0x40011000


@dataclass(frozen=True)
class Span:
    region: str
    address: int
    size: int
    owner: int | None = None

    def check(self, write=False):
        if self.region == "dtcm" and self.owner != 0:
            raise ValueError("NC_OWNER")
        low, high = WINDOWS[self.region]
        if self.size <= 0 or not low <= self.address <= high - self.size:
            raise ValueError("NC_REGION_RANGE")
        if write and self.region == "hbf":
            raise ValueError("NC_READ_ONLY")
        if (self.address | self.size) & 3:
            raise ValueError("NC_DMA_ALIGNMENT")


@dataclass(frozen=True)
class Task:
    kind: str
    source: Span
    target: Span
    wait: int
    signal: int
    pid: int


def row_spans(base, rows, columns, row_stride):
    """Convert a strided i32 rectangle into exact byte spans."""
    if rows < 0 or columns < 0 or row_stride < columns:
        raise ValueError("invalid positive row stride")
    if not columns:
        return []
    return [(base + row * row_stride * 4, columns * 4) for row in range(rows)]


def build_plan(n, block):
    if not 0 < n <= 960 or type(block) is not int or block < 1 or block & (block - 1):
        raise ValueError("unsupported fixture dimensions")
    tasks = []
    for pid, first in enumerate(range(0, n, block)):
        begin, size = first * 4, min(n - first, block) * 4
        hbf = Span("hbf", HBF + begin, size)
        staging = Span("dram", STAGING + begin, size)
        local_in = Span("dtcm", INPUT_LOCAL + begin, size, 0)
        local_out = Span("dtcm", OUTPUT_LOCAL + begin, size, 0)
        dram_out = Span("dram", OUTPUT + begin, size)
        for kind, src, dst in (("copy", hbf, staging), ("copy", staging, local_in),
                               ("kernel", local_in, local_out), ("copy", local_out, dram_out)):
            tasks.append(Task(kind, src, dst, len(tasks), len(tasks) + 1, pid))
    return tasks


def validate(tasks):
    produced = {}
    routes = {("hbf", "dram"), ("dram", "dtcm"), ("dtcm", "dram")}
    for expected, task in enumerate(tasks, 1):
        src, dst = task.source, task.target
        src.check()
        dst.check(write=True)
        if src.size != dst.size or (src.region == dst.region and
                max(src.address, dst.address) < min(src.address + src.size, dst.address + dst.size)):
            raise ValueError("NC_DMA_RANGE")
        if task.wait != expected - 1 or task.signal != expected:
            raise ValueError("NC_DEPENDENCY")
        if task.kind == "copy":
            if (src.region, dst.region) not in routes:
                raise ValueError("NC_DMA_PATH")
        elif task.kind == "kernel":
            if src.region != "dtcm" or dst.region != "dtcm":
                raise ValueError("NC_OWNER")
        else:
            raise ValueError("NC_TASK")
        if src.region != "hbf" and produced.get(src) != task.wait:
            raise ValueError("NC_DEPENDENCY")
        if dst in produced:
            raise ValueError("NC_VERSION_REUSE")
        produced[dst] = task.signal
```

## 与上游编译器（Ch05.5 / 8.6）的衔接与尾块对齐清单

在 [5.5 节](../ch05-structured-tts/05-bufferization-llvm.md) / [8.6 节](../ch08-single-core-coverage/06-single-core-optimizations.md) 中，`CoralDTCMTilingPass` 已经按 32 KiB DTCM 预算求出了合法块尺寸 `BLOCK`。本节的 `plan.py` 承接该分块决策，将每个逻辑 `pid` 的有效范围转为物理 DMA 描述：

| 边界场景 | 合法/拒绝规则 | 典型样例 |
| --- | --- | --- |
| **非整除尾块** | 最后一个 tile 有效长度 `count = min(BLOCK, N - pid * BLOCK)`，DMA 字节数 `bytes = count * elem_bytes` 必须精确裁剪，绝不越过源缓冲末尾 | `N=257, BLOCK=16` → 共 17 个 tile，末 tile `count=1`、`bytes=4 B` |
| **4 字节 DMA 对齐** | 硬件 DMA 要求 `src`、`dst`、`bytes` 均满足 `(x & 3) == 0`；窄类型（`i8`/`i16`）尾块不足 4 B 时须向上补齐到合法暂存槽并由 kernel 掩码截断 | `BLOCK=3` 且元素非 4B 对齐时在 preflight 阶段即报错 `NC_DMA_ALIGNMENT` |
| **零工作 / 超分区** | `N == 0` 不提交任何 DMA/kernel；单块超 DTCM 窗口或写 HBF 在执行前被 `Span.check()` 拦截 | `NC_REGION_RANGE` / `NC_READ_ONLY` / `NC_OWNER` |

---

## 导航

- 上一节：[10.1 节：定义存储区域、权限、owner 及容量](01-region-resource-model.md)
- 下一节：[10.3 节：把 copy、launch、wait 和回写串成有序计划](03-dma-ordering-visibility.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
