# 10.4 节：先让一核完整搬入、计算并写回

## 1. 这节课做什么

`S7-04` 用真实的标准 Triton `block_add` 生成 core0 镜像。设备适配器根据序列化计划沿 `HBF → 3D DRAM → DTCM → 3D DRAM` 搬运。前置是已经完成 [第 8 章](../ch08-single-core-coverage/02-single-core-acceptance.md) 的单核能力验收。

## 2. 生成计划与 Coral ELF

按 [统一命令](../../README.md#第-6-到-10-章参考测试) 设置环境，再运行：

```bash
"$py" -B "$examples/ch10/run.py" --sdk "$sdk" --out "$out"
```

| 产物 | 用途 |
| --- | --- |
| `block-add.ttir`、`block-add.ll`、`block-add.elf` | 真实 Triton 输入，经第 4 章的受限 lowering 生成 v2 kernel。 |
| `plan.json`、`plan.inc`、`hbf-input.bin` | 设备任务、固件使用的静态表和宿主预置的 HBF 输入。HBF 预置地址是 `0x80008000`。 |
| `summary.json` | 宿主模型的结果，包括 68 个任务、4B 尾段、提前拒绝和部分写入错误恢复。 |

预期打印 `PASS ch10: DMA model, preflight/recovery tests, and Triton-derived Coral ELF`。报告的 `reference-model` 证据核对计划规则。真实设备适配器读取 `plan.json` 和 `hbf-input.bin`，装载 Coral ELF，再采集实际 DMA 与 kernel 完成证据。

### 增加 DMA 的边界与失败回归

同一个 runner 会打印 `PASS DMA model boundaries: 12 shapes, 5 rejections, 6 partial faults`。打开 `summary.json` 的 `boundaries` 核对用例。

| 测试 | 模型断言 |
| --- | --- |
| 12 个形状 | N 从 1 到 960，覆盖恰好整块、刚跨 16/64 边界、单元素尾块和 DTCM 分区上限。检查包数、最后一个 DMA 字节数、整数回绕、HBF 原值和输出两侧哨兵。 |
| 5 个非法形状 | 当前 DMA fixture 拒绝 N=0、越过分区、BLOCK=0/3 和 bool 类型。零工作由 JIT 门禁检查零启动。 |
| 6 个部分写入 | 在 HBF→DRAM、DRAM→DTCM、DTCM→DRAM 三条路径各注入靠前和靠后的故障。只允许写成功前缀，检查未写后缀、后继停止以及失效票据。 |

参考 runner 只为主用例生成真实镜像；边界矩阵在模型中执行。选其中的尾块、超容量和输出失败用例接真实 RTL，再把 [官方教程盘点](../ch08-single-core-coverage/02-single-core-acceptance.md#5-用官方-pythontutorials-交叉检查) 中已通过 G9 的 kernel 纳入多级存储回归。

### 编译器侧 C++ 发射器：`examples/ch10/EmitTieredDmaPlan.cpp`

除了 Python 原型 `plan.py`，正式 MLIR 后端直接通过 [EmitTieredDmaPlan.cpp](../../examples/ch10/EmitTieredDmaPlan.cpp) 把每个合法 tile 的地址描述构造成可静态校验的 `coral_mem` + `coral_rt` 控制面 IR（已集成进 [check_dialects.py](../../examples/ch11/check_dialects.py) 随 TableGen 头文件一并通过 LLVM 24 `-Wall -Wextra -Werror` 编译校验）：

```cpp
// 按顺序发射 core0 单核分层 5 步控制面 IR（自动触发 CopyOp::verify 与 LaunchOp::verify）：
// 1. HBF -> 3D DRAM（无前驱，不涉及 DTCM 故 owner 为空）
auto copyInDram = mem::CopyOp::create(
    builder, loc, eventTy, c32(tile.hbfInputAddr), c32(tile.dramStageAddr),
    bytesAttr, hbfAttr, dramAttr, IntegerAttr{}, ValueRange{});
// 2. 3D DRAM -> core0 DTCM（等待 Step 1，强制绑定 owner = 0）
auto copyInDtcm = mem::CopyOp::create(
    builder, loc, eventTy, c32(tile.dramStageAddr), c32(tile.dtcmInBusAddr),
    bytesAttr, dramAttr, dtcmAttr, core0Owner, ValueRange{copyInDram.getDone()});
// 3. 启动 core0 计算核（core_mask = 1，传入核内局部地址 0x10100 / 0x11000）
auto launch = rt::LaunchOp::create(
    builder, loc, eventTy, kernelSym, gridAttr, /*core_mask=*/1,
    kernelArgs, ValueRange{copyInDtcm.getDone()});
// 4. core0 DTCM -> 3D DRAM 回写，并显式 wait 等待总线可见完成
auto copyOutDram = mem::CopyOp::create(
    builder, loc, eventTy, c32(tile.dtcmOutBusAddr), c32(tile.dramOutputAddr),
    bytesAttr, dtcmAttr, dramAttr, core0Owner, ValueRange{launch.getDone()});
rt::WaitOp::create(builder, loc, copyOutDram.getDone());
```

## 3. G7 设备验收

在真实适配器中实现预置 HBF、镜像装载、trace 收集和错误注入后运行：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S7 \
  --case S7.tiers.mask1 --case S7.tiers.mask1.jit \
  --case S7.hbf-write --case S7.owner --case S7.dma-mid \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g7"
```

检查最终 DRAM 输出和拓扑路径。部分 DMA 写入后，确认设备已停止才回收，旧句柄应失效，新会话可以重新计算。G7 使用本节的串行计划。设备适配器装载 ELF 并提交 DMA，kernel 始终在 Coral core0 执行。完成后进入 [第 11 章多核调度](../ch11-multicore-rt/01-core-mask.md)。

## 完整的宿主对照执行器

参考 runner 使用这个执行器核对结果和部分写入恢复。它与 10.2 的 `plan.py` 配套。正式设备适配器消费同一类搬运与启动顺序，从 Coral core0 和 DMA 返回真实完成与错误证据。

### `model.py`

```python
"""Memory model for differential tests. Events here are model state, never hardware logs."""
from dataclasses import dataclass
import struct

from plan import OUTPUT, validate


@dataclass(frozen=True)
class Event:
    generation: int
    token: int


class Model:
    def __init__(self):
        self.generation = 0
        self.reset()

    def reset(self):
        # In hardware this transition requires confirmed DMA/core quiescence.
        self.generation += 1
        self.done = 0
        self.failed = False
        self.memory = {}
        self.history = []

    def put(self, address, data):
        self.memory.update((address + offset, value) for offset, value in enumerate(data))

    def read(self, address, size):
        return bytes(self.memory[address + offset] for offset in range(size))

    def execute(self, tasks, delta, fault=None):
        validate(tasks)  # Complete preflight before any execution-side writes.
        if self.failed or self.done != 0:
            raise RuntimeError("NC_SESSION")
        for task in tasks:
            assert task.wait == self.done
            src, dst = task.source, task.target
            data = self.read(src.address, src.size)
            if task.kind == "copy" and fault and task.signal == fault[0]:
                completed = fault[1]
                if not 0 < completed < dst.size or completed & 3:
                    raise ValueError("invalid injected progress")
                self.put(dst.address, data[:completed])
                self.failed = True
                self.history.append(("dma_error", task.signal, completed))
                raise RuntimeError("NC_DMA_ERROR")
            if task.kind == "kernel":
                # The oracle outside this model uses the standard Triton case inputs.
                values = struct.iter_unpack("<I", data)
                data = b"".join(struct.pack("<I", (word + delta) & 0xffffffff) for word, in values)
            self.put(dst.address, data)
            self.done = task.signal
            self.history.append((task.kind, task.signal, dst.size))
        return Event(self.generation, self.done)

    def output(self, event, n):
        if self.failed or not event.token or event != Event(self.generation, self.done):
            raise ValueError("NC_STALE")
        return list(struct.unpack(f"<{n}i", self.read(OUTPUT, n * 4)))
```

---

## 导航

- 上一节：[10.3 节：把 copy、launch、wait 和回写串成有序计划](03-dma-ordering-visibility.md)
- 下一章：[第 11 章：共享 SRAM 上的多核调度（coral_rt）](../ch11-multicore-rt/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
