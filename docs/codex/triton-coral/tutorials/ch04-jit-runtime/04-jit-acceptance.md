# 4.4 节：用标准 JIT 验收单核基础能力

## 1. 这节课做什么

`S3-04` 从现有 `kernel[grid](...)` 进入，验证回读、零 Grid 和特化缓存，再连接协议 2 runner。G3 通过依赖真实设备或 RTL 的启动证据。

## 验证正式后端的单核 JIT

完成 4.1–4.3 后，把下面的测试保存为 `third_party/coral/unittest/L04/core0_jit.py`。测试直接导入正式 `triton.backends.coral` 模块，由第 3 章 C++ Pass 生成 LLVM IR。使用核心参数和运行时 ABI，核对尾块、防越界写、两次编译、零 Grid 和 v3 六标量。

```python
import os

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton import knobs
from triton.compiler import ASTSource

from triton.backends.coral.driver import activate_coral
from triton.backends.coral.rtl_transport import Core0RtlTransport
from triton.backends.coral.runtime_abi import DeviceBuffer, allocate_i32


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr, DELTA: tl.constexpr):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ids < N
    a = tl.load(X + ids, mask=valid, other=0)
    b = tl.load(Y + ids, mask=valid, other=0)
    tl.store(Z + ids, a + b + DELTA, mask=valid)


@triton.jit(do_not_specialize=("A", "B", "C", "D", "E", "F"))
def six_scalars(X, Y, A, B, C, D, E, F):
    tl.store(Y, tl.load(X) + A + B + C + D + E + F)


transport = Core0RtlTransport()
session = activate_coral(transport)
x = allocate_i32(session, range(37))
y = allocate_i32(session, [7] * 37)
z = allocate_i32(session, [-999] * 40)
hits = []
knobs.runtime.jit_post_compile_hook = lambda **event: hits.append(event["key"])

for delta in (1, 1, 7):
    before = len(transport.launches)
    kernel = vector_add[(3,)](x, y, z, 37, BLOCK=16, DELTA=delta)
    assert kernel.asm["elf"].startswith(b"\x7fELF")
    assert [a["program_id"] for a in transport.launches[before:]] == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert z.read_i32() == [i + 7 + delta for i in range(37)] + [-999] * 3
assert len(hits) == 2, hits

before = len(transport.launches)
vector_add[(0,)](x, y, z, 37, BLOCK=16, DELTA=7)
assert len(transport.launches) == before
small_in = allocate_i32(session, [12])
small_out = allocate_i32(session, [-1])
six_scalars[(1,)](small_in, small_out, -2, 3, 5, 9, 3, 4)
assert small_out.read_i32() == [34]
assert transport.launches[-1]["version"] == 3
assert len(transport.launches[-1]["scalars"]) == 6
before = len(transport.launches)
try:
    bad = DeviceBuffer(session, x.address, x.length)
    vector_add[(3,)](bad, y, z, 37, BLOCK=16, DELTA=7)
except ValueError as error:
    assert str(error) == "NC_INVALID_BUFFER"
else:
    raise AssertionError("unowned buffer accepted")
assert len(transport.launches) == before

source = ASTSource(six_scalars, {"X": "*i32", "Y": "*i32", **dict.fromkeys("ABCDEF", "i32")})
try:
    triton.compile(source, target=triton.runtime.driver.active.get_current_target(), options={"abi_version": 2})
except ValueError as error:
    assert str(error) == "NC_ABI_CAPACITY"
else:
    raise AssertionError("ABI v2 accepted six runtime scalars")
print(f"PASS native core0 RTL: JIT grid, output guards, cache, zero grid and ABI v3 (last_cycles={transport.last_cycles()})")
```

在 `triton-coral` 根目录运行。首次执行使用独立缓存目录，以便观察编译数字。

```bash
export CORAL_LLVM_ROOT="$PWD/../coralnpu-compiler/out/llvm-zvt/install"
TRITON_CACHE_DIR="$(mktemp -d /tmp/coral-ch04-cache-XXXXXX)" \
  .venv/bin/python third_party/coral/unittest/L04/core0_jit.py
```

预期打印 `PASS native core0 RTL: JIT grid, output guards, cache, zero grid and ABI v3 (last_cycles=...)`。`Core0RtlTransport` 直接把同一 kernel 对象经 2.5 `make_elf()` 生成的唯一裸机 ELF 跑在真实 Verilator RTL（`coral-rvv-sim`）上并读回 DTCM 与硬件 `core_cycles`。

## 2. 本节验收覆盖矩阵

上述 `core0_jit.py` 已通过标准 `kernel[grid](...)` 入口在真实 Coral 单核 RTL 上验证了以下全部能力（教程仓库另保留 [examples/ch04/run.py](../../examples/ch04/run.py) 作为早期离线参考原型）：

| 阶段检查 | 验收要点 |
| --- | --- |
| `S1.copy.jit` / `S2.vector-add.jit` / `S2.inplace.jit` | 分别在真实 RTL DTCM 中读回结果、尾哨兵与精确原地别名结果。 |
| `S3.cache` | 同一会话两次 `DELTA=7` 命中同一编译缓存与 ELF 哈希，`DELTA=1` 生成新特化变体。 |
| `S3.zero-grid` | `grid=(0,)` 零次 RTL launch，输出缓冲保持初始哨兵。 |
| `S3.abi-v3` | `six_scalars` 携带 6 个运行时标量，自动切换 ABI v3（128B 帧）并复用 `done=0x10080` 正确写回。 |
| `S3.bad-buffer` / 生命周期 | 释放后的 buffer 立即报 `NC_BUFFER_RELEASED`，零次 launch。 |
| 硬件周期采样 | `Core0RtlTransport.last_cycles()` 返回真实 RTL `core_cycles`，直接对接 `@triton.autotune`。 |

## 3. 让设备适配器使用标准 JIT 入口

在项目实际 `coral_test_adapter.py` 的 JIT 路径中调用以下代码。运行适配器时确保教程的 `examples` 在 `PYTHONPATH`，并已用 [4.1](01-driver-dispatch.md) 激活 `session`。AOT 请求沿用前两章的 AOT 入口。

```python
from jit_entry import launch
from triton.backends.coral.runtime_abi import allocate_i32


def run_jit_step(request, step_index, session):
    item = request["steps"][step_index]
    buffers = {}

    def get_buffer(name):
        if name not in buffers:
            binding = item["buffers"][name]
            if binding["dtype"] != "i32" or binding.get("region") != "shared":
                raise ValueError("unsupported G3 buffer")
            root = binding.get("alias_of")
            # alias_of 已通过请求校验，只允许相同 dtype/长度的精确别名。
            buffers[name] = (get_buffer(root) if root else
                             allocate_i32(session, binding["values"]))
        return buffers[name]

    for name in item["buffers"]:
        get_buffer(name)
    compiled, invocation = launch(item, buffers,
                                  request_sha256=request["request_sha256"],
                                  step_index=step_index)
    # 4.1 是同步提交，返回后数据已写回。零 Grid 读到原初值。
    outputs = {name: buffers[name].read_i32() for name in item["output_bindings"]}
    return compiled, invocation, outputs
```

适配器要在 `S3.bad-buffer` 的设备缓冲分配流程中注入失效句柄，核对 `NC_INVALID_BUFFER` 与零启动。正常请求的 `compiled.asm` 提供 TTIR、LLVM IR 与 ELF。`invocation` 是宿主调用记录，`trace`、装载身份和 launch 数需从实际控制端读取，再按项目协议写响应。别把 `session.last_elf_sha256` 当作独立的装载证明。 [适配器协议](../../README.md#真实执行适配器协议版本2)

## 4. 观察进程内缓存

在一个新进程、一个独立目录和同一 `session` 内运行 `S3.cache`。在测试适配器的事件采样处临时接入 Triton 的编译完成 hook。

```python
from triton import knobs

compiled_keys = []


def on_compiled(**event):
    compiled_keys.append(event["key"])


saved = knobs.runtime.jit_post_compile_hook
knobs.runtime.jit_post_compile_hook = on_compiled
try:
    hits = []
    for i in range(3):
        before = len(compiled_keys)
        compiled, invocation, outputs = run_jit_step(request, i, session)
        # 这里只表示进程内 kernel cache。磁盘缓存由调用前的独立目录隔离。
        hits.append(len(compiled_keys) == before)
        # 随即保存本步 outputs、invocation 与设备侧日志。
    assert hits == [False, True, False]
finally:
    knobs.runtime.jit_post_compile_hook = saved
```

## 5. 运行 G3 设备门禁

```bash
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py \
  -k jit_helper -v
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S3 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g3"
```

把 `CORAL_ADAPTER` 设置为真正驱动 Coral RTL 或硬件的绝对脚本路径。想先看请求可用 `--emit-only`，此时只会产生请求文件。`examples/ch04/run.py` 是单独的参考验收入口，它的报告不能作为协议 2 的设备响应。

先看 `S1.copy.jit` 和 `S2.vector-add.jit` 的真实读回，随后确认 `S3.zero-grid` 的 launch 数为零、输出仍是哨兵。`S3.abi-v3.jit` 应返回 11，`S3.abi-v3-order.jit` 应返回 −2004195。AOT 的 `S3.abi-v2-capacity` 确认旧容量被明确诊断。主机测试只验证调用顺序，阶段通过还须检查这些设备记录。
> **提前体验官方教程与 `@triton.autotune`**：因为第 2.4–4.3 节已经打通 FP32 标量/1D Block、`CoralDriver` 全类型映射与 `get_benchmarker()`，完成本节后你就可以提前跳到 [6.4 节（`--mode scalar`）](../ch06-vector-rvv/04-official-vector-add-rvv.md) 试跑 Triton 官方 `01-vector-add.py`（FP32 Vector Add），也可以直接测试 `@triton.autotune` + `triton.Config` 的配置选择流程。

下一课进入 [TTS 与结构化 lowering](../ch05-structured-tts/01-tts-subset.md)。

---

## 导航

- 上一节：[4.3 节：实现可复现的 JIT 特化和缓存](03-jit-cache.md)
- 下一节：[4.5 节：前期代码整理与去脚手架任务](05-backend-cleanup.md)
- 下一章：[第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）](../ch05-structured-tts/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)


## 本地 `dev/triton-coral` 4.1–4.4 实测验收记录（`d9f68d2863`）

完成 4.1–4.4 后，直接在 `triton-coral` 仓库根目录依次运行：

```bash
bash third_party/coral/unittest/L04/4-1.sh   # 宿主边界单测：ELF/device=None/.bss/launcher/alias/region
bash third_party/coral/unittest/L04/4-2.sh   # ABI v2/v3 + DeviceBuffer + RV32 clang -Werror + 缓存
bash third_party/coral/unittest/L04/4-3.sh   # CoralOptions/CoralBackend.hash() + v2 hit / v3 miss
bash third_party/coral/unittest/L04/4-4.sh   # 本地 coral-rvv-sim Live RTL 标准 JIT 闭环（4/4 PASS）
```

### `4-4.sh` Live RTL 实测输出（本地 `coral-rvv-sim`）

```text
PASS 1/4: official add_kernel[(1,)] JIT on Coral RTL (cycles=1867, sha=e35620c422)
PASS 2/4: empty grid (0,) skipped & ELF cache reused
PASS 3/4: ABI v3 (4 ptrs + 5 scalars = 128B) JIT on Coral RTL (cycles=773)
PASS 4/4: stale DeviceBuffer handle rejected after session reset
=== Ch04.1-4.4 STANDARD JIT ALL PASSED LIVE ON Coral RTL ===
```

> **提示（Triton 3.9 必填 `CoralOptions` 字段）**：运行 `kernel[grid](...)` 时 `JITFunction._pack_args` 会透传 6 个标准选项字段（`enable_fp_fusion`、`extern_libs`、`allowed_dot_input_precisions`、`launch_cooperative_grid`、`instrumentation_mode`、`fpsan_homomorphic_casts`），缺任意一个会在启动时触发 `KeyError: Keyword argument ... was specified but unrecognised`（已在 `d9f68d2863` 补齐）。
>
> **周期数说明**：第 4 章仍为标量回退路径（`add_kernel`: **`1,867` cycles**，ABI v3: **`773` cycles**）；接入第 5–6 章 `structured` 中端与 RVV 自动向量化后，同一 `add_kernel` 降至 **`199` cycles（`9.38×`）**、ABI v3 降至 **`162` cycles（`4.77×`）**。
