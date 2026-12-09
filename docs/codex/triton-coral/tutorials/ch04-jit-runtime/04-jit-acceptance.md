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
from triton.backends.coral.qemu_transport import Core0QemuTransport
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


transport = Core0QemuTransport()
session = activate_coral(transport)
x = allocate_i32(session, range(37))
y = allocate_i32(session, [7] * 37)
z = allocate_i32(session, [-999] * 40)
hits = []
knobs.runtime.jit_post_compile_hook = lambda **event: hits.append(event["key"])

for delta in (1, 1, 7):
    before = len(transport.launches)
    kernel = vector_add[(3,)](x, y, z, 37, BLOCK=16, DELTA=delta, qemu=True)
    assert kernel.asm["elf"].startswith(b"\x7fELF")
    assert [a["program_id"] for a in transport.launches[before:]] == [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    assert z.read_i32() == [i + 7 + delta for i in range(37)] + [-999] * 3
assert len(hits) == 2, hits

before = len(transport.launches)
vector_add[(0,)](x, y, z, 37, BLOCK=16, DELTA=7, qemu=True)
assert len(transport.launches) == before
small_in = allocate_i32(session, [12])
small_out = allocate_i32(session, [-1])
six_scalars[(1,)](small_in, small_out, -2, 3, 5, 9, 3, 4, qemu=True)
assert small_out.read_i32() == [34]
assert transport.launches[-1]["version"] == 3
assert len(transport.launches[-1]["scalars"]) == 6
before = len(transport.launches)
try:
    bad = DeviceBuffer(session, x.address, x.length)
    vector_add[(3,)](bad, y, z, 37, BLOCK=16, DELTA=7, qemu=True)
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
print("PASS native core0: JIT grid, output guards, cache, zero grid and ABI v3")
```

在 `triton-coral` 根目录运行。首次执行使用独立缓存目录，以便观察编译数字。

```bash
export CORAL_LLVM_ROOT="$PWD/../coralnpu-compiler/out/llvm-zvt/install"
TRITON_CACHE_DIR="$(mktemp -d /tmp/coral-ch04-cache-XXXXXX)" \
  .venv/bin/python third_party/coral/unittest/L04/core0_jit.py
```

预期打印 `PASS native core0: JIT grid, output guards, cache, zero grid and ABI v3`。QEMU 执行的是同一 kernel 对象和 ABI 入口对象链接成的 Linux 测试镜像。Coral ELF 的 RTL 装载、时序和硬件完成证据由本节 G3 设备门禁验证。

## 2. 先跑可执行的参考测试

从教程仓库根目录执行。要求当前 Triton venv、锁定的 LLVM SDK 和 `qemu-riscv32`。Ubuntu/WSL 可从 `qemu-user` 包获得该命令。已有 QEMU 路径时也可给脚本传 `--qemu /path/to/qemu-riscv32`。

```bash
cd "${CORAL_DOCS:-$PWD}"
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
py="$workspace/triton-coral/.venv/bin/python"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
examples="$PWD/docs/codex/triton-coral/examples"
out=$(mktemp -d /tmp/coral-chapters-XXXXXX)

"$py" -B "$examples/ch04/run.py" --sdk "$sdk" --out "$out"
```

预期最后打印 `PASS ch04: 11 cases (QEMU reference)`。查看脚本输出的 `summary.json`，以及同目录的 `cache/`、每个变体的 `kernel.ll`、`entry.c`、`coral.elf` 和 `rv32-linux.elf`。

| 测试 | 预期 |
| --- | --- |
| `S1.copy.jit`、`S2.vector-add.jit`、`S2.inplace.jit` | 分别读回 −37、37 个加法结果和正确的精确别名结果。 |
| `S3.cache` | 同一会话三个请求的 cache hit 是 false/true/false，第一、二次编译身份相同，第三次改变。 |
| `S3.zero-grid` | 0 次执行，输出全为初始哨兵。 |
| `S3.abi-v3` 和 `S3.abi-v3.jit` | 六标量写回 11，帧声明 v3 并实际含有 6 个标量。 |
| `S3.abi-v3-order` 和 `S3.abi-v3-order.jit` | 两个指针与六个标量按源码顺序还原，写回 −2004195。 |
| `S3.bad-buffer` 和 `S3.abi-v2-capacity` | 分别给出 `NC_INVALID_BUFFER`、`NC_ABI_CAPACITY`，没有 launch。 |

参考 runner 在当前进程使用独立、受限的 TTIR lowering 和 driver。链接器用同一份 `kernel.o` 和 `entry.o` 生成 Coral ELF 与 RV32 Linux 测试 ELF。后者在 QEMU user-mode 中执行并经真实字节读回确认数值。这一步验证 RISC-V 指令、宿主分派和 ABI；Coral ITCM 装载、控制核、WFI、硬件轨迹和周期由下面的设备门禁验证。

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
> **提前体验官方教程与 `@triton.autotune`**：因为第 2.4–4.3 节已经打通 FP32 标量/1D Block、`CoralDriver` 全类型映射与 `get_benchmarker()`，完成本节后你就可以提前跳到 [8.3 节](../ch08-single-core-coverage/03-official-fp32-vector-add.md) 试跑 Triton 官方 `01-vector-add.py`（FP32 Vector Add），也可以直接测试 `@triton.autotune` + `triton.Config` 的配置选择流程。

下一课进入 [TTS 与结构化 lowering](../ch05-structured-tts/01-tts-subset.md)。
