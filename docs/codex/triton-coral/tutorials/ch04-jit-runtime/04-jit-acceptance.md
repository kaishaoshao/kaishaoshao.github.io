# 4.4 节：用标准 JIT 验收单核基础能力

## 1. 这节课做什么

`S3-04` 从现有 `kernel[grid](...)` 进入，验证回读、零 Grid 和特化缓存，再连接协议 2 runner。G3 通过依赖真实设备或 RTL 的启动证据。

## 2. 让设备适配器使用标准 JIT 入口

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

适配器要在 `S3.bad-buffer` 的设备缓冲分配流程中注入失效句柄，核对 `NC_INVALID_BUFFER` 与零启动。正常请求的 `compiled.asm` 提供 TTIR、LLVM IR 与 ELF。`invocation` 是宿主调用记录，`trace`、装载身份和 launch 数需从实际控制端读取，再按项目协议写响应。别把 `session.last_elf_sha256` 当作独立的装载证明。 [适配器协议](../../plan.md#真实执行适配器协议版本2)

## 3. 观察进程内缓存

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

## 4. 运行阶段门禁

```bash
"$CORAL_PYTHON" -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py \
  -k jit_helper -v
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S3 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g3"
```

先看 `S1.copy.jit` 和 `S2.vector-add.jit` 的真实读回，随后确认 `S3.zero-grid` 的 launch 数为零、输出仍是哨兵。`S3.abi-v3.jit` 应返回 11，`S3.abi-v3-order.jit` 应返回 −2004195。AOT 的 `S3.abi-v2-capacity` 确认旧容量被明确诊断。主机测试只验证调用顺序，阶段通过还须检查这些设备记录。下一课进入 [TTS 与结构化 lowering](../ch05-structured-tts/01-tts-subset.md)。
