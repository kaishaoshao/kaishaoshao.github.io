# 4.1 节：接通 Coral driver 与 launcher 的真实分派

## 1. 这节课做什么

`S3-01` 接上当前 Triton checkout 的 `JITFunction.run → CompiledKernel._init_handles → CoralLauncher.__call__`。先打通串行 core0。`load_binary()` 解析 ELF 并保留镜像身份，真正装载在一个非空提交开始时执行。

| 文件 | 改动 |
| --- | --- |
| `third_party/coral/backend/driver.py` | 保留现有类型映射。换成真实会话绑定，添加 loader 和 launcher。 |
| `third_party/coral/backend/runtime_elf.py` | 把 2.6 的 `decode_elf()` 和它依赖的常量移入此模块。打包工具复用同一解析器。 |
| `third_party/coral/backend/runtime_abi.py` | 下一课实现 ABI、缓冲区和主机参数转换。 |
| `coralnpu` 控制端或实际设备传输层 | 实现下文的装载、读写和 core0 启动接口。沿用 2.7、3.3 的 stop、load、clear done、start、wait 顺序。 |

## 2. 先运行完整参考源码

[examples/ch04/run.py](../../examples/ch04/run.py) 是从导入到执行都能运行的一套独立参考原型，按 [4.4 的命令](04-jit-acceptance.md#2-先跑可执行的参考测试) 直接启动。注意其中 [lower.py](../../examples/ch04/lower.py) 是为了解耦 JIT 运行时调试而写的受限 Python `TTIR → C` 转译原型，仅用于参考验证；移入正式 backend 时，kernel 降级仍走第 2–3 章和第 5 章的 C++ MLIR 流水线，本节只迁入 driver、launcher、ABI 和缓存逻辑。

| 文件 | 负责什么 |
| --- | --- |
| [driver.py](../../examples/ch04/driver.py) | 建立会话，验证真正的 ELF，按逻辑坐标生成每个 program 的 frame。 |
| [runtime_abi.py](../../examples/ch04/runtime_abi.py) · [entry_codegen.py](../../examples/ch04/entry_codegen.py) | 地址与生命周期、宿主 slot、v2/v3 C wrapper 的参数还原。 |
| [lower.py](../../examples/ch04/lower.py) · [compiler.py](../../examples/ch04/compiler.py) | 从真实 TTIR 的 SSA 逐 op 生成受限标量/一维 C，再经锁定 SDK 生成 LLVM IR 和 RV32 ELF。 |
| [transport.py](../../examples/ch04/transport.py) · [device/task_abi.h](../../examples/ch04/device/task_abi.h) | 复用同一份目标对象，以 QEMU/RV32 Linux 测 ABI 和数值。工程版在这里替换为 2.7/3.3 的硬件/RTL 传输。 |
| [run.py](../../examples/ch04/run.py) | 发起标准 JIT/AOT、捕获 frame 和 ELF 身份、逐步对照独立参考。 |

## 3. 在 driver.py 添加 loader 与 launcher

保留现有 `GPUTarget` 与 `DriverBase` 的 import，在 import 区补：

```python
from hashlib import sha256
from itertools import count
from threading import Lock

from .runtime_abi import pack_frame, pack_runtime_args
from .runtime_elf import decode_elf
```

在 `CoralDriver` 类前添加下列实现。`transport` 由适配器传入，提供 `online()`、`write(address, bytes)`、`read(address, size)`、`load_core0(segments)` 和 `run_core0(entry, frame)`。`load_core0` 按 2.7 在停核状态写入并验证 ELF 段。`run_core0` 按 3.3 清空完成字、写本次参数帧、启动 core0，等待 done 加 WFI，失败时抛出异常且终止本次会话。适配器应从控制端收集真实装载、启动和完成日志。现有 ch02 固件输出用于核对接口。 [已有控制端代码](../ch02-scalar-single-core/07-core0-execution.md)

```python
_session_ids = count()
_session = None
_DONE = 0x20000C00


class CoralUtils:
    def __init__(self, session):
        self.session = session

    def get_device_properties(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        # 这个入口仅承诺 core0 和无动态 shared 的 kernel。
        return {"max_shared_mem": 0}

    def load_binary(self, name, elf, shared, device):
        self.get_device_properties(device)
        if shared:
            raise ValueError("NC_UNSUPPORTED_SHARED")
        entry, segments = decode_elf(elf)
        image = (self.session, entry, segments, sha256(elf).hexdigest())
        # Triton 此处需要 module、function、n_regs、n_spills、n_max_threads。
        # image 只持有宿主数据。装载留到非空 Grid 的真正启动。
        return image, image, 0, 0, 1

    def unload_module(self, module):
        # 无设备侧独立 module 句柄。回收宿主 image 由 Python 引用管理。
        return None


class CoralLauncher:
    def __init__(self, src, metadata):
        self.names = tuple(src.fn.arg_names)
        self.runtime_indices = tuple(i for i, name in enumerate(self.names)
                                     if src.signature[name] != "constexpr")
        self.kinds = tuple(src.signature[self.names[i]] for i in self.runtime_indices)
        if self.kinds != tuple(metadata.coral_arg_kinds):
            raise ValueError("launcher and generated wrapper disagree")
        self.abi = metadata.abi_version

    def __call__(self, nx, ny, nz, stream, image, packed_metadata,
                 launch_metadata, enter, exit, *args):
        session, entry, segments, identity = image
        grid = (nx, ny, nz)
        if _session is not session or stream != 0 or session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        if len(args) != len(self.names) or any(type(n) is not int or not 0 <= n < 2**31
                                               for n in grid):
            raise ValueError("NC_INVALID_GRID_OR_ARGS")
        if 0 in grid:
            # 这里甚至不写共享完成字。JIT 允许提前完成编译与宿主侧解析。
            return

        with session.lock:
            if _session is not session or session.failed:
                raise RuntimeError("NC_INVALID_SESSION")
            bindings, scalars = pack_runtime_args(
                self.abi, self.kinds, [args[i] for i in self.runtime_indices], session)
            if enter is not None:
                enter(launch_metadata)
            session.last_elf_sha256 = None
            try:
                session.transport.load_core0(segments)
                for z in range(nz):
                    for y in range(ny):
                        for x in range(nx):
                            frame = pack_frame(
                                self.abi, bindings, scalars, program_id=(x, y, z),
                                grid=grid, core_id=0, done=_DONE)
                            session.transport.run_core0(entry, frame)
            except Exception:
                # 传输异常可能留下部分写入。新会话应在硬件恢复后另行建立。
                session.failed = True
                raise
            session.last_elf_sha256 = identity
            if exit is not None:
                exit(launch_metadata)


class Core0Session:
    def __init__(self, transport):
        self.transport = transport
        self.device = next(_session_ids)
        self.lock = Lock()
        self.failed = False
        self.last_elf_sha256 = None
        self.allocations = {}
        # 避开 0xc00 的 done、观测区和其他固件保留区。窗口由实际平台配置。
        self.free_windows = [(0x20000000, 0x20000C00), (0x20002000, 0x20004000)]


def activate_coral(transport):
    from triton.runtime import driver

    global _session
    if not transport.online():
        raise RuntimeError("Coral transport is offline")
    if _session is not None:
        # 切换激活会话前，等待同步提交退出，再让旧 buffer 句柄失效。
        with _session.lock:
            _session.failed = True
    _session = Core0Session(transport)
    active = CoralDriver()
    driver.set_active(active)
    return active.session
```

替换 `CoralDriver` 中的 `__init__`、`is_active` 和占位方法，保留 `map_python_to_cpp_type`、`get_current_target`。

```python
    def __init__(self):
        super().__init__()
        if not self.is_active():
            raise RuntimeError("activate the Coral transport first")
        self.session = _session
        self.utils = CoralUtils(self.session)
        self.launcher_cls = CoralLauncher

    @classmethod
    def is_active(cls):
        return (_session is not None and not _session.failed
                and _session.transport.online())

    def get_current_device(self):
        return self.session.device

    def get_current_stream(self, device):
        if device != self.session.device:
            raise ValueError("NC_INVALID_DEVICE")
        return 0  # 首版只有一条串行流。

    def get_active_torch_device(self):
        raise NotImplementedError("Torch device integration is outside G3")

    def get_benchmarker(self):
        raise NotImplementedError("Core0 G3 uses explicit execution measurements")
```

设备侧在执行每个正例前还须从当前分配的缓冲区检查访问范围。`pack_runtime_args()` 校验句柄、dtype 和 slot，语义访问范围由 G2 的检查结合 kernel 和 Grid 计算。串行样例由一个宿主线程激活、读写和提交。需要并发或异步 stream 时再扩展会话、加载状态和资源回收协议。

## 4. 移入正式后端后的测试入口

先用 [4.2](02-buffer-lifecycle-v3-abi.md) 的代码补齐 `runtime_abi.py`。以上是纯 Python 改动，重启解释器即可。修改 C++ 降级时才重建插件。用 [4.4](04-jit-acceptance.md) 的 `S1.copy.jit` 核对实际装载的 ELF 哈希与 `compiled.asm["elf"]` 一致，再查输出和 launch 计数。运行时的底层传输层需要按项目所选 RTL 或设备接入。
