# 4.3 节：实现可复现的 JIT 特化和缓存

## 1. 这节课做什么

`S3-03` 沿用 Triton 自带的进程内 kernel cache 和编译产物 cache。把 Coral ABI 与 wrapper 身份接进现有键，随后用 `S3.cache` 的三次标准 JIT 调用验证 miss、hit、miss。

## 2. 复用 2.5 的唯一裸机运行库（零额外启动脚本）

由于 [4.1 节](01-driver-dispatch.md#5-复用-26-的-coral-rtl-单核传输backendrtl_transportpy) 的 `Core0RtlTransport` 直接把 ABI 帧和 DTCM 缓冲加载进真实 Coral 单核 RTL（`coral-rvv-sim`），`third_party/coral/backend/runtime/` **不需要新增任何 Linux/QEMU 启动代码或第二套链接脚本**，继续只维护 2.5 + 4.2 的 4 个文件即可：

- `start.S`（2.5 节，含 `mpause` `.word 0x08000073` 停核指令）
- `task_abi.h`（4.2 节，同时定义 ABI v2 `NcKernelArgs` 与 ABI v3 `NcKernelArgsV3`）
- `link.ld`（2.5 节，8 KiB ITCM + DTCM DATA 布局）
- `entry.c.in`（4.2 节，支持 ABI v2/v3 与隐藏 context 参数）

## 3. 完整替换 `backend/compiler.py`

生成真实 TTIR 后读取函数的运行时参数类型，以选定 v2 或 v3。C++ Pass 生成 LLVM IR 后，编译 `kernel.o`、`entry.o` 并与 `start.o`、`link.ld` 链接出唯一一份静态裸机 Coral ELF，随同一个编译缓存条目持久化，直接交给 `Core0RtlTransport` 在 `coral-rvv-sim` 上执行。

缓存身份涵盖目标、SDK 工具、`start.S`/`link.ld`、ABI 生成器与 `abi_version` 等编译选项。改变任意一项都会生成独立缓存条目，避免陈旧产物串用。

```python
import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Dict

from triton._C.libtriton import coral, ir, llvm, passes
from triton.backends.compiler import BaseBackend, GPUTarget, Language

from .entry_codegen import emit_entry
from .runtime_abi import select_abi

# [2.5 新增] runtime/ 目录与本文件同级，存放 start.S / task_abi.h / link.ld。
_BACKEND_DIR = Path(__file__).resolve().parent
_RUNTIME = _BACKEND_DIR / "runtime"
_RUNTIME_FILES = ("start.S", "task_abi.h", "link.ld", "entry.c.in")

# [2.5 新增] 与 2.1 的 DataLayout/Triple 保持一致：
# RV32IMF + Zicsr（start.S 用到 csrs/csrw）+ ILP32 软浮点 ABI。
_CORAL_TARGET = "--target=riscv32-unknown-elf"
_CORAL_FLAGS = ("-march=rv32imf_zicsr", "-mabi=ilp32", "-mno-relax")


def _aot_opt() -> str:
  # 默认用 -O2，允许通过 CORAL_AOT_OPT=0 切到 -O0 核对未优化指令。
  level = os.environ.get("CORAL_AOT_OPT", "2")
  if level not in ("0", "2"):
    raise ValueError("CORAL_AOT_OPT must be 0 or 2")
  return f"-O{level}"


def _sdk_tool(name: str) -> Path:
  # 优先读取 CORAL_LLVM_ROOT，其次兼容你 2.1~2.3 脚本里的 LLVM_SYSPATH，
  # 最后回退到 triton-coral 同级目录下的锁定 SDK 路径，避免打坏旧测试脚本。
  root = os.environ.get("CORAL_LLVM_ROOT") or os.environ.get("LLVM_SYSPATH")
  if root:
    sdk_root = Path(root).resolve()
  else:
    repo_root = _BACKEND_DIR.parents[2]  # third_party/coral/backend -> triton-coral
    sdk_root = (repo_root.parent / "coralnpu-compiler/out/llvm-zvt/install").resolve()
  tool = sdk_root / "bin" / name
  if not tool.is_file() or not os.access(tool, os.X_OK):
    raise RuntimeError(
        f"Coral LLVM tool unavailable: {tool} "
        "(set CORAL_LLVM_ROOT or LLVM_SYSPATH to the pinned Coral LLVM SDK)"
    )
  return tool


# [沿用 1.3–2.3] 编译选项数据类
@dataclass(frozen=True)
class CoralOptions:
  arch: str = "coral-rv32"
  num_warps: int = 1
  num_stages: int = 1
  debug: bool = False
  sanitize_overflow: bool = False
  abi_version: int = 0
  num_ctas: int = 1
  enable_fp_fusion: bool = False
  extern_libs: tuple = ()
  launch_cooperative_grid: bool = False
  instrumentation_mode: str = ""
  fpsan_homomorphic_casts: bool = False

  def hash(self):
    key = "_".join([f"{k}-{v}" for k, v in self.__dict__.items()])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class CoralBackend(BaseBackend):

  # [沿用 1.3–2.3] 同时兼容教学 target "coral-rv32" 与硬件 ISA 名 "rv32imf_zve32x"
  @staticmethod
  def supports_target(target: GPUTarget) -> bool:
    return (
        target.backend == "coral"
        and target.arch in ("coral-rv32", "rv32imf_zve32x")
        and target.warp_size == 1
    )

  def __init__(self, target: GPUTarget) -> None:
    super().__init__(target)
    self.binary_ext = "elf"

  # [2.5 升级] 将工具链、runtime 文件与 entry_codegen.py 纳入缓存键，改脚本后自动失效旧缓存
  def hash(self) -> str:
    digest = hashlib.sha256(
        repr((self.target, _CORAL_TARGET, _CORAL_FLAGS, _aot_opt())).encode()
    )
    for name in _RUNTIME_FILES:
      digest.update(name.encode())
      digest.update(hashlib.sha256((_RUNTIME / name).read_bytes()).digest())
    for name in ("compiler.py", "entry_codegen.py", "runtime_abi.py", "abi.py"):
      digest.update(hashlib.sha256((_BACKEND_DIR / name).read_bytes()).digest())
    for name in ("clang", "ld.lld"):
      tool = _sdk_tool(name)
      stat = tool.stat()
      digest.update(repr((str(tool), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()

  # [沿用 1.3–2.3]
  def parse_options(self, options: dict) -> CoralOptions:
    opts = {
        k: options[k]
        for k in CoralOptions.__dataclass_fields__.keys()
        if k in options and options[k] is not None
    }
    result = CoralOptions(**opts)
    if type(result.abi_version) is not int or result.abi_version not in (0, 2, 3):
      raise ValueError("NC_ABI_VERSION")
    if not (result.num_warps == result.num_ctas == 1
            and not result.launch_cooperative_grid and not result.extern_libs
            and not result.instrumentation_mode and not result.fpsan_homomorphic_casts):
      raise ValueError("NC_UNSUPPORTED_OPTIONS")
    return result

  def load_dialects(self, context) -> None:
    pass

  def pack_metadata(self, metadata):
    return (
        metadata.num_warps,
        getattr(metadata, "num_ctas", 1),
        getattr(metadata, "shared", 0),
    )

  def get_codegen_implementation(self, options):
    return {}

  def get_module_map(self) -> Dict[str, ModuleType]:
    return {}

  # =========================================================================
  # Stage 流水线处理函数
  # =========================================================================
  @staticmethod
  def make_ttir(mod, metadata, options):
    """阶段 1：TTIR 优化（内联）并提取函数名与运行时参数签名。"""
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    pm.run(mod, "coral_make_ttir")

    name = mod.get_entry_func_name()
    if not name:
      raise ValueError("expected a Coral kernel entry")
    kinds = list(mod.get_function_signature(mod.get_function(name)))
    metadata.update(name=name, coral_arg_kinds=kinds, abi_version=select_abi(kinds, options.abi_version),
                    num_warps=options.num_warps, shared=0, warp_size=1)
    return mod

  # [沿用 2.1–2.4]
  @staticmethod
  def make_llir(src, metadata, options):
    """阶段 2：将 TTIR 降级为 LLVM 方言并导出文本 LLVM IR。"""
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    coral.passes.add_to_llvmir(pm)
    pm.run(src, "coral_make_llir")

    context = llvm.context()
    return str(llvm.to_module(src, context))

  # [2.5 升级：替换第 1 章的占位 dummy_elf]
  def entry_source(self, metadata):
    return emit_entry(metadata["name"], metadata["coral_arg_kinds"], metadata["abi_version"])

  def make_elf(self, src, metadata, options):
    """阶段 3：将文本 LLVM IR 编译并与动态生成的裸机入口层链接为静态 RV32 ELF（返回 bytes）。"""
    name = metadata["name"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
      raise ValueError(f"invalid Coral kernel symbol: {name!r}")

    kinds = list(metadata.get("coral_arg_kinds", []))
    clang = str(_sdk_tool("clang"))
    linker = str(_sdk_tool("ld.lld"))

    def run(*command):
      result = subprocess.run(command, capture_output=True, text=True)
      if result.returncode:
        raise RuntimeError(f"Coral ELF build failed for {name}:\n{result.stderr}")

    with TemporaryDirectory(prefix="triton-coral-elf-") as directory:
      work = Path(directory)
      llir = work / "kernel.ll"
      llir.write_text(src, encoding="utf-8")

      target = (_CORAL_TARGET, *_CORAL_FLAGS)
      kernel_o = work / "kernel.o"
      start_o = work / "start.o"
      entry_o = work / "entry.o"
      elf = work / "kernel.elf"

      # 1. 把 Triton 导出的 LLVM IR 编译成可重定位目标文件 kernel.o。
      run(clang, *target, _aot_opt(), "-c", str(llir), "-o", str(kernel_o))
      # 2. 汇编裸机启动代码 start.S -> start.o。
      run(clang, *target, "-c", str(_RUNTIME / "start.S"), "-o", str(start_o))

      entry_src = work / "entry.c"
      entry_src.write_text(self.entry_source(metadata), encoding="utf-8")
      run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
          "-I", str(_RUNTIME), "-c", str(entry_src), "-o", str(entry_o))

      # 4. 静态链接三个目标文件；--no-undefined 保证零未解析符号。
      run(linker, "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
          "-T", str(_RUNTIME / "link.ld"),
          str(start_o), str(entry_o), str(kernel_o), "-o", str(elf))

      # Triton 规范要求最终二进制阶段返回 bytes。
      return elf.read_bytes()

  # [沿用 1.3–2.3]
  def add_stages(self, stages: dict, options: CoralOptions, language: Language) -> None:
    stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
    stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
    stages["elf"] = lambda src, metadata: self.make_elf(src, metadata, options)
```

## 4. 验证三次调用

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S3 \
  --case S3.cache --emit-only --output "$CORAL_TEST_OUT/s3-cache-request"
```

查看相同形参与 dtype 的三步。第一、二步使用相同 `DELTA=1`，仅换输入内容，第三步用 `DELTA=7`。随后按 [4.4](04-jit-acceptance.md) 在同一会话、独立缓存目录中运行，检查编译次数、输出和镜像身份。切换 LLVM SDK、ABI 生成器或后端代码后重启 Triton 进程，确保新的进程内 kernel cache 使用当前实现。

---

## 导航

- 上一节：[4.2 节：实现 buffer 生命周期和 v3 六运行参数](02-buffer-lifecycle-v3-abi.md)
- 下一节：[4.4 节：用标准 JIT 验收单核基础能力](04-jit-acceptance.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

### 缓存与派发回归

- 宿主边界测试：[test_driver_dispatch_host.py](../../examples/ch04/test_driver_dispatch_host.py)（含 `CoralLauncher`、`load_binary` `.bss` 防撞与 DTCM 复用）
- 真实 RTL 缓存命中验收：`third_party/coral/unittest/L04/test_jit_rtl.py`（`2/4` 断言空 grid 早退与 ELF SHA-256 缓存复用）
