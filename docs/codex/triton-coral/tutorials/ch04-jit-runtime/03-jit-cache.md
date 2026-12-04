# 4.3 节：实现可复现的 JIT 特化和缓存

## 1. 这节课做什么

`S3-03` 沿用 Triton 自带的进程内 kernel cache 和编译产物 cache。把 Coral ABI 与 wrapper 身份接进现有键，随后用 `S3.cache` 的三次标准 JIT 调用验证 miss、hit、miss。

## 2. 补齐编译器输入文件

先通过 3.1 的 `vector_add` AOT 测试。第 4 章继续使用同一 C++ lowering。保留 2.5 已确认的 `runtime/start.S`、`runtime/link.ld`，使用 4.2 的 `task_abi.h`、`entry.c.in`、`entry_codegen.py` 和参数编解码文件。

在 `third_party/coral/backend/runtime/` 新建以下三个文件。仅在 `qemu=True` 时链接配套 ELF，Coral ELF 本身仍使用 2.5 的入口与布局。

### `linux_start.S`

```asm
.section .text.start,"ax",@progbits
.globl _start
_start:
  # Linux already set sp. Run the exact ABI wrapper, then exit using Linux ecall.
  call run_fixture
  li a7, 93
  ecall
```

### `linux_harness.c`

```c
#include <stddef.h>
#include <stdint.h>

__attribute__((section(".shared"), aligned(16)))
static unsigned char shared[0x4000];

extern void kernel_entry(const void *frame);

static long io(long syscall_id, long fd, void *buffer, size_t size) {
  register long a0 __asm__("a0") = fd;
  register void *a1 __asm__("a1") = buffer;
  register long a2 __asm__("a2") = size;
  register long a7 __asm__("a7") = syscall_id;
  __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
  return a0;
}

static int transfer(long syscall_id, long fd, void *buffer, size_t size) {
  unsigned char *current = buffer;
  while (size) {
    long bytes = io(syscall_id, fd, current, size);
    if (bytes <= 0)
      return 1;
    current += bytes;
    size -= (size_t)bytes;
  }
  return 0;
}

int run_fixture(void) {
  uint32_t frame[32];
  if (transfer(63, 0, frame, sizeof(frame)) || transfer(63, 0, shared, sizeof(shared)))
    return 2;
  // The fixed-address buffer above makes frame addresses usable by RV32 code.
  kernel_entry(frame);
  return transfer(64, 1, shared, sizeof(shared)) ? 3 : 0;
}
```

### `linux_link.ld`

```ld
OUTPUT_ARCH(riscv)
ENTRY(_start)
PHDRS {
  text PT_LOAD FLAGS(5);
  local PT_LOAD FLAGS(6);
  shared PT_LOAD FLAGS(6);
}
SECTIONS {
  . = 0x10000;
  .text : { *(.text.start) *(.text .text.*) *(.rodata .rodata.*) } :text
  . = ALIGN(4096);
  .data : { *(.data .data.* .sdata .sdata.*) } :local
  .bss (NOLOAD) : { *(.bss .bss.* .sbss .sbss.*) } :local
  . = 0x20000000;
  .shared (NOLOAD) : { KEEP(*(.shared)) } :shared
  /DISCARD/ : { *(.comment .note.* .eh_frame) }
}
```

## 3. 完整替换 `backend/compiler.py`

生成真实 TTIR 后读取函数的运行时参数类型，以选定 v2 或 v3。C++ Pass 生成 LLVM IR 后，先编译 kernel 与 ABI 包装的两个对象。两种 ELF 复用这两个对象。Coral ELF 返回给 Triton，QEMU 配套 ELF 存入编译元数据，随同一个编译缓存条目持久化。

缓存身份涵盖目标、SDK 工具、启动代码、ABI 生成器和测试启动文件。`qemu` 与 `abi_version` 都属于编译选项。改变这些选项会生成不同缓存条目。

```python
from base64 import b64encode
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
_RUNTIME_FILES = ("start.S", "task_abi.h", "link.ld", "entry.c.in",
                  "linux_start.S", "linux_harness.c", "linux_link.ld")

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
  qemu: bool = False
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

      if options.qemu:
        linux_start = work / "linux_start.o"
        harness = work / "linux_harness.o"
        linux_elf = work / "linux.elf"
        run(clang, *target, "-c", str(_RUNTIME / "linux_start.S"), "-o", str(linux_start))
        run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
            "-c", str(_RUNTIME / "linux_harness.c"), "-o", str(harness))
        run(linker, "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
            "-T", str(_RUNTIME / "linux_link.ld"),
            str(linux_start), str(harness), str(entry_o), str(kernel_o), "-o", str(linux_elf))
        # Keep the optional paired ELF in Triton's cache metadata.
        metadata["qemu_elf"] = b64encode(linux_elf.read_bytes()).decode("ascii")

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
