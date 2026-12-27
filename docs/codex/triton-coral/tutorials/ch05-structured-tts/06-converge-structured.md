# 5.6 节：接通结构化编译与 core0 验收

## 1. 本节完成什么

在已跑通的 4.4 后端上增加 `structured` 和 `bufferized` 产物。显式传 `use_structured_pipeline=True`，三类 TTIR 模式分别进入列广播、循环累加、转置转换。标量 while 与旧标量、1D Block 继续运行第 2–4 章的 C++ Pass。

本节的 TTIR 匹配通过当前 Triton 的 MLIR Python 绑定读取实际 SSA，再调用锁定 SDK 的 `mlir-opt` 和 `mlir-translate` 执行标准下降。这个顺序与 5.5 的独立实验一致。5.1 的 TTS 注册、5.2–5.4 的 C++ 构造器可用于后续把地址分析扩展为长流水线。本节的三个已验证模式直接生成标准 SCF、Linalg 和 MemRef。

| 文件 | 放在哪 | 用途 |
| --- | --- | --- |
| `compiler.py` | `third_party/coral/backend/` | 挂接两段 IR，选择结构化入口。 |
| `structured.py` | 同目录 | 分派已验证的 TTIR 模式，运行 SDK passes，生成 RV32 MemRef 入口并校验实际缓冲区。 |
| `strided_lowering.py`、`strided-bias.mlir` | 同目录，来自 5.2 | 用实际 stride、矩形 mask 和 pid 建立二维 subview。 |
| `loop_lowering.py`、`dynamic-control.mlir` | 同目录，来自 5.3 | 验证并生成带循环状态的 SCF。 |
| `transpose_lowering.py` | 同目录，来自 5.4 | 生成矩形转置。 |
| `structured_jit.py` | `third_party/coral/unittest/L05/` | 直接运行正式 Triton JIT。 |

## 2. 写入结构化阶段与 ABI 入口

保存以下两个完整文件。第 4 章的 driver 会从编译元数据读取布局记录，并在任何设备写入或启动前核对实际 buffer 长度与 alias。支持的结构化路径只用调用方已分配的缓冲，出现尚未规划的 `memref.alloc`、`alloca` 或 `copy` 时明确拒绝。若以后要支持需要设备暂存的算子，从 5.5 的容量分析扩展此边界。

### `structured.py`

```python
"""Coral structured chapter: TTIR matching, SDK lowering, and ABI bridge."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .loop_lowering import lower_loop_sum
from .strided_lowering import lower_strided_bias
from .transpose_lowering import lower_transpose


def make_structured(module, metadata):
    with TemporaryDirectory(prefix="coral-structured-") as temp:
        path = Path(temp) / "input.ttir"
        path.write_text(str(module), encoding="utf-8")
        kinds = metadata["coral_arg_kinds"]
        if kinds == ["*i32"] * 3 + ["i32"] * 4:
            text, tile = lower_strided_bias(path, with_shape=True)
            metadata["coral_layout"] = ["bias", *tile]
        elif kinds == ["*i32"] * 2 + ["i32"] * 3:
            text, width = lower_loop_sum(path)
            metadata["coral_layout"] = ["loop", width]
        elif kinds == ["*i32", "*i32"]:
            text, count = lower_transpose(path, buffer_form=True)
            metadata["coral_layout"] = ["transpose", count]
        else:
            raise ValueError("unsupported structured TTIR signature")
    # Correlate the new module and the ABI entry with the original public symbol.
    # The SSA matchers validate the name and preserve it when producing func.func.
    return ('module attributes {llvm.target_triple = "riscv32-unknown-unknown-elf", '
            'llvm.data_layout = "e-m:e-p:32:32-i64:64-n32-S128"} {\n' + text + "\n}\n")


def run_tool(tool, source, *flags):
    result = subprocess.run([tool, *flags], input=source, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{Path(tool).name} failed:\n{result.stderr}")
    return result.stdout


def make_bufferized(mlir_opt, source):
    result = run_tool(
        mlir_opt, source,
        "--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map",
    )
    # The supported kernels use only caller-owned buffers and subviews.
    # Reject storage that has no DTCM placement or runtime allocator.
    if re.search(r"\bmemref\.(?:alloc|alloca|realloc|copy)\b", result):
        raise ValueError("NC_UNPLANNED_DTCM_STORAGE")
    return result


def make_llvm(mlir_opt, translate, opt, source):
    llvm_dialect = run_tool(
        mlir_opt, source, "--convert-linalg-to-loops", "--convert-scf-to-cf",
        "--expand-strided-metadata", "--lower-affine",
        "--finalize-memref-to-llvm=index-bitwidth=32", "--convert-arith-to-llvm=index-bitwidth=32",
        "--convert-func-to-llvm=index-bitwidth=32", "--convert-cf-to-llvm=index-bitwidth=32",
        "--reconcile-unrealized-casts",
    )
    llvm = run_tool(translate, llvm_dialect, "--mlir-to-llvmir")
    run_tool(opt, llvm, "-passes=verify", "-disable-output")
    return llvm


def validate_launch(layout, args, indices, grid):
    values = [args[i] for i in indices]
    mode, *shape = layout
    buffers = values[:3] if mode == "bias" else values[:2]
    if len({buffer.address for buffer in buffers}) != len(buffers):
        raise ValueError("NC_UNSUPPORTED_ALIAS")
    sizes = [buffer.length for buffer in buffers]
    if mode == "bias":
        m, n, sx, sy = values[3:]
        bm, bn = shape
        ok = (0 < m and 0 < n <= bn and n <= sx and n <= sy
              and grid == ((m + bm - 1) // bm, 1, 1)
              and (m - 1) * sx + n <= sizes[0] and n <= sizes[1]
              and (m - 1) * sy + n <= sizes[2])
    elif mode == "loop":
        n, rounds, stride = values[2:]
        active = min(n, shape[0])
        ok = (n >= 0 and rounds >= 0 and stride >= active and grid == (1, 1, 1)
              and active <= sizes[1]
              and (not rounds or not active or (rounds - 1) * stride + active <= sizes[0]))
    else:
        ok = grid == (1, 1, 1) and min(sizes) >= shape[0]
    if not ok:
        raise ValueError("NC_UNSUPPORTED_LAYOUT")


def emit_structured_entry(symbol, layout):
    mode, *shape = layout
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("invalid Coral kernel symbol")

    # A descriptor supplies two pointers, offset, sizes and strides.
    def desc(ptr, size, stride):
        return (["int32_t *", "int32_t *", "int32_t"] + ["int32_t"] * (2 * len(size)),
                [ptr, ptr, "0", *size, *stride])

    if mode == "bias":
        declarations = """  int32_t m = args->scalars[0], n = args->scalars[1];
  int32_t sx = args->scalars[2], sy = args->scalars[3], pid = args->program_id[0];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[2];"""
        descriptors = [desc("x", ["m", "n"], ["sx", "1"]), desc("b", ["n"], ["1"]),
                       desc("y", ["m", "n"], ["sy", "1"])]
        tail = ["m", "n", "pid"]
    elif mode == "loop":
        declarations = f"""  int32_t n = args->scalars[0], rounds = args->scalars[1];
  int32_t stride = args->scalars[2];
  int32_t active = n < {shape[0]} ? n : {shape[0]};
  int32_t count = (rounds && active) ? (rounds - 1) * stride + active : 0;"""
        descriptors = [desc("x", ["count"], ["1"]), desc("b", ["active"], ["1"])]
        tail = ["n", "rounds", "stride"]
    else:
        declarations = ""
        descriptors = [desc("x", [str(shape[0])], ["1"]), desc("b", [str(shape[0])], ["1"])]
        tail = []
    types = [ty for desc_types, _ in descriptors for ty in desc_types] + ["int32_t"] * len(tail)
    values = [value for _, desc_values in descriptors for value in desc_values] + tail

    return f"""#include <stdint.h>
#include "task_abi.h"
_Static_assert(sizeof(NcKernelArgs) == 68 && sizeof(uintptr_t) == 4, "RV32 ABI v2");
extern void {symbol}({", ".join(types)});
void kernel_entry(const void *frame) {{
  const NcKernelArgs *args = frame;
  if (args->abi != 2 || args->size != sizeof(*args) || args->core_id != 0 || !args->done)
    return;
  int32_t *x = (int32_t *)(uintptr_t)args->bindings[0];
  int32_t *b = (int32_t *)(uintptr_t)args->bindings[1];
{declarations}
  {symbol}({", ".join(values)});
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}}
"""
```


### `compiler.py`

下方合并了 4.3 和本节的完整改动。标准 Linalg、MemRef、Bufferization 和转换 pass 由 SDK 工具注册，下面的运行路径可以直接使用已构建的第 3 章 C++ 插件。只修改这些 Python 文件时，重启测试进程即可。改动第 3 章的 C++ Pass 时，执行 `cmake --build build/coral-llvm24 --target triton --parallel 4`。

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
from . import structured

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
  use_structured_pipeline: bool = False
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
    for name in ("structured.py", "strided_lowering.py", "transpose_lowering.py", "loop_lowering.py",
                 "strided-bias.mlir", "dynamic-control.mlir"):
      digest.update(hashlib.sha256((_BACKEND_DIR / name).read_bytes()).digest())
    for name in ("clang", "ld.lld", "mlir-opt", "mlir-translate", "opt"):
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
    if "coral_layout" in metadata:
      return structured.emit_structured_entry(metadata["name"], metadata["coral_layout"])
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
    if options.use_structured_pipeline:
      if options.abi_version not in (0, 2):
        raise ValueError("structured kernels in Chapter 5 require ABI v2")
      stages["structured"] = structured.make_structured
      stages["bufferized"] = lambda src, metadata: structured.make_bufferized(_sdk_tool("mlir-opt"), src)
      stages["llir"] = lambda src, metadata: structured.make_llvm(
          _sdk_tool("mlir-opt"), _sdk_tool("mlir-translate"), _sdk_tool("opt"), src)
    else:
      stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
    stages["elf"] = lambda src, metadata: self.make_elf(src, metadata, options)
```

## 3. 运行单核 JIT 测试

把下面文件保存为 `third_party/coral/unittest/L05/structured_jit.py`。它从标准 `@triton.jit` kernel 开始，分别读取 `compiled.asm["structured"]`、`["bufferized"]` 与最终 ELF。执行环节直接复用第 4 章的 `Core0RtlTransport`（`coral-rvv-sim` 单核 RTL）运行唯一裸机 ELF，核对二维尾块、padding、越界 stride 拒绝、0/1/3 轮循环、转置和标量 while（下文第 4 节的 `examples/ch05/run.py --qemu` 仅为可选的宿主独立数值对照脚本）。

```python
import os

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

"""S4 structured addressing, layout changes and control flow."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=("M", "N", "SX", "SY"))
def strided_bias(X, Bias, Y, M, N, SX, SY, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    value = tl.load(X + rows[:, None] * SX + cols[None, :], valid, other=0)
    bias = tl.load(Bias + cols, cols < N, other=0)
    tl.store(Y + rows[:, None] * SY + cols[None, :], value + bias[None, :], valid)


@triton.jit(do_not_specialize=("N", "R", "STRIDE"))
def loop_sum(X, Y, N, R, STRIDE, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.int32)
    pointer = X + cols
    for _ in range(R):
        acc += tl.load(pointer, cols < N, other=0)
        pointer += STRIDE
    tl.store(Y + cols, acc, cols < N)


@triton.jit
def transpose_tile(X, Y):
    offsets = tl.arange(0, 8)
    tile = tl.reshape(tl.load(X + offsets), (2, 4))
    tl.store(Y + offsets, tl.reshape(tl.trans(tile), (8,)))


@triton.jit(do_not_specialize=("R", "FLAG"))
def scalar_while(X, Y, R, FLAG):
    value = tl.load(X)
    index = 0
    while index < R:
        if FLAG:
            value += 2
        else:
            value -= 1
        index += 1
    tl.store(Y, value)

@triton.jit(do_not_specialize=("M", "N", "SX", "SY"))
def invalid_bias_mask(X, Bias, Y, M, N, SX, SY, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    valid = (rows[:, None] < M) & (cols[None, :] >= N)
    value = tl.load(X + rows[:, None] * SX + cols[None, :], valid, other=0)
    bias = tl.load(Bias + cols, cols < N, other=0)
    tl.store(Y + rows[:, None] * SY + cols[None, :], value + bias[None, :], valid)


from triton.backends.coral.driver import activate_coral
from triton.backends.coral.rtl_transport import Core0RtlTransport
from triton.backends.coral.runtime_abi import allocate_i32

transport = Core0RtlTransport()
session = activate_coral(transport)
options = {"use_structured_pipeline": True}

m, n, sx, sy = 5, 5, 11, 9
x_values = list(range(m * sx))
bias_values = [4, -3, 10, 2, 17]
x = allocate_i32(session, x_values)
bias = allocate_i32(session, bias_values)
y = allocate_i32(session, [-999] * (m * sy))
compiled = strided_bias[(2,)](x, bias, y, m, n, sx, sy, BM=4, BN=8, **options)
assert "linalg.generic" in compiled.asm["structured"]
assert "memref.subview" in compiled.asm["bufferized"]
assert compiled.asm["elf"].startswith(b"\x7fELF")
assert [a["program_id"] for a in transport.launches] == [[0, 0, 0], [1, 0, 0]]
assert y.read_i32() == [
    x_values[row * sx + col] + bias_values[col] if col < n else -999
    for row in range(m) for col in range(sy)
]
before = len(transport.launches)
try:
    strided_bias[(2,)](x, bias, y, m, n, 1000, sy, BM=4, BN=8, **options)
except ValueError as error:
    assert str(error) == "NC_UNSUPPORTED_LAYOUT"
else:
    raise AssertionError("out-of-range stride accepted")
assert len(transport.launches) == before

try:
    invalid_bias_mask[(2,)](x, bias, y, m, n, sx, sy, BM=4, BN=8, **options)
except ValueError as error:
    assert "expected the signed rectangular mask" in str(error), error
else:
    raise AssertionError("wrong TTIR mask accepted")
assert len(transport.launches) == before

src = allocate_i32(session, range(21))
for count in (0, 1, 3):
    out = allocate_i32(session, [-7] * 8)
    compiled = loop_sum[(1,)](src, out, 5, count, 7, BLOCK=8, **options)
    assert "iter_args" in compiled.asm["structured"]
    assert out.read_i32() == [sum(col + row * 7 for row in range(count)) for col in range(5)] + [-7] * 3

src = allocate_i32(session, range(8))
out = allocate_i32(session, [-7] * 8)
compiled = transpose_tile[(1,)](src, out, **options)
assert "linalg.transpose" in compiled.asm["structured"]
assert out.read_i32() == [0, 4, 1, 5, 2, 6, 3, 7]

src = allocate_i32(session, [10])
for flag, expected in ((0, 7), (1, 16)):
    out = allocate_i32(session, [-7])
    compiled = scalar_while[(1,)](src, out, 3, flag)
    assert out.read_i32() == [expected]
print("PASS native structured core0: strided bias, padding, range rejection, recurrence, transpose and while")
```

从 `triton-coral` 根目录执行：

```bash
export CORAL_LLVM_ROOT="$PWD/../coralnpu-compiler/out/llvm-zvt/install"
TRITON_CACHE_DIR="$(mktemp -d /tmp/coral-ch05-cache-XXXXXX)" \
  .venv/bin/python third_party/coral/unittest/L05/structured_jit.py
```

预期打印 `PASS native structured core0: strided bias, padding, range rejection, recurrence, transpose and while`。若标准 IR 出现 `NC_UNPLANNED_DTCM_STORAGE`，检查 bufferization 后是否引入了调用方工作区之外的分配或拷贝。真实 Coral 设备的装载和执行按本节 G4 验收。

## 4. 运行完整参考测试

从教程仓库根目录执行。使用同一 Triton venv 和锁定 SDK，数值测试在 x86-64 Linux/WSL 运行。

```bash
cd "${CORAL_DOCS:-$PWD}"
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
py="$workspace/triton-coral/.venv/bin/python"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
examples="$PWD/docs/codex/triton-coral/examples"
out=$(mktemp -d /tmp/coral-chapters-XXXXXX)

"$py" -B "$examples/ch05/run.py" --sdk "$sdk" --out "$out" --qemu qemu-riscv32
```

预期先看到 `PASS TTIR/FileCheck, structured→bufferized→LLVM verifier and RV32 object`，最后是 `PASS ch05: 7 numerical cases`。脚本把 `structured.mlir`、两种布局配置的 bufferized IR、`llvm-dialect.mlir`、`kernel.ll`、`kernel-rv32.o` 以及 `summary.json` 写到报告目录。使用 `--qemu` 时另外生成 `strided-bias.elf` 与 `strided-bias-linux.elf`，执行两个逻辑 program 并验证 v2 帧的完成字和输出 padding。省略参数可以只跑宿主对照。

| 检查 | 预期 |
| --- | --- |
| `S4.stride-broadcast` | 用 11/9 两套 stride 处理 5×7，有效区逐项正确，Y 的 padding 保持原值，空 tile 没有输出修改。 |
| `S4.loop.r0/r1/r3` | 三种循环次数均正确。0 次返回初始累加值，不读取输入。 |
| `S4.while.0/1` | 同一运行时 while 分别得到 6 和 15。 |
| `S4.transpose` | 从真实 TTIR 生成 `linalg.transpose`，读回 `[-7,5,-4,8,-1,11,2,14]`。 |
| 暂存预算 | 对齐后 44 字节通过，43 字节返回 `NC_DTCM_CAPACITY`。 |

[run.py](../../examples/ch05/run.py) 从全部七个 Triton 源码正例生成 TTIR。二维广播和转置分别由 [strided_lowering.py](../../examples/ch05/strided_lowering.py) 和 [transpose_lowering.py](../../examples/ch05/transpose_lowering.py) 匹配实际 TTIR。动态循环仍使用独立的 SCF 示例。宿主核对七组数值，RV32/QEMU 核对二维 stride 的 ABI 和回读。正式后端接入时，在同样的导出点对照实际 pass 输出，不用参考 IR 替换适配器返回的产物。

### 可选的 TTS 和 C++ 检查

已有 Triton C++ 构建后执行。指定的 Ascend checkout 需包含第 5.1 节固定的提交，可复用该节的 `src` 目录。

```bash
triton="$workspace/triton-coral"
ascend_src="$src"
"$py" -B "$examples/ch05/check_native.py" --sdk "$sdk" \
  --triton "$triton" --triton-build "$triton/build/coral-llvm24" \
  --ascend-src "$ascend_src"
```

预期 `PASS ch05 native: TableGen and 6 C++ translation units (syntax)`。正式注册在 [5.1](01-tts-subset.md) 按项目构建验证。

## 5. 正式后端的 G4 设备门禁

```bash
# 从 Triton 仓库根目录执行，重建新增 C++ 注册和 pass。
cmake --build build/coral-llvm24 --target triton --parallel 4

"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S4 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g4"
```

实际适配器为 `S4.stride-broadcast.jit` 保存 structured、bufferized、LLVM 和 ELF，分别检查动态 stride、物理 padding、是否出现意外的 alloc/copy，以及输出。再对照 `S1.copy.jit` 和 `S2.inplace.jit`。阶段名只说明编译经过了哪个入口，G4 还要核对生成的 IR、真实设备结果和能力范围。

## 可选进阶优化：2 级循环软件流水（Pass 5）

结构化主线经 `ConvertLinalgToLoopsPass` 生成最内层 `scf.for` 后，可在 `SCFToControlFlow` 之前挂接 [CoralSoftwarePipeliningPass.cpp](../../examples/ch08/passes/CoralSoftwarePipeliningPass.cpp)，利用 LLVM 24 `scf::pipelineForLoop()` 将串行 `load → compute → store` 自动拆成 **Prologue → Steady-State → Epilogue**，在稳态循环中提前发射下一拍预取、解开 Load-to-Use 停顿（完整汇编对照见 [8.5 节第 6 节](../ch08-single-core-coverage/05b-opt-layout-pipelining-interchange.md#6-优化五2-级循环软件流水coralsoftwarepipeliningpasscpp)）。

## 实测收官：`CORAL_PIPELINE=structured` + `CoralMidEndSliceFusionPass`（`compiler-1 @ 989fe51d59`）

在远程 `compiler-1` 的 `libtriton.so` 中，[TritonToStructuredPass.cpp](../../examples/ch05/TritonToStructuredPass.cpp) 与 [StandardPipeline.cpp](../../examples/ch05/StandardPipeline.cpp) 已与全部 12 个 `CoralOpt` Pass 串联为 `CORAL_PIPELINE=structured`，通过 [test_structured_pipeline_rtl.py](../../examples/ch08/test_structured_pipeline_rtl.py) 在真实 `@triton.jit` 算子上取得超越手写 RVV `direct` 路径的 Live RTL 实测（全部 `err=0.0e+00`）：

- **`vec_add_s`（`N=37, BLOCK=64`）**：`direct 448c / 315i` → **`structured 209c / 119i`（`2.14×`）**
- **`vec_add_s`（`N=100, BLOCK=128`）**：`direct 819c / 587i` → **`structured 365c / 215i`（`2.24×`）**
- **`fused_chain_s`（`N=100, BLOCK=128`）**：`direct 1476c / 852i` → **`structured 618c / 294i`（`2.39×`）**，`linalg.generic 4 → 1`

> 完整前后优化对照（含未开 `SliceFusion` 时的 `614/1130/1741` cycles）见 [8.5 节](../ch08-single-core-coverage/05-single-core-optimizations.md)。

---

## 导航

- 上一节：[5.5 节：完成 Bufferization、资源检查及 LLVM 降低](05-bufferization-llvm.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)


## 后续演进：`CORAL_PIPELINE=auto` 预检分派与 Zvt 挂载点（`a340cda660`）

在 `989fe51d59` 打通 `CORAL_PIPELINE=structured` 之后，主线继续补齐了两项工程收口：
1. **默认开启 `CORAL_PIPELINE=auto`（`b98c48a8eb`）**：在 `triton_coral.cc` 暴露 `coral.can_run_structured(mod)`（零开销 C++ 预检），1D 仿射核自动走 `structured`（官方 `01-vector-add N=37` **`439 → 199` cycles / `9.39×` vs 标量**，`FlagGems relu N=32` **`478 → 180` cycles / `2.66×`**），其余含归约/循环/`tl.dot`/`extern` 的核零噪音自动回退 `direct`。
2. **预留 Zvt 串联挂载点（`a340cda660`）**：`add_coral_structured_pipeline(..., enable_zvt=False)` 在 `addCoralBufferize(pm)` 之后、`addCoralStandardLLVM(pm)` 之前串入 `createLinalgToCoralTilePass()` → `createCoralTileToDeviceCallPass()`；通过 `CORAL_ENABLE_ZVT=1` 按需开启（详见 [7.3 节](../ch07-matrix-zvt/03-zvt-instruction-gen.md)）。

### 完整头文件 `TritonToStructured.h`

对应 [examples/ch05/TritonToStructured.h](../../examples/ch05/TritonToStructured.h)（`createTritonToStructuredPass` 与 `canRunStructuredPipeline` 预检声明）：

```cpp
#ifndef CORAL_TRITON_TO_STRUCTURED_H
#define CORAL_TRITON_TO_STRUCTURED_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::tts {

/// Convert real 1D Triton TTIR kernels (tt.func, tt.make_range, tt.splat,
/// tt.addptr, tt.load, tt.store, arith/math elementwise ops) into standard
/// func.func + tts.{make_tptr,load,store} + linalg.generic + tensor ops so
/// CoralOpt (Fusion / DTCMTiling / LoopInterchange / StaticMemoryPlanner /
/// SoftwarePipelining) and StandardPipeline lower them end-to-end to RV32V.
std::unique_ptr<Pass> createTritonToStructuredPass();

/// Wrap post-LLVM memref-descriptor kernel funcs with flat !llvm.ptr Coral entry ABI
/// (matches backend/runtime/entry.c.in with alwaysinline zero descriptor overhead).
std::unique_ptr<Pass> createCoralBarePtrWrapperPass();

/// Fast zero-overhead predicate: returns true iff every op inside module
/// is cleanly supported by the optimized 1D structured pipeline.
bool canRunStructuredPipeline(mlir::ModuleOp module);

} // namespace mlir::tts

#endif // CORAL_TRITON_TO_STRUCTURED_H
```
