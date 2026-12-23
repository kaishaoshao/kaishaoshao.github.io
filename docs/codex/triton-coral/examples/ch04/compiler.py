###-----------------------------------------------------------------------------
## Triton 编译器核心（Ch04: 支持 ABI v2/v3 与标准 JIT 特化缓存）
###-----------------------------------------------------------------------------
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

_BACKEND_DIR = Path(__file__).resolve().parent
_RUNTIME = _BACKEND_DIR / "runtime"
_RUNTIME_FILES = ("start.S", "task_abi.h", "link.ld", "entry.c.in")

_CORAL_TARGET = "--target=riscv32-unknown-elf"
_CORAL_FLAGS = ("-march=rv32imf_zicsr_zve32f_zvl128b", "-mabi=ilp32", "-mno-relax")
_CORAL_ZVT_MARCH = "rv32imf_zicsr_zve32f_zvl128b_zvtbase_zvt8e_zvt16e_zvti8i32mm_zvtf16f32mm_zvtf32f32mm"
_CORAL_ZVT_FLAGS = (f"-march={_CORAL_ZVT_MARCH}", "-mabi=ilp32", "-mno-relax")
_RUNTIME_EXTRA_SRCS = ("collectives.c", "coral_libm.c", "freestanding_mem.c", "softfp_builtins.c")
_ZVT_RUNTIME_SRCS = ("coral_zvt.S", "coral_zvt_host.c")


def _zvt_enabled(options) -> bool:
  return bool(getattr(options, "enable_zvt", False)) or os.environ.get("CORAL_ENABLE_ZVT", "0") == "1"


def _aot_opt() -> str:
  level = os.environ.get("CORAL_AOT_OPT", "2")
  if level not in ("0", "2", "s", "z"):
    raise ValueError("CORAL_AOT_OPT must be 0 or 2")
  return f"-O{level}"


def _sdk_tool(name: str) -> Path:
  root = os.environ.get("CORAL_LLVM_ROOT") or os.environ.get("LLVM_SYSPATH")
  if root:
    sdk_root = Path(root).resolve()
  else:
    repo_root = _BACKEND_DIR.parents[2]
    candidates = [
      repo_root.parent / "coralnpu-compiler/out/llvm-zvt/install",
      repo_root.parent / "llvm-zvt/install",
    ]
    sdk_root = next((p.resolve() for p in candidates if (p / "bin" / name).is_file()), candidates[0].resolve())
  tool = sdk_root / "bin" / name
  if not tool.is_file() or not os.access(tool, os.X_OK):
    raise RuntimeError(f"Coral LLVM tool unavailable: {tool}")
  return tool


@dataclass(frozen=True)
class CoralOptions:
  arch: str = "coral-rv32"
  num_warps: int = 1
  num_stages: int = 1
  num_ctas: int = 1
  debug: bool = False
  sanitize_overflow: bool = False
  abi_version: int = 0
  enable_fp_fusion: bool = False
  extern_libs: tuple = ()
  allowed_dot_input_precisions: tuple = ("ieee",)
  launch_cooperative_grid: bool = False
  instrumentation_mode: str = ""
  fpsan_homomorphic_casts: bool = False
  enable_coral_opt: bool = False
  enable_zvt: bool = False

  def hash(self):
    key = "_".join([f"{k}-{v}" for k, v in self.__dict__.items()])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class CoralBackend(BaseBackend):

  @staticmethod
  def supports_target(target: GPUTarget) -> bool:
    return (
        target.backend == "coral"
        and target.arch in ("coral-rv32", "rv32imf_zve32x", "rv32imf_zve32f")
        and target.warp_size == 1
    )

  def __init__(self, target: GPUTarget) -> None:
    super().__init__(target)
    self.binary_ext = "elf"

  def hash(self) -> str:
    digest = hashlib.sha256(
        repr((self.target, _CORAL_TARGET, _CORAL_FLAGS, _CORAL_ZVT_FLAGS, _aot_opt(), os.environ.get("CORAL_ENABLE_RVV", "0"), os.environ.get("CORAL_ENABLE_OPT", "0"), os.environ.get("CORAL_ENABLE_ZVT", "0"), os.environ.get("CORAL_PIPELINE", "auto"))).encode()
    )
    for name in (*_RUNTIME_FILES, *_RUNTIME_EXTRA_SRCS, *_ZVT_RUNTIME_SRCS):
      digest.update(name.encode())
      digest.update(hashlib.sha256((_RUNTIME / name).read_bytes()).digest())
    for py_name in ("entry_codegen.py", "runtime_abi.py", "abi.py", "libdevice.py"):
      digest.update(py_name.encode())
      digest.update(hashlib.sha256((_BACKEND_DIR / py_name).read_bytes()).digest())
    for name in ("clang", "ld.lld"):
      tool = _sdk_tool(name)
      stat = tool.stat()
      digest.update(repr((str(tool), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()

  def parse_options(self, options: dict) -> CoralOptions:
    opts = {
        k: options[k]
        for k in CoralOptions.__dataclass_fields__.keys()
        if k in options and options[k] is not None
    }
    return CoralOptions(**opts)

  def load_dialects(self, context) -> None:
    coral.load_dialects(context)

  def pack_metadata(self, metadata):
    return (
        metadata.num_warps,
        getattr(metadata, "num_ctas", 1),
        getattr(metadata, "shared", 0),
    )

  def get_codegen_implementation(self, options):
    return {"min_dot_size": lambda lhs, rhs: (16, 16, 16)}

  def get_module_map(self) -> Dict[str, ModuleType]:
    from . import libdevice
    return {"triton.language.extra.libdevice": libdevice}

  @staticmethod
  def entry_source(metadata) -> str:
    return emit_entry(
        metadata["name"],
        metadata["coral_arg_kinds"],
        version=metadata["abi_version"],
        with_context=True,
    )

  @staticmethod
  def make_ttir(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    pm.run(mod, "coral_make_ttir")

    entry_name = mod.get_entry_func_name()
    if entry_name:
      metadata["name"] = entry_name
      fn = mod.get_function(entry_name)
      kinds = list(mod.get_function_signature(fn))
    else:
      names = re.findall(r"tt\.func\s+(?:public\s+)?@([a-zA-Z_][a-zA-Z0-9_]*)", str(mod))
      metadata["name"] = names[0] if names else "coral_kernel"
      kinds = []
    metadata["coral_arg_kinds"] = kinds
    metadata["abi_version"] = select_abi(kinds, options.abi_version)
    metadata["num_warps"] = options.num_warps
    metadata["shared"] = 0
    metadata["warp_size"] = 1
    return mod

  @staticmethod
  def make_llir(src, metadata, options):
    pm = ir.pass_manager(src.context)
    pm.enable_debug()
    pipeline = os.environ.get("CORAL_PIPELINE", "auto")
    use_structured = (
        pipeline == "structured"
        or (pipeline == "auto" and coral.can_run_structured(src))
    )
    use_zvt = _zvt_enabled(options)
    metadata["coral_zvt_enabled"] = use_zvt
    if use_structured:
      metadata["coral_pipeline_used"] = "structured"
      coral.passes.add_coral_structured_pipeline(pm, enable_zvt=use_zvt)
    else:
      metadata["coral_pipeline_used"] = "direct"
      if options.enable_coral_opt or os.environ.get("CORAL_ENABLE_OPT", "0") == "1":
        coral.passes.add_coral_opt_pipeline(pm)
      if use_zvt:
        coral.passes.add_coral_linalg_to_tile(pm)
        coral.passes.add_coral_tile_to_device_call(pm)
      coral.passes.add_to_llvmir(pm)
    pm.run(src, "coral_make_llir")
    context = llvm.context()
    return str(llvm.to_module(src, context))

  @staticmethod
  def make_elf(src, metadata, options):
    name = metadata["name"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
      raise ValueError(f"invalid Coral kernel symbol: {name!r}")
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
      use_zvt = bool(metadata.get("coral_zvt_enabled")) or _zvt_enabled(options)
      target = (_CORAL_TARGET, *(_CORAL_ZVT_FLAGS if use_zvt else _CORAL_FLAGS))
      kernel_o = work / "kernel.o"
      start_o = work / "start.o"
      entry_o = work / "entry.o"
      elf = work / "kernel.elf"

      run(clang, *target, _aot_opt(), "-fno-unroll-loops", "-mllvm", "-inline-threshold=0", "-c", str(llir), "-o", str(kernel_o))
      run(clang, *target, "-c", str(_RUNTIME / "start.S"), "-o", str(start_o))
      entry_src = work / "entry.c"
      entry_src.write_text(CoralBackend.entry_source(metadata), encoding="utf-8")
      run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
          "-I", str(_RUNTIME), "-c", str(entry_src), "-o", str(entry_o))
      extra_objs = []
      for src_name in _RUNTIME_EXTRA_SRCS:
        obj = work / f"{Path(src_name).stem}.o"
        run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector", "-fno-builtin", "-ffunction-sections", "-msmall-data-limit=0",
            "-I", str(_RUNTIME), "-c", str(_RUNTIME / src_name), "-o", str(obj))
        extra_objs.append(str(obj))
      if use_zvt:
        zvt_s_o = work / "coral_zvt.o"
        zvt_h_o = work / "coral_zvt_host.o"
        run(clang, *target, "-c", str(_RUNTIME / "coral_zvt.S"), "-o", str(zvt_s_o))
        run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector", "-fno-builtin",
            "-ffunction-sections", "-msmall-data-limit=0",
            "-I", str(_RUNTIME), "-c", str(_RUNTIME / "coral_zvt_host.c"), "-o", str(zvt_h_o))
        extra_objs.extend([str(zvt_s_o), str(zvt_h_o)])
      run(linker, "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined", "--gc-sections",
          "-T", str(_RUNTIME / "link.ld"),
          str(start_o), str(entry_o), str(kernel_o), *extra_objs, "-o", str(elf))
      return elf.read_bytes()

  def add_stages(self, stages: dict, options: CoralOptions, language: Language) -> None:
    stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
    stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
    stages["elf"] = lambda src, metadata: self.make_elf(src, metadata, options)
