# 2.5 节：裸机入口包装、ABI v2 绑定与静态 RV32 ELF

## 1. 这节课做什么

2.1–2.4 节导出的 `.ll` 文件还只是孤立的函数（没有栈指针初始化、没有读取 ABI 参数帧、没有停核指令）。本节把裸机运行所需的底层文件放进 `third_party/coral/backend/runtime/`，并替换你已有 `third_party/coral/backend/compiler.py` 里的占位 `make_elf()`，让 `triton.compile()` 直接产出静态 RV32 ELF：

```text
start.S (_start: 设栈 + 开启 FP + 传帧地址 a0 -> 调 kernel_entry -> wfi)
  │
  ▼
entry.c (静态两指针入口，给 2.1–2.3 的 *i32/*i32 内核经 --defsym=coral_kernel=<name> 绑定)
  或 entry_codegen.py (动态多类型入口生成器，自动承接 2.4 的多参数/FP32 内核，并在 3.0 一步打开 context)
  │
  ▼
kernel.o (Triton 生成的标量函数，如 scalar_copy / scalar_add / scalar_sum_positive)
  │
  ▼  ld.lld -static --no-relax -T link.ld
kernel.elf (ITCM 0x00000000 RX + DTCM DATA 0x00010100 RW)
```

> **为什么同时保留静态 `runtime/entry.c` 和 `backend/entry_codegen.py`？**
> - **教学直观**：两指针 `*i32` 内核（2.1–2.3 的 `empty_kernel` / `scalar_copy` / `scalar_add`）直接走手写的静态 `runtime/entry.c` + `--defsym=coral_kernel=<name>`，裸机启动与链接符号绑定一目了然。
> - **不破坏 2.4、不返工 3.0**：当 `make_elf()` 遇到 2.4 的多参数或多类型内核（如 `scalar_sum_positive(X, Y, N)`、`masked_offset_copy_f32`）时，自动改调 `entry_codegen.emit_entry(..., with_context=False)` 动态生成匹配签名的 C 入口；到了 [3.0 节](../ch03-block-mask/00-abi-v2-program-context.md) 只需把 `with_context` 切到 `True`，一条直线演进，零返工！

开始前建议先看 [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](../ch00-triton-ir/04-riscv-rv32-abi-elf.md) 与 [1.2 节：ABI v2 参数帧](../ch01-skeleton/02-abi-contract.md)。

## 2. 准备设备端运行时文件（附逐行注释）

在 `triton-coral` 根目录创建 `third_party/coral/backend/runtime/` 并复制芯片端 ABI 头文件：

```bash
cd "${CORAL_WORKSPACE:-$HOME/work/coral}/triton-coral"
mkdir -p third_party/coral/backend/runtime
cp ../coralnpu/experiments/multicore/device/task_abi.h third_party/coral/backend/runtime/
```

### A. 启动汇编：`third_party/coral/backend/runtime/start.S`

```asm
/* 放进专用段 .text.start；链接脚本会用 KEEP(*(.text.start)) 把它固定在 ITCM 0x00000000。 */
.section .text.start,"ax",@progbits
.globl _start
.type _start,@function
_start:
  /* 1. 设置栈顶指针 sp = 0x00018000（DTCM 32 KiB 顶部，16 字节对齐，栈向低地址增长）。
   *    lui 把 20 位立即数 0x18 左移 12 位写进目标寄存器，因此 0x18 << 12 = 0x18000。 */
  lui sp, 0x18

  /* 2. 将固定 ABI 参数帧地址 0x00010000 放进第 1 个函数参数寄存器 a0，
   *    对应 C 函数签名 void kernel_entry(const NcKernelArgs *args)。 */
  lui a0, 0x10

  /* 3. 开启 RV32F 浮点单元状态（mstatus.FS = Dirty/Initial，对应 bit[14:13] = 0x6000）
   *    并将浮点控制状态寄存器 fcsr 清零（默认舍入模式 RNE，清除异常标志）。
   *    这样 2.4 节生成的 flw / fadd.s / fsqrt.s 在裸机上不会触发非法指令异常。 */
  li t0, 0x6000
  csrs mstatus, t0
  fscsr zero

  /* 4. 跳转到 C 语言入口包装函数。 */
  call kernel_entry

1:
  /* 5. kernel_entry 返回后进入 WFI（Wait For Interrupt）停核状态，死循环兜底。
   *    控制核通过“完成字 == 1 且 核处于 WFI”来判断本次任务结束。 */
  wfi
  j 1b
.size _start, .-_start
```

### B. 静态两指针 ABI v2 入口：`third_party/coral/backend/runtime/entry.c`

用于 2.1–2.3 的两指针 `*i32` 标量内核（`empty_kernel` / `scalar_copy` / `scalar_add`）：

```c
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

/* 编译期锁死结构体大小与偏移：只要设备端和宿主 Python 打包器出现任何 1 字节偏差，
 * 编译立刻失败，绝不把错误留到硬件运行时。 */
_Static_assert(sizeof(uintptr_t) == 4, "RV32 only");
_Static_assert(sizeof(NcKernelArgs) == 68, "unexpected v2 frame size");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "unexpected v2 bindings");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "unexpected v2 done");

/* 声明占位符号 coral_kernel；最终链接时由 ld.lld 的
 * `--defsym=coral_kernel=<实际函数名>` 把它绑定到 Triton 生成的两指针 kernel。 */
extern void coral_kernel(int32_t *x, int32_t *y);

void kernel_entry(const NcKernelArgs *args) {
  /* 第二道防线：校验 ABI 版本号与帧长度。
   * 如果校验失败直接 return，不执行 kernel 也不写 done=1，控制核据此发现异常。 */
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;

  /* 从 ABI v2 帧中取出前两个 32 位设备地址，转为 C 指针后按 ILP32 ABI（a0, a1）传参。 */
  coral_kernel((int32_t *)(uintptr_t)args->bindings[0],
               (int32_t *)(uintptr_t)args->bindings[1]);

  /* 内存屏障：保证 kernel 对输出缓冲区的写入在总线上先于下面的完成字对外部可见。 */
  __asm__ volatile("fence rw,rw" ::: "memory");

  /* 向共享 SRAM 完成槽写 1；volatile 防止编译器把这次访存优化掉。 */
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
```

### C. 动态多类型入口生成器：`third_party/coral/backend/entry_codegen.py`

用于自动承接 2.4 的多参数/多类型标量内核（如 `scalar_sum_positive(X, Y, N)`、`masked_offset_copy_f32`、`scalar_hypot_f32`），并预留了 `with_context` 开关供 3.0 直接启用：

> **实测关键细节**：Triton 的 `ASTSource` 签名写 `"*fp32"` / `"fp32"`，但 MLIR `mod.get_function_signature(fn)` 返回的是 **`"*f32"` / `"f32"`**！下面同时兼容两种拼写，避免运行时报 `unsupported argument kind`。

```python
import re

# ABI v2 容量上限：最多 3 个 32 位设备指针槽（bindings[0..2]）和 4 个 32 位标量槽（scalars[0..3]）。
V2_MAX_BINDINGS = 3
V2_MAX_SCALARS = 4

# 同时兼容 MLIR get_function_signature() 的拼写（*f32）与 Triton ASTSource 拼写（*fp32）。
_PTR_C_TYPES = {
    "*i1": "uint8_t *",
    "*i8": "int8_t *",
    "*i16": "int16_t *",
    "*i32": "int32_t *",
    "*i64": "int64_t *",
    "*f32": "float *",
    "*fp32": "float *",
}

_INT_SCALARS = {"i1", "i8", "i16", "i32"}
_F32_SCALARS = {"f32", "fp32"}


def emit_entry(
    symbol: str,
    kinds: list[str],
    version: int = 2,
    with_context: bool = False,
) -> str:
    """按 TTIR 真实形参顺序生成 ABI v2 C 包装入口。

    - 2.5 节调用时传 with_context=False（与 2.4 标量函数签名一致）；
    - 3.0 节接通 program_id 后传 with_context=True，在末尾追加 const NcKernelArgs *args。
    """
    if version != 2:
        raise ValueError("Chapter 2/3 supports ABI v2; extend to v3 in Chapter 4 (4.2)")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError(f"invalid Coral kernel symbol: {symbol!r}")

    c_types = []
    c_args = []
    binding_idx = 0
    scalar_idx = 0
    needs_f32_helper = False

    # 按 Triton 源码形参顺序逐个消费 bindings[] 或 scalars[] 槽位。
    for kind in kinds:
        if kind in _PTR_C_TYPES:
            if binding_idx >= V2_MAX_BINDINGS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 3 pointer bindings")
            ctype = _PTR_C_TYPES[kind]
            c_types.append(ctype)
            c_args.append(f"({ctype})(uintptr_t)args->bindings[{binding_idx}]")
            binding_idx += 1
        elif kind in _INT_SCALARS:
            if scalar_idx >= V2_MAX_SCALARS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 4 scalar slots")
            c_types.append("uint32_t")
            c_args.append(f"args->scalars[{scalar_idx}]")
            scalar_idx += 1
        elif kind in _F32_SCALARS:
            if scalar_idx >= V2_MAX_SCALARS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 4 scalar slots")
            # ILP32 软浮点 ABI 下 float 与 uint32_t 按相同 32 位位模式传递，
            # 用 __builtin_memcpy 做类型安全位还原，避免严格别名 UB。
            needs_f32_helper = True
            c_types.append("float")
            c_args.append(f"coral_bits_to_f32(args->scalars[{scalar_idx}])")
            scalar_idx += 1
        else:
            raise ValueError(f"unsupported v2 runtime argument kind: {kind!r}")

    # 3.0 节打开 with_context=True 后，把整个 ABI 帧指针作为最后一个隐藏参数传给 kernel。
    if with_context:
        c_types.append("const NcKernelArgs *")
        c_args.append("args")

    params = ", ".join(c_types) if c_types else "void"
    helper = (
        "\nstatic inline float coral_bits_to_f32(uint32_t bits) {\n"
        "  float out;\n"
        "  __builtin_memcpy(&out, &bits, sizeof(out));\n"
        "  return out;\n"
        "}\n"
        if needs_f32_helper else ""
    )
    return f"""#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "RV32 required");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected v2 frame size");
_Static_assert(offsetof(NcKernelArgs, program_id) == 8, "unexpected program_id offset");
_Static_assert(offsetof(NcKernelArgs, grid) == 20, "unexpected grid offset");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "unexpected bindings offset");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "unexpected done offset");
{helper}
extern void {symbol}({params});

void kernel_entry(const NcKernelArgs *args) {{
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;
  {symbol}({", ".join(c_args)});
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}}
"""
```

### D. 静态链接脚本：`third_party/coral/backend/runtime/link.ld`

```ld
OUTPUT_ARCH(riscv)
ENTRY(_start)

/* 声明 Coral 核内私有存储布局：
 * - ITCM：0x00000000 起 8 KiB，存放指令（只读可执行 rx）
 * - DATA：0x00010100 起 0x6f00 字节（避开前 256B ABI 帧 0x10000~0x100FF，
 *         以及顶部 4 KiB 栈区 0x17000~0x18000） */
MEMORY {
  ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 8K
  DATA (rw) : ORIGIN = 0x00010100, LENGTH = 0x6f00
}

/* 显式定义 ELF 程序头（Program Headers），供加载器按权限校验段：
 * FLAGS(5) = PF_R(4) | PF_X(1)；FLAGS(6) = PF_R(4) | PF_W(2)。 */
PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}

SECTIONS {
  .text : {
    /* KEEP 确保 _start 不会被垃圾回收，且始终排在地址 0x00000000。 */
    KEEP(*(.text.start))
    *(.text .text.*)

    /* 字节序重点：RV32 的 nop（addi x0, x0, 0）小端机器码是 0x00000013（字节 13 00 00 00）。
     * LLD / GNU ld 的 FILL(...) 按大端字节序解释 32 位字面量，所以必须写 0x13000000。
     * ALIGN(256) 会将 .text 对齐到 256 字节边界（已对齐时不追加；
     * 若具体 RTL 要求末条指令后强制保留 256B 安全垫，可在 ALIGN 前加 `. += 256;`）。 */
    FILL(0x13000000)
    . = ALIGN(256);
  } > ITCM :text

  .data : {
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.data .data.* .sdata .sdata.*)
    . = ALIGN(4);
  } > DATA :data

  /* .bss 标记为 NOLOAD：不占 ELF 文件体积（p_filesz < p_memsz），
   * 加载器在装载 RW 段时把多出的 [p_filesz, p_memsz) 区间补零。 */
  .bss (NOLOAD) : {
    *(.bss .bss.* .sbss .sbss.*) *(COMMON)
    . = ALIGN(4);
  } > DATA :data

  /* 保留 RISC-V 属性段供 readelf/objdump 检查 ISA，不加载进设备内存（:NONE）。 */
  .riscv.attributes 0 : { KEEP(*(.riscv.attributes)) } :NONE
  /DISCARD/ : { *(.comment .note.* .eh_frame) }
}
```

## 3. 完整合并版 `third_party/coral/backend/compiler.py`（代入你 1.3–2.3 的已有代码）

下面完整代入了你仓库中已有的 `CoralOptions`、`supports_target`（含 `"coral-rv32"` / `"rv32imf_zve32x"`）、`parse_options`、`load_dialects`、`pack_metadata`、`make_ttir`、`make_llir`、`add_stages`，并在其上增量升级了 `hash()` 与 `make_elf()`。

特别注意两点兼容性处理：
1. **`_sdk_tool()` 按 `CORAL_LLVM_ROOT` → `LLVM_SYSPATH` → 仓库旁默认路径依次查找**：这样你之前写的 `unittest/L02/2-1.sh~2-3.sh`（使用 `LLVM_SYSPATH` 或默认相对路径）不需要改任何环境变量就能继续通过！
2. **`metadata["coral_arg_kinds"]` 一步命名到位**：从 2.5 起就叫 `coral_arg_kinds`（与第 3/4 章完全一致），不再在 3.0 改名。

```python
###-----------------------------------------------------------------------------
## Triton 编译器核心（2.5 完整合并版：沿用 1.3–2.3 骨架 + 静态/动态 ABI v2 ELF 生成）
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

# [2.5 新增] runtime/ 目录与本文件同级，存放 start.S / 静态 entry.c / task_abi.h / link.ld。
_BACKEND_DIR = Path(__file__).resolve().parent
_RUNTIME = _BACKEND_DIR / "runtime"
_RUNTIME_FILES = ("start.S", "entry.c", "task_abi.h", "link.ld")

# [2.5 新增] 与 2.1 的 DataLayout/Triple 保持一致：
# RV32IMF + Zicsr（start.S 用到 csrs/fscsr）+ ILP32 软浮点 ABI。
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
    repo_root = _BACKEND_DIR.parents[3]  # third_party/coral/backend -> triton-coral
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
    codegen_py = _BACKEND_DIR / "entry_codegen.py"
    digest.update(b"entry_codegen.py")
    digest.update(hashlib.sha256(codegen_py.read_bytes()).digest())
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
    return CoralOptions(**opts)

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

    # [2.5 升级] 优先使用 MLIR API 精确读取入口函数名和去掉 constexpr 后的运行时参数签名；
    # 与你 1.3–2.3 原有的正则提取保持兼容兜底。
    entry_name = mod.get_entry_func_name()
    if entry_name:
      metadata["name"] = entry_name
      fn = mod.get_function(entry_name)
      metadata["coral_arg_kinds"] = list(mod.get_function_signature(fn))
    else:
      names = re.findall(r"tt\.func\s+(?:public\s+)?@([a-zA-Z_][a-zA-Z0-9_]*)", str(mod))
      metadata["name"] = names[0] if names else "coral_kernel"
      metadata["coral_arg_kinds"] = []

    metadata["num_warps"] = options.num_warps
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
  @staticmethod
  def make_elf(src, metadata, options):
    """阶段 3：将文本 LLVM IR 编译并与裸机启动/入口层链接为静态 RV32 ELF（返回 bytes）。"""
    name = metadata["name"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
      raise ValueError(f"invalid Coral kernel symbol: {name!r}")

    kinds = list(metadata.get("coral_arg_kinds", []))
    # 2.1~2.3 的两指针 *i32 内核直接走手写静态 runtime/entry.c + --defsym；
    # 2.4 的多参数/多类型标量内核（如 *f32 / i32 / i1）自动走 entry_codegen.py。
    use_static_entry = (kinds == ["*i32", "*i32"])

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

      # 3. 编译 ABI v2 C 入口层 -> entry.o。
      if use_static_entry:
        entry_src = _RUNTIME / "entry.c"
        link_extra = (f"--defsym=coral_kernel={name}",)
      else:
        entry_src = work / "entry.c"
        entry_src.write_text(
            emit_entry(name, kinds, version=2, with_context=False),
            encoding="utf-8",
        )
        link_extra = ()

      run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
          "-I", str(_RUNTIME), "-c", str(entry_src), "-o", str(entry_o))

      # 4. 静态链接三个目标文件；--no-undefined 保证零未解析符号。
      run(linker, "-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined",
          *link_extra, "-T", str(_RUNTIME / "link.ld"),
          str(start_o), str(entry_o), str(kernel_o), "-o", str(elf))

      # Triton 规范要求最终二进制阶段返回 bytes。
      return elf.read_bytes()

  # [沿用 1.3–2.3]
  def add_stages(self, stages: dict, options: CoralOptions, language: Language) -> None:
    stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
    stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
    stages["elf"] = lambda src, metadata: self.make_elf(src, metadata, options)
```

## 4. 验证生成的静态 RV32 ELF（同时覆盖静态 `entry.c` 与 2.4 多类型 `entry_codegen.py`）

把下面存为 `third_party/coral/unittest/L02/build_elf.py`：

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


# 用例 1：两指针 *i32 -> 走静态 runtime/entry.c + --defsym=coral_kernel=scalar_add
@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    tl.store(Y, tl.load(X) + DELTA)


# 用例 2：三参数多类型 -> 自动走 entry_codegen.py（with_context=False）
@triton.jit(do_not_specialize=("N",))
def scalar_sum_positive(X, Y, N):
    acc = 0
    for i in range(0, N):
        v = tl.load(X + i)
        if v > 0:
            acc = acc + v
    tl.store(Y, acc)


target = GPUTarget("coral", "coral-rv32", 1)
out_dir = Path("/tmp/coral-ch02")
out_dir.mkdir(parents=True, exist_ok=True)

add_compiled = triton.compile(
    ASTSource(scalar_add, {"X": "*i32", "Y": "*i32"}, constexprs={"DELTA": 7}),
    target=target,
)
assert add_compiled.asm["elf"].startswith(b"\x7fELF"), "expected real ELF binary"
(out_dir / "add7.elf").write_bytes(add_compiled.asm["elf"])
print(f"PASS: wrote add7.elf via static entry.c ({len(add_compiled.asm['elf'])} bytes)")

sum_compiled = triton.compile(
    ASTSource(scalar_sum_positive, {"X": "*i32", "Y": "*i32", "N": "i32"}),
    target=target,
)
assert sum_compiled.asm["elf"].startswith(b"\x7fELF"), "expected real ELF binary"
(out_dir / "sum_positive.elf").write_bytes(sum_compiled.asm["elf"])
print(f"PASS: wrote sum_positive.elf via entry_codegen.py ({len(sum_compiled.asm['elf'])} bytes)")
```

运行验证并检查 ELF 结构与符号表：

```bash
sdk="${LLVM_SYSPATH:-${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install}"

TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/build_elf.py

# 确认 2.1~2.4 全部旧脚本在接入真实 make_elf() 后依然全部通过！
bash third_party/coral/unittest/L02/2-4.sh

# 1. 检查 ELF 头（ELF32 / RISC-V / EXEC / Entry=0x0）与 PT_LOAD 段地址权限
"$sdk/bin/llvm-readelf" -h -l /tmp/coral-ch02/add7.elf
# 2. 检查符号表（确认 _start 在 0x0，且 coral_kernel 与 scalar_add 指向同一地址）
"$sdk/bin/llvm-nm" -n /tmp/coral-ch02/add7.elf
# 3. 反汇编核对启动指令、fence rw,rw 与 addi 7
"$sdk/bin/llvm-objdump" -d /tmp/coral-ch02/add7.elf
```

### 通过标准

- `llvm-readelf -h` 显示 `ELF32`、小端、`RISC-V`、`EXEC`，入口地址 `0x0`。
- `llvm-readelf -l` 显示 `R E` 代码段位于 `[0x00000000, 0x00002000)`，无动态段。
- `llvm-nm -n` 显示 `_start` 在 `00000000`，`coral_kernel` 与 `scalar_add` 地址完全相同，且 `llvm-nm -u` 为空（零未定义符号）。
- `2-1.sh` ~ `2-4.sh` 全部无报错回归通过。

下一节直接把生成的 LLVM IR / ELF 放到仿真器里跑通并核对真实内存读回：[2.6 单核标量执行验证闭环](06-single-core-execution.md)。
