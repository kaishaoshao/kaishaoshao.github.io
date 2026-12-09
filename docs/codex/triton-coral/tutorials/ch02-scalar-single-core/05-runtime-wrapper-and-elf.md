# 2.5 节：裸机入口包装、ABI v2 绑定与静态 RV32 ELF

## 1. 这节课做什么

2.1–2.4 节导出的 `.ll` 文件还只是孤立的函数（没有栈指针初始化、没有读取 ABI 参数帧、没有停核指令）。本节把裸机运行所需的底层文件放进 `third_party/coral/backend/runtime/`，编写统一的动态入口生成器 `third_party/coral/backend/entry_codegen.py`，并替换你已有 `third_party/coral/backend/compiler.py` 里的占位 `make_elf()`，让 `triton.compile()` 直接产出静态 RV32 ELF：

```text
start.S (_start: 设栈 + 开启 FP + 传帧地址 a0 -> 调 kernel_entry -> mpause / wfi)
  │
  ▼
entry.c (由 backend/entry_codegen.py 按函数签名动态生成，校验 ABI v2 帧并直接调用 <name>)
  │
  ▼
kernel.o (Triton 生成的标量函数，如 scalar_copy / scalar_add / scalar_sum_positive)
  │
  ▼  ld.lld -static --no-relax -T link.ld
kernel.elf (ITCM 0x00000000 RX + DTCM DATA 0x00010100 RW)
```

### 工程选型：为什么统一用 `entry_codegen.py`（以及业界标准做法）

裸机 NPU 没有 GPU 驱动那样的硬件 kernarg 启动器（NVIDIA/AMD 后端在设备端直接以 `ptx_kernel`/`amdgpu_kernel` 导出入口，动态 C 胶水只生成在宿主机侧 `driver.py` launcher 中），设备端 ELF 必须暴露固定入口 `_start -> kernel_entry(const NcKernelArgs *args)`。常见的三种设备端包装做法对比如下：

| 方案 | 特点与定位 | 是否采用 |
| --- | --- | --- |
| **静态手写 `entry.c` + `--defsym`** | 只能硬编码单一签名（如两指针 `*i32`），且链接期 `--defsym` 绕过 C 类型检查，遇到 2.4 多参数/FP32 或 3.0 `context` 立刻失效。 | 不采用（避免维护废弃分支） |
| **动态 C 入口生成（`entry_codegen.py`）** | **当前多数 CPU / 裸机 NPU Triton 后端的主流实用标准**：一套代码覆盖 2.1–8.x 所有签名、数据类型、MemRef 描述符与 ABI v2/v3/v4；直接 `#include "task_abi.h"` 配合 `_Static_assert` 锁死布局，可读好调。 | **第 2–8 章统一采用** |
| **IR 级入口包装（`CoralKernelEntryPass`）** | **成熟 AOT / NPU 编译器的终极标准**：在 MLIR/LLVM IR 层直接生成 `@kernel_entry` 并将原 kernel 标为 `internal` 以便内联，省掉额外 `clang` 调用与调用栈帧（节省 8 KiB ITCM）。 | **进阶优化**：待第 8 章 ABI v2/v3/v4 全部定型后，在 [8.6 节](../ch08-single-core-coverage/06-single-core-optimizations.md#8-优化七零-entryc-的-ir-级裸机入口包装与内联coralkernelentrypasscpp) 落地 `CoralKernelEntryPass`（也可先用 `-flto=thin` 过渡） |

> **一条直线演进，零返工**：本节 `make_elf()` 统一调用 `emit_entry(name, kinds, version=2, with_context=False)`；到了 [3.0 节](../ch03-block-mask/00-abi-v2-program-context.md) 只需把 `with_context=False` 改成 `with_context=True`（改 1 行），第 4/8 章只需平滑扩展到 ABI v3/v4。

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
   *    并将浮点控制状态寄存器 fcsr（CSR 地址 0x003）清零（默认舍入模式 RNE，清除异常标志）。
   *    使用通用 Zicsr 指令 csrw 0x003, zero（与 fscsr zero 机器码完全相同 0x00301073），
   *    兼容后续开启 RVV / Zvt 特征标志的组合编译。 */
  li t0, 0x6000
  csrs mstatus, t0
  csrw 0x003, zero

  /* 4. 跳转到 C 语言入口包装函数。 */
  call kernel_entry

  /* 5. Coral 单核 RTL（core_mini_axi / coral-rvv-sim）通过自定义停核指令 mpause
   *    (0x08000073) 正常停机；紧随其后的 wfi / j 1b 作为多核控制面（WFI 判停）兜底。 */
  .word 0x08000073
1:
  wfi
  j 1b
.size _start, .-_start
```

### B. 动态多类型入口生成器：`third_party/coral/backend/entry_codegen.py`

`emit_entry()` 在宿主编译时运行，返回一段 C 源码。后面的 `make_elf()` 把源码保存为 `entry.c`，用 Clang 编译后与 Triton kernel 链接。Coral 启动时，`_start` 把 ABI 参数帧地址传给 `kernel_entry()`，入口从帧里取参数并调用 kernel。

先看两个指针的例子。`emit_entry("scalar_add", ["*i32", "*i32"])` 会生成下面的主体，完整输出的开头另有头文件及布局检查。

```c
extern void scalar_add(int32_t *, int32_t *);

void kernel_entry(const NcKernelArgs *args) {
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;

  int32_t *x = (int32_t *)(uintptr_t)args->bindings[0];
  int32_t *y = (int32_t *)(uintptr_t)args->bindings[1];
  scalar_add(x, y);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
```

`bindings[0]`、`bindings[1]` 保存的是两个设备地址。指针转换把地址交给 kernel，读写数据由 kernel 执行。`done` 也保存设备地址。最后一行把 1 写到那个地址，`fence` 将 kernel 的访存与完成标记的发布排序。

读完整生成器时，先看循环如何得到两张列表。`parameter_types` 生成 C 声明，`arguments` 生成实际调用。TTIR 中 `*f32` 和 Triton 源签名中的 `*fp32` 映射到同一个 C 类型。

#### B.1 保存 C 模板 `third_party/coral/backend/runtime/entry.c.in`

模板保留普通 C 的花括号。前缀为 `$` 的四个名字由 Python 填入。需要 FP32 位还原时，`$needs_f32_helper` 为 1，Clang 会编译这个辅助函数。 [C 模板源码](../../examples/ch02/entry.c.in)

```c
#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "RV32 required");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected v2 frame size");
_Static_assert(offsetof(NcKernelArgs, program_id) == 8, "unexpected program_id offset");
_Static_assert(offsetof(NcKernelArgs, grid) == 20, "unexpected grid offset");
_Static_assert(offsetof(NcKernelArgs, bindings) == 36, "unexpected bindings offset");
_Static_assert(offsetof(NcKernelArgs, scalars) == 48, "unexpected scalars offset");
_Static_assert(offsetof(NcKernelArgs, done) == 64, "unexpected done offset");

#if $needs_f32_helper
static inline float coral_bits_to_f32(uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}
#endif

extern void $symbol($parameter_list);

void kernel_entry(const NcKernelArgs *args) {
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;

  $symbol($argument_list);

  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}
```

#### B.2 保存参数绑定器 `third_party/coral/backend/entry_codegen.py`

```python
from pathlib import Path
import re
from string import Template

_ENTRY_TEMPLATE = Path(__file__).with_name("runtime") / "entry.c.in"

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

    - 2.5 节调用时传 with_context=False（与 2.1–2.4 标量函数签名一致）；
    - 3.0 节接通 program_id 后传 with_context=True，在末尾追加 const NcKernelArgs *args。
    """
    if version != 2:
        raise ValueError("Chapter 2/3 supports ABI v2; extend to v3 in Chapter 4 (4.2)")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError(f"invalid Coral kernel symbol: {symbol!r}")

    parameter_types = []
    arguments = []
    binding_idx = 0
    scalar_idx = 0
    needs_f32_helper = False

    # 按 Triton 源码形参顺序逐个消费 bindings[] 或 scalars[] 槽位。
    for kind in kinds:
        if kind in _PTR_C_TYPES:
            if binding_idx >= V2_MAX_BINDINGS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 3 pointer bindings")
            ctype = _PTR_C_TYPES[kind]
            parameter_types.append(ctype)
            arguments.append(f"({ctype})(uintptr_t)args->bindings[{binding_idx}]")
            binding_idx += 1
        elif kind in _INT_SCALARS:
            if scalar_idx >= V2_MAX_SCALARS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 4 scalar slots")
            parameter_types.append("uint32_t")
            arguments.append(f"args->scalars[{scalar_idx}]")
            scalar_idx += 1
        elif kind in _F32_SCALARS:
            if scalar_idx >= V2_MAX_SCALARS:
                raise ValueError("NC_ABI_CAPACITY: v2 allows at most 4 scalar slots")
            # ILP32 软浮点 ABI 下 float 与 uint32_t 按相同 32 位位模式传递，
            # 用 __builtin_memcpy 做类型安全位还原，避免严格别名 UB。
            needs_f32_helper = True
            parameter_types.append("float")
            arguments.append(f"coral_bits_to_f32(args->scalars[{scalar_idx}])")
            scalar_idx += 1
        else:
            raise ValueError(f"unsupported v2 runtime argument kind: {kind!r}")

    # 3.0 节打开 with_context=True 后，把整个 ABI 帧指针作为最后一个隐藏参数传给 kernel。
    if with_context:
        parameter_types.append("const NcKernelArgs *")
        arguments.append("args")

    template = Template(_ENTRY_TEMPLATE.read_text(encoding="utf-8"))
    return template.substitute(
        symbol=symbol,
        parameter_list=", ".join(parameter_types) or "void",
        argument_list=", ".join(arguments),
        needs_f32_helper=int(needs_f32_helper),
    )
```

混合参数时，两套槽位各自计数，C 调用仍按原始顺序组装。以 `mix(X, scale, Y, N)` 的 TTIR 签名 `["*f32", "f32", "*f32", "i32"]` 为例：

| 形参 | 从哪里取值 | 转成什么 |
| --- | --- | --- |
| `X` | `bindings[0]` | `float *` |
| `scale` | `scalars[0]` | 用位还原得到 `float` |
| `Y` | `bindings[1]` | `float *` |
| `N` | `scalars[1]` | 传递 32 位槽值 |

`scalars[0]` 若是 `0x3f800000`，`coral_bits_to_f32()` 按 FP32 位模式读出 `1.0f`。`(float)bits` 会进行整数到浮点的数值转换。第 3.0 节的 `with_context=True` 再把 `args` 追加到调用末尾，让 kernel 能读同一个帧中的 Grid 坐标。

Python 用 `Template.substitute()` 填入模板的四个位置，生成的 `entry.c` 与手写 C 采用同样的排版。`_Static_assert` 对照 ABI v2 的固定偏移检查 C 头文件。宿主 Python 序列化的字节在 [1.2 ABI 测试](../ch01-skeleton/02-abi-contract.md#4-测试与验证代码) 核对。

### C. 静态链接脚本：`third_party/coral/backend/runtime/link.ld`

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
    *(.bss .bss.* .sbss .sbss.* COMMON)
    . = ALIGN(4);
  } > DATA :data

  /* 裸机不需要异常展开表、RISC-V 属性节和注释节，丢弃以减小 ELF 体积。 */
  /DISCARD/ : { *(.eh_frame*) *(.riscv.attributes) *(.comment) }
}
```

## 3. 完整合并版 `third_party/coral/backend/compiler.py`（代入你 1.3–2.3 的已有代码）

下面这份文件**直接兼容你 1.3–2.3 已实现的 `CoralBackend`（保留 `CoralOptions`、`supports_target`、`add_stages` 等全部接口）**，并做了三项关键工程对齐：
1. **SDK 路径兼容**：`_sdk_tool()` 按 `CORAL_LLVM_ROOT` → `LLVM_SYSPATH` → `../coralnpu-compiler/out/llvm-zvt/install` 顺序查找 `clang` / `ld.lld`，你 2.1–2.4 的旧测试脚本（没设 `CORAL_LLVM_ROOT`、只设了 `LLVM_SYSPATH` 或默认相对路径）不需要改任何环境变量就能继续通过！
2. **统一 `entry_codegen.py` 单一路线**：`make_elf()` 不区分两指针或多参数，所有内核统一走 `emit_entry(name, kinds, version=2, with_context=False)`，无 `--defsym` 特殊分支。
3. **`metadata["coral_arg_kinds"]` 一步命名到位**：从 2.5 起就叫 `coral_arg_kinds`（与第 3/4 章完全一致），不再在 3.0 改名。

```python
###-----------------------------------------------------------------------------
## Triton 编译器核心（2.5 完整合并版：沿用 1.3–2.3 骨架 + 统一 ABI v2 ELF 生成）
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

      # 3. 统一由 entry_codegen.py 按真实形参签名生成 ABI v2 C 入口 -> entry.o。
      #    3.0 节只需把下面的 with_context=False 改成 with_context=True。
      entry_src = work / "entry.c"
      entry_src.write_text(
          emit_entry(name, kinds, version=2, with_context=False),
          encoding="utf-8",
      )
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

## 4. 验证生成的静态 RV32 ELF（覆盖两指针与多类型/控制流内核）

把下面存为 `third_party/coral/unittest/L02/build_elf.py`：

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


# 用例 1：两指针 *i32 -> entry_codegen.py 自动生成 scalar_add(int32_t *, int32_t *) 入口
@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    tl.store(Y, tl.load(X) + DELTA)


# 用例 2：三参数多类型 + scf 循环/分支 -> entry_codegen.py 自动生成 scalar_sum_positive(..., uint32_t) 入口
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
print(f"PASS: wrote add7.elf ({len(add_compiled.asm['elf'])} bytes)")

sum_compiled = triton.compile(
    ASTSource(scalar_sum_positive, {"X": "*i32", "Y": "*i32", "N": "i32"}),
    target=target,
)
assert sum_compiled.asm["elf"].startswith(b"\x7fELF"), "expected real ELF binary"
(out_dir / "sum_positive.elf").write_bytes(sum_compiled.asm["elf"])
print(f"PASS: wrote sum_positive.elf ({len(sum_compiled.asm['elf'])} bytes)")
```

运行验证并检查 ELF 结构与符号表：

```bash
set -euo pipefail
sdk="${LLVM_SYSPATH:-${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install}"

TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/build_elf.py

# 确认 2.1~2.4 全部旧脚本在接入真实 make_elf() 后依然全部通过！
bash third_party/coral/unittest/L02/2-4.sh

# 1. 检查 ELF 头（ELF32 / RISC-V / EXEC / Entry=0x0）与 PT_LOAD 段地址权限
"$sdk/bin/llvm-readelf" -h -l /tmp/coral-ch02/add7.elf
# 2. 检查符号表（确认 _start 在 0x0，kernel_entry 与 scalar_add 均在 .text，无未定义符号）
"$sdk/bin/llvm-nm" -n /tmp/coral-ch02/add7.elf
# 3. 反汇编核对启动指令、fence rw,rw 与 addi 7
"$sdk/bin/llvm-objdump" -d /tmp/coral-ch02/add7.elf
```

### 通过标准

- `llvm-readelf -h` 显示 `ELF32`、小端、`RISC-V`、`EXEC`，入口地址 `0x0`。
- `llvm-readelf -l` 显示 `R E` 代码段位于 `[0x00000000, 0x00002000)`，无动态段。
- `llvm-nm -n` 显示 `_start` 在 `00000000`，`kernel_entry` 与 `scalar_add`（或 `scalar_sum_positive`）均已静态链接进 `.text`，且 `llvm-nm -u` 为空（零未定义符号）。
- `2-1.sh` ~ `2-4.sh` 全部无报错回归通过。

下一节验收 2.5 生成的 ABI v2 ELF：先做静态检查，再用 `coral-rtl-sim` 仿真完整 ELF：[2.6 验收 2.5 的 ABI v2 ELF](06-single-core-execution.md)。
