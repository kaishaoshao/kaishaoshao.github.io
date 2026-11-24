# 3.0 节：在 core0 接通运行时参数与逻辑坐标

## 1. 这节课做什么

`S2-00` 将 [2.4 的固定二指针入口](../ch02-scalar-single-core/04-runtime-wrapper.md) 扩展到 `block_add(X, Y, N, DELTA, BLOCK)`。先把运行时的 `X/Y/N` 按顺序传给设备函数，再多传一个指向 v2 帧的内部参数，供 `tl.program_id` 和 `tl.num_programs` lowering 使用。三指针 `vector_add` 和单输出指针的网格样例使用同一个生成器。

| 改动位置 | 这一课的交付 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 放宽 `FuncLowering` 的双指针限制。转换 public void 函数后追加 context 参数，按轴从帧读取逻辑坐标。 |
| `third_party/coral/backend/compiler.py` | 在 `make_llir()` 记录转换前的运行时参数类型与顺序，在 `make_elf()` 生成对应入口。 |
| `third_party/coral/backend/runtime/` | 复用 `start.S`、`task_abi.h` 和 `link.ld`。本节在隔离目录验证生成的 C 入口。控制核的连续启动见 [3.3](03-sequential-multi-program.md)。 |

## 2. 生成和 LLVM 签名一致的入口

`constexpr` 在生成 TTIR 时已特化。取实际 `tt.func` 的参数类型，或在 AOT 驱动构造 `ASTSource` 时按 kernel 的形参索引保留参数类型，去掉 `constexpr`，并与 TTIR 的函数签名核对。参数类型序列要和 kernel 符号一起传给 `make_elf()`。实际绑定按序消费两套槽位，不能先调用所有指针，再调用所有标量。

先按 [第一次运行](../../plan.md#第一次运行) 设置环境。在同一个 shell 准备后续三节复用的目录。

```bash
export TRITON_BACKENDS_IN_TREE=1 TRITON_DEFAULT_BACKEND=coral
s2="$CORAL_TEST_OUT/ch03"
mkdir -p "$s2"
```

把下面的 Python 源码存为 `"$s2/v2_entry.py"`。接到正式后端时，可以在 `make_elf()` 的临时目录写生成的 `entry.c`，沿用 2.5 的编译与静态链接命令。

```python
import re


def emit_v2_entry(symbol, kinds):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("invalid Coral kernel symbol")
    types = []
    operands = []
    binding = scalar = 0
    for kind in kinds:
        if kind == "*i32" and binding < 3:
            types.append("int32_t *")
            operands.append(f"(int32_t *)(uintptr_t)args->bindings[{binding}]")
            binding += 1
        elif kind == "i32" and scalar < 4:
            types.append("uint32_t")
            operands.append(f"args->scalars[{scalar}]")
            scalar += 1
        else:
            raise ValueError("unsupported v2 argument type or too many slots")
    types.append("const NcKernelArgs *")
    operands.append("args")

    return f'''#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "expected RV32");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected v2 frame");
_Static_assert(offsetof(NcKernelArgs, program_id) == 8, "unexpected program_id");
_Static_assert(offsetof(NcKernelArgs, grid) == 20, "unexpected grid");

extern void {symbol}({", ".join(types)});

void kernel_entry(const NcKernelArgs *args) {{
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;
  {symbol}({", ".join(operands)});
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}}
'''
```

`uint32_t` 形参把 v2 槽中的 32 位原样送进 LLVM `i32`；比较按 TTIR 的谓词决定有符号或无符号。`args` 是设备本地帧指针，由 `_start` 传给 `kernel_entry()`，不占 `bindings[]` 或 `scalars[]`。对于 `vector_add`，调用顺序是 `X, Y, Z, N, args`。若形参是 `X, i32, Y`，生成器会按 `bindings[0], scalars[0], bindings[1]` 交错传参。编译缓存要随 ABI、入口生成逻辑和影响代码的特化信息变化。

## 3. 在 pass 中接逻辑坐标

在 `FuncLowering` 中检查输入全是全局 `*i32` 或 `i32`，分别检查 3/4 槽位上限。调用 2.1 的 `convertFuncOpToLLVMFuncOp()` 后、擦除原函数前，追加隐藏的 LLVM 指针参数。`insertArgument()` 同步修改函数类型和入口块，后续坐标 pattern 可读取入口块的最后一个参数。

```cpp
    auto contextType = LLVM::LLVMPointerType::get(rewriter.getContext());
    if (failed(function->insertArgument(function->getNumArguments(),
                                        contextType, DictionaryAttr{}, op.getLoc())))
      return failure();
```

把 `tt.get_program_id axis` 映射到 `program_id[axis]`，把 `tt.get_num_programs axis` 映射到 `grid[axis]`。从实际 op 的轴枚举取 `0/1/2`，从父 `llvm.func` 的 context 参数生成普通 i32 GEP 和 load。排在 `llvm.func` 尚未生成前的匹配可交由 conversion 重试或先显式形成带 context 的函数，再改写函数体。轴错误应由 verifier 或转换诊断。下例是 `tl.program_id(0)` 的预期 IR，`2` 是字偏移，乘 4 后对应第 8 字节。`tl.num_programs(0)` 的字偏移为 `5`。 [v2 字段表](../ch01-skeleton/02-abi-contract.md#3-顺着一次启动读代码)

```mlir
%pid_ptr = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i32
%pid = llvm.load %pid_ptr {alignment = 4 : i64} : !llvm.ptr -> i32
```

## 4. 检查帧、符号与源码 TTIR

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.abi-grid-tail --case S2.vector-add --output "$s2/front"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S2 --case S2.abi-grid-tail --emit-only --output "$s2/request"

chip="$CORAL_REPO/../coralnpu"
PYTHONPATH="$s2:$CORAL_TUTORIAL" "$CORAL_PYTHON" - "$s2" <<'PY'
import struct
import sys
from pathlib import Path

from abi import pack_frame
from v2_entry import emit_v2_entry

out = Path(sys.argv[1])
(out / "vector-entry.c").write_text(emit_v2_entry("vector_add", ["*i32"] * 3 + ["i32"]))
(out / "other-entry.c").write_text(emit_v2_entry("masked_other", ["*i32", "*i32", "i32"]))
for pid in (0, 1):
    frame = pack_frame(2, [0x20000000, 0x20000404], [17],
                       program_id=[pid, 0, 0], grid=[2, 1, 1], core_id=0, done=0x20000c00)
    assert struct.unpack("<17I", frame) == (
        2, 68, pid, 0, 0, 2, 1, 1, 0, 0x20000000, 0x20000404, 0, 17, 0, 0, 0, 0x20000c00)
    (out / f"tail-frame-{pid}.bin").write_bytes(frame)
PY

"$CORAL_LLVM_BUILD/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -ffreestanding -O2 -I"$chip/experiments/multicore/device" \
  -c "$s2/vector-entry.c" -o "$s2/vector-entry.o"
"$CORAL_LLVM_BUILD/bin/llvm-objdump" -dr "$s2/vector-entry.o"
```

查看 `S2.abi-grid-tail.0.ttir`，确认 `N` 在函数签名中，`BLOCK=16` 和 `DELTA=1` 是常量。两个帧仅改变 x 轴逻辑坐标，物理核都是 core0。ch02 的 kernel 若也加了隐藏参数，仍用该生成器给它加上 context 实参，避免按旧签名调用。反汇编中应看到从帧偏移 `36/40/44` 载入三个 binding，偏移 `48` 载入 `N`，再调用 `vector_add`。这一步验证 TTIR、ABI 帧字节和 RV32 入口对象。继续 [3.1 block lowering](01-vector-add-loop.md) 后再接成完整 ELF。
