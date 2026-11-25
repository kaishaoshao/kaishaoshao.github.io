import re

from abi import FRAME_SIZE
from runtime_abi import select_abi


def emit_entry(symbol, kinds, version):
    version = select_abi(kinds, version)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("invalid Coral kernel symbol")
    frame = "NcKernelArgs" if version == 2 else "NcKernelArgsV3"
    arguments = []
    types = []
    np = ns = 0
    for kind in kinds:
        if kind == "*i32":
            types.append("int32_t *")
            arguments.append(f"(int32_t *)(uintptr_t)args->bindings[{np}]")
            np += 1
        else:
            types.append("uint32_t")
            arguments.append(f"args->scalars[{ns}]")
            ns += 1
    types.append(f"const {frame} *")
    arguments.append("args")
    expected_counts = (f"\n  if (args->binding_count != {np}u || args->scalar_count != {ns}u)"
                       "\n    return;" if version == 3 else "")
    bindings_offset, scalars_offset, done_offset = ((36, 48, 64) if version == 2
                                                     else (48, 80, 44))
    return f'''#include <stdint.h>
#include <stddef.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "RV32 required");
_Static_assert(sizeof({frame}) == {FRAME_SIZE[version]}, "unexpected frame size");
_Static_assert(offsetof({frame}, program_id) == 8, "unexpected program_id");
_Static_assert(offsetof({frame}, grid) == 20, "unexpected grid");
_Static_assert(offsetof({frame}, bindings) == {bindings_offset}, "unexpected bindings");
_Static_assert(offsetof({frame}, scalars) == {scalars_offset}, "unexpected scalars");
_Static_assert(offsetof({frame}, done) == {done_offset}, "unexpected done");

extern void {symbol}({", ".join(types)});

void kernel_entry(const void *input) {{
  const {frame} *args = input;
  if (args->abi != {version}u || args->size != sizeof(*args))
    return;{expected_counts}
  {symbol}({", ".join(arguments)});
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}}
'''
