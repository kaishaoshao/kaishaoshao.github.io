import re

from abi import FRAME_SIZE
from runtime_abi import select_abi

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


def emit_entry(symbol, kinds, version, with_context=True):
    version = select_abi(kinds, version)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("invalid Coral kernel symbol")
    frame = "NcKernelArgs" if version == 2 else "NcKernelArgsV3"
    arguments = []
    types = []
    np = ns = 0
    needs_f32_helper = False
    for kind in kinds:
        if kind in _PTR_C_TYPES:
            ctype = _PTR_C_TYPES[kind]
            types.append(ctype)
            arguments.append(f"({ctype})(uintptr_t)args->bindings[{np}]")
            np += 1
        elif kind in _INT_SCALARS:
            types.append("uint32_t")
            arguments.append(f"args->scalars[{ns}]")
            ns += 1
        elif kind in _F32_SCALARS:
            needs_f32_helper = True
            types.append("float")
            arguments.append(f"coral_bits_to_f32(args->scalars[{ns}])")
            ns += 1
        else:
            raise ValueError(f"NC_UNSUPPORTED_ARG: {kind!r}")
    if with_context:
        types.append(f"const {frame} *")
        arguments.append("args")
    params = ", ".join(types) if types else "void"
    expected_counts = (f"\n  if (args->binding_count != {np}u || args->scalar_count != {ns}u)"
                       "\n    return;" if version == 3 else "")
    bindings_offset, scalars_offset, done_offset = ((36, 48, 64) if version == 2
                                                     else (48, 80, 44))
    helper = (
        "\nstatic inline float coral_bits_to_f32(uint32_t bits) {\n"
        "  float out;\n"
        "  __builtin_memcpy(&out, &bits, sizeof(out));\n"
        "  return out;\n"
        "}\n"
        if needs_f32_helper else ""
    )
    return f"""#include <stdint.h>
#include <stddef.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "RV32 required");
_Static_assert(sizeof({frame}) == {FRAME_SIZE[version]}, "unexpected frame size");
_Static_assert(offsetof({frame}, program_id) == 8, "unexpected program_id");
_Static_assert(offsetof({frame}, grid) == 20, "unexpected grid");
_Static_assert(offsetof({frame}, bindings) == {bindings_offset}, "unexpected bindings");
_Static_assert(offsetof({frame}, scalars) == {scalars_offset}, "unexpected scalars");
_Static_assert(offsetof({frame}, done) == {done_offset}, "unexpected done");
{helper}
extern void {symbol}({params});

void kernel_entry(const void *input) {{
  const {frame} *args = input;
  if (args->abi != {version}u || args->size != sizeof(*args))
    return;{expected_counts}
  {symbol}({", ".join(arguments)});
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}}
"""
