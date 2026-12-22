from pathlib import Path
import re
from string import Template

from runtime_abi import select_abi

_ENTRY_TEMPLATE = (
    Path(__file__).with_name("device") / "entry.c.in"
    if (Path(__file__).with_name("device") / "entry.c.in").is_file()
    else Path(__file__).with_name("runtime") / "entry.c.in"
)

# [沿用 2.5] 同时兼容 MLIR get_function_signature() 拼写（*f32）与 Triton ASTSource 拼写（*fp32）。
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
    template = Template(_ENTRY_TEMPLATE.read_text(encoding="utf-8"))
    return template.substitute(
        symbol=symbol,
        parameter_list=", ".join(types) or "void",
        argument_list=", ".join(arguments),
        abi_version=version,
        binding_count=np,
        scalar_count=ns,
        needs_f32_helper=int(needs_f32_helper),
    )
