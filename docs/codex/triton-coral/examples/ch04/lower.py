"""Bounded reference lowering from real TTIR operations to RV32-compatible C."""
from dataclasses import dataclass
import re

from runtime_abi import select_abi

SIGNED_LESS_THAN = 2  # arith.cmpi's slt predicate in the pinned MLIR.


@dataclass(frozen=True)
class Value:
    name: str
    lanes: int | None

    def at(self, index="lane"):
        return self.name if self.lanes is None else f"{self.name}[{index}]"


def lower_kernel(module, requested_abi):
    """Lower rank-0/rank-1 integer operations in one block, or reject the IR."""
    name = module.get_entry_func_name()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("expected a named public kernel")
    kinds = module.get_function_signature(module.get_function(name))
    if any(kind not in ("i32", "*i32") for kind in kinds):
        raise ValueError("reference accepts only global i32 pointers and i32 values")
    version = select_abi(kinds, requested_abi)
    ops = []
    module.walk(lambda op: ops.append(op) if op.get_name() != "builtin.module" else None)
    functions = [op for op in ops if op.get_name() == "tt.func"]
    if len(functions) != 1:
        raise ValueError("expected exactly one function")
    body = [op for op in ops if op.get_name() != "tt.func"]
    entry = body[0].get_block()
    if (entry.get_num_arguments() != len(kinds) or body[-1].get_name() != "tt.return"
            or any(op.get_num_regions() or op.get_block().id() != entry.id() for op in body)):
        raise ValueError("reference accepts only straight-line TTIR")

    values = {}
    parameters = []
    lines = ['#include <stdint.h>', '#include "task_abi.h"']
    declarations = []
    for i, kind in enumerate(kinds):
        arg = entry.get_argument(i)
        actual = str(arg.get_type())
        if actual != ("!tt.ptr<i32>" if kind == "*i32" else "i32"):
            raise ValueError(f"unsupported TTIR type {actual}")
        param = f"a{i}"
        parameters.append(f"{'int32_t *' if kind == '*i32' else 'uint32_t '}{param}")
        if kind == "*i32":
            declarations.append(f"  uintptr_t base{i} = (uintptr_t){param};")
            param = f"base{i}"
        values[arg.id()] = Value(param, None)
    frame = "NcKernelArgs" if version == 2 else "NcKernelArgsV3"
    parameters.append(f"const {frame} *ctx")
    lines += [f"void {name}({', '.join(parameters)}) {{", *declarations]

    def emit(value, statement):
        if value.lanes is None:
            lines.append(f"  {statement}")
        else:
            lines.append(f"  for (unsigned lane = 0; lane < {value.lanes}u; ++lane) {{")
            lines.append(f"    {statement}")
            lines.append("  }")

    for serial, op in enumerate(body):
        tag = op.get_name()
        operands = [values[op.get_operand(i).id()] for i in range(op.get_num_operands())]
        args = [arg.at() for arg in operands]
        if tag in ("tt.load", "tt.store") and (
                op.get_bool_attr("isVolatile") or op.get_bool_attr("ignore_cta")
                or any(op.get_int_attr(attr) not in (None, 0) for attr in ("cache", "evict"))):
            raise ValueError("unsupported reference memory attributes")
        if tag == "tt.return" and not args:
            continue
        if tag == "tt.store" and len(args) in (2, 3):
            statement = f"*(uint32_t *)(uintptr_t){args[0]} = {args[1]};"
            if len(args) == 3:
                statement = f"if ({args[2]}) {{ {statement} }}"
            emit(operands[0], statement)
            continue
        if op.get_num_results() != 1:
            raise ValueError(f"unsupported TTIR operation {tag}")
        result = op.get_result(0)
        shape = result.get_shape()
        typ = str(result.get_type())
        if shape is not None and (len(shape) != 1 or not 0 < shape[0] <= 64):
            raise ValueError(f"unsupported reference shape {typ}")
        if not re.fullmatch(r"(?:tensor<\d+x)?(?:!tt\.ptr<i32>|i32|i1)>?", typ):
            raise ValueError(f"unsupported reference type {typ}")
        var = Value(f"v{serial}", shape[0] if shape is not None else None)
        suffix = f"[{var.lanes}]" if var.lanes is not None else ""
        lines.append(f"  {'uintptr_t' if '!tt.ptr' in typ else 'uint32_t'} {var.name}{suffix};")
        if tag == "arith.constant" and (constant := op.get_constant_value()) is not None:
            expression = f"0x{constant & 0xffffffff:x}u"
        elif tag == "tt.get_program_id" and op.get_int_attr("axis") in (0, 1, 2):
            expression = f"ctx->program_id[{op.get_int_attr('axis')}]"
        elif tag == "tt.make_range":
            start, end = op.get_int_attr("start"), op.get_int_attr("end")
            if start is None or end is None or end - start != var.lanes:
                raise ValueError("invalid TTIR range")
            expression = f"((uint32_t)({start}) + lane)"
        elif tag == "tt.splat":
            expression = args[0]
        elif tag in ("arith.addi", "arith.subi", "arith.muli") and (typ == "i32" or typ.endswith("xi32>")):
            operator = {"arith.addi": "+", "arith.subi": "-", "arith.muli": "*"}[tag]
            expression = f"{args[0]} {operator} {args[1]}"
        elif tag == "arith.cmpi" and op.get_int_attr("predicate") == SIGNED_LESS_THAN:
            expression = f"(int32_t){args[0]} < (int32_t){args[1]}"
        elif tag == "tt.addptr":
            # Keep masked-off addresses as integer bits until the guarded access.
            expression = f"{args[0]} + (uintptr_t){args[1]} * 4u"
        elif tag == "tt.load" and len(args) in (1, 3):
            loaded = f"*(const uint32_t *)(uintptr_t){args[0]}"
            expression = loaded if len(args) == 1 else f"{args[1]} ? {loaded} : {args[2]}"
        else:
            raise ValueError(f"unsupported TTIR operation {tag}")
        # Materialize each tensor operation before processing the next op. This
        # preserves whole-block loads before the store, even when buffers alias.
        emit(var, f"{var.at()} = {expression};")
        values[result.id()] = var
    return name, kinds, version, "\n".join(lines + ["}"]) + "\n"
