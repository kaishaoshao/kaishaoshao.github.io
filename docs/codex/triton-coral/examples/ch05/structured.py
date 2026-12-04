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
