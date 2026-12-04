"""Lower a verified contiguous reshape/transpose/reshape TTIR dataflow to MLIR."""
from math import prod
import re

from triton._C.libtriton import ir


def lower_transpose(path, *, buffer_form=False):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    if not module.verify():
        raise ValueError("invalid TTIR")
    name = module.get_entry_func_name()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or module.get_function_signature(
            module.get_function(name)) != ["*i32", "*i32"]:
        raise ValueError("expected two i32 buffers")
    others, stores = {}, []
    tags = {"tt.make_range", "tt.splat", "tt.addptr", "tt.load", "tt.reshape", "tt.trans"}

    def visit(op):
        tag = op.get_name()
        if tag in tags and op.get_num_results() == 1:
            others[op.get_result(0).id()] = op
        elif tag == "tt.store":
            stores.append(op)
        elif tag not in {"tt.func", "tt.return", "builtin.module"}:
            raise ValueError(f"unsupported transpose path: {tag}")

    module.walk(visit)
    if len(stores) != 1 or stores[0].get_num_operands() != 2:
        raise ValueError("expected one unmasked store")
    store = stores[0]
    block = store.get_block()

    def producer(value, tag, operands):
        op = others.pop(value.id(), None)
        if op is None or op.get_name() != tag or op.get_num_operands() != operands:
            raise ValueError(f"expected {tag} on transpose path")
        return op

    flat = producer(store.get_operand(1), "tt.reshape", 1)
    transposed = producer(flat.get_operand(0), "tt.trans", 1)
    matrix = producer(transposed.get_operand(0), "tt.reshape", 1)
    load = producer(matrix.get_operand(0), "tt.load", 1)
    dst_shape = transposed.get_result(0).get_shape()
    src_shape = matrix.get_result(0).get_shape()
    if (not src_shape or len(src_shape) != 2 or src_shape[0] == src_shape[1]
            or dst_shape != src_shape[::-1]):
        # With unequal extents, the result shape uniquely identifies [1, 0].
        # Square matrices require directly reading the order attribute.
        raise ValueError("expected a rectangular axis swap")
    count = prod(src_shape)
    if load.get_result(0).get_shape() != [count] or flat.get_result(0).get_shape() != [count]:
        raise ValueError("invalid flatten shape")

    range_value = None
    for index, ptr in enumerate((load.get_operand(0), store.get_operand(0))):
        address = producer(ptr, "tt.addptr", 2)
        base = producer(address.get_operand(0), "tt.splat", 1)
        if base.get_operand(0).id() != block.get_argument(index).id():
            raise ValueError("unexpected buffer in contiguous transpose")
        index_value = address.get_operand(1)
        if range_value is None:
            range_op = producer(index_value, "tt.make_range", 0)
            if range_op.get_int_attr("start") != 0 or range_op.get_int_attr("end") != count:
                raise ValueError("expected a full contiguous range")
            range_value = index_value.id()
        elif index_value.id() != range_value:
            raise ValueError("input and output must use the same contiguous range")
    if others:
        raise ValueError("unused TTIR on reference transpose path")

    rows, cols = src_shape
    if buffer_form:
        return f"""func.func @{name}(%src: memref<{count}xi32>, %out: memref<{count}xi32>) {{
  %matrix = memref.expand_shape %src [[0, 1]] output_shape [{rows}, {cols}]
      : memref<{count}xi32> into memref<{rows}x{cols}xi32>
  %target = memref.expand_shape %out [[0, 1]] output_shape [{cols}, {rows}]
      : memref<{count}xi32> into memref<{cols}x{rows}xi32>
  linalg.transpose ins(%matrix : memref<{rows}x{cols}xi32>)
      outs(%target : memref<{cols}x{rows}xi32>) permutation = [1, 0]
  return
}}
""", count
    return f"""func.func @{name}(%src: tensor<{count}xi32>, %out: tensor<{cols}x{rows}xi32>)
    -> tensor<{count}xi32> {{
  %matrix = tensor.expand_shape %src [[0, 1]] output_shape [{rows}, {cols}]
      : tensor<{count}xi32> into tensor<{rows}x{cols}xi32>
  %transposed = linalg.transpose ins(%matrix : tensor<{rows}x{cols}xi32>)
      outs(%out : tensor<{cols}x{rows}xi32>) permutation = [1, 0]
  %flat = tensor.collapse_shape %transposed [[0, 1]]
      : tensor<{cols}x{rows}xi32> into tensor<{count}xi32>
  return %flat : tensor<{count}xi32>
}}
"""
