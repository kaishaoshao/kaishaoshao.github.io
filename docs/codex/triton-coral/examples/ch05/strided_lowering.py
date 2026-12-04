"""Match the strided_bias TTIR dataflow and emit its bounded Linalg specialization."""
from pathlib import Path
import re

from triton._C.libtriton import ir

RUNTIME_SIGNATURE = ("*i32", "*i32", "*i32", "i32", "i32", "i32", "i32")
SIGNED_LT = 2


def lower_strided_bias(path, *, with_shape=False):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    name = module.get_entry_func_name()
    if not module.verify() or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("expected verified TTIR with one public entry")
    func = module.get_function(name)
    if tuple(module.get_function_signature(func)) != RUNTIME_SIGNATURE:
        raise ValueError("expected X, Bias, Y, M, N, SX and SY")

    operations = []
    module.walk(lambda op: operations.append(op))
    functions = [op for op in operations if op.get_name() == "tt.func"]
    body = [op for op in operations if op.get_name() not in ("builtin.module", "tt.func")]
    if len(functions) != 1 or not body or body[-1].get_name() != "tt.return":
        raise ValueError("expected a single straight-line kernel")
    entry = body[-1].get_block()
    args = [entry.get_argument(i) for i in range(len(RUNTIME_SIGNATURE))]
    x, bias, y, m, n, sx, sy = args
    if [str(arg.get_type()) for arg in args] != ["!tt.ptr<i32>"] * 3 + ["i32"] * 4:
        raise ValueError("expected global i32 buffers and i32 scalars")
    if any(op.get_num_regions() or op.get_block().id() != entry.id() for op in body):
        raise ValueError("expected straight-line operations in one block")
    stores = [op for op in body if op.get_name() == "tt.store"]
    if len(stores) != 1 or stores[0].get_num_operands() != 3:
        raise ValueError("expected one masked store")
    producer_by_value = {op.get_result(0).id(): op for op in body if op.get_num_results() == 1}
    used = set()

    def producer(value, kind, count):
        op = producer_by_value.get(value.id())
        if op is None or op.get_name() != kind or op.get_num_operands() != count:
            raise ValueError(f"expected {kind} in strided_bias dataflow")
        used.add(value.id())
        return op

    def same(value, expected):
        if value.id() != expected.id():
            raise ValueError("unexpected SSA operand in strided_bias")

    def unary(value, kind):
        return producer(value, kind, 1).get_operand(0)

    def axis_expand(value, axis):
        op = producer(value, "tt.expand_dims", 1)
        if op.get_int_attr("axis") != axis:
            raise ValueError("unexpected broadcast axis")
        return op.get_operand(0)

    def check_range(value):
        op = producer(value, "tt.make_range", 0)
        end = op.get_int_attr("end")
        if op.get_int_attr("start") != 0 or end is None or not 1 <= end <= 64:
            raise ValueError("expected a bounded zero-based tile")
        return end

    def less_than(value, limit):
        op = producer(value, "arith.cmpi", 2)
        if op.get_int_attr("predicate") != SIGNED_LT:
            raise ValueError("expected the signed rectangular mask")
        same(unary(op.get_operand(1), "tt.splat"), limit)
        return op.get_operand(0)

    def check_memory(op):
        if (op.get_bool_attr("isVolatile") or op.get_bool_attr("ignore_cta")
                or any(op.get_int_attr(name) not in (None, 0) for name in ("cache", "evict"))):
            raise ValueError("unsupported strided memory options")

    store = stores[0]
    check_memory(store)
    valid = store.get_operand(2)
    mask = producer(valid, "arith.andi", 2)
    # Establish shared logical row/column SSA values from the actual store mask.
    rows = axis_expand(less_than(unary(mask.get_operand(0), "tt.broadcast"), m), 1)
    cols = axis_expand(less_than(unary(mask.get_operand(1), "tt.broadcast"), n), 0)
    row_add = producer(rows, "arith.addi", 2)
    bm, bn = check_range(row_add.get_operand(1)), check_range(cols)
    row_base = producer(unary(row_add.get_operand(0), "tt.splat"), "arith.muli", 2)
    if (producer(row_base.get_operand(0), "tt.get_program_id", 0).get_int_attr("axis") != 0
            or producer(row_base.get_operand(1), "arith.constant", 0).get_constant_value() != bm):
        raise ValueError("expected pid.x times the row tile size")
    if valid.get_shape() != [bm, bn]:
        raise ValueError("mask dimensions must match the row and column ranges")

    def check_view(ptr, base, stride):
        # TTIR spells base + row*stride first, then broadcasts the column offset.
        address = producer(ptr, "tt.addptr", 2)
        same(axis_expand(unary(address.get_operand(1), "tt.broadcast"), 0), cols)
        row_ptr = producer(unary(address.get_operand(0), "tt.broadcast"), "tt.addptr", 2)
        same(unary(row_ptr.get_operand(0), "tt.splat"), base)
        offset = producer(row_ptr.get_operand(1), "arith.muli", 2)
        same(axis_expand(offset.get_operand(0), 1), rows)
        same(unary(offset.get_operand(1), "tt.splat"), stride)

    def masked_load(value):
        load = producer(value, "tt.load", 3)
        check_memory(load)
        if producer(load.get_operand(2), "arith.constant", 0).get_constant_value() != 0:
            raise ValueError("expected zero other on the supported load")
        return load

    added = producer(store.get_operand(1), "arith.addi", 2)
    data = masked_load(added.get_operand(0))
    same(data.get_operand(1), valid)
    check_view(data.get_operand(0), x, sx)
    check_view(store.get_operand(0), y, sy)
    bias_load = masked_load(axis_expand(unary(added.get_operand(1), "tt.broadcast"), 0))
    same(less_than(bias_load.get_operand(1), n), cols)
    bias_ptr = producer(bias_load.get_operand(0), "tt.addptr", 2)
    same(unary(bias_ptr.get_operand(0), "tt.splat"), bias)
    same(bias_ptr.get_operand(1), cols)

    for op in body:
        tag = op.get_name()
        if tag in ("tt.store", "tt.return"):
            continue
        if op.get_num_results() == 1 and op.get_result(0).id() in used:
            continue
        if tag == "arith.constant" and str(op.get_result(0).get_type()) == "i32" and op.get_constant_value() == 0:
            continue  # The front end may retain an unused scalar before splatting other.
        raise ValueError(f"unmatched TTIR operation {tag}")

    # Use the lesson's result shape, with sizes obtained from matched TTIR SSA.
    template = Path(__file__).with_name("strided-bias.mlir").read_text()
    source = (template.replace("@strided_bias(", f"@{name}(", 1)
            .replace("%c4 = arith.constant 4", f"%c4 = arith.constant {bm}", 1)
            .replace("%c8 = arith.constant 8", f"%c8 = arith.constant {bn}", 1))
    return (source, (bm, bn)) if with_shape else source
