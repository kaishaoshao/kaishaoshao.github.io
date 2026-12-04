"""Match a masked additive SCF recurrence at the TTIR boundary."""
from pathlib import Path
import re

from triton._C.libtriton import ir


def lower_loop_sum(path):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    name = module.get_entry_func_name()
    if not module.verify() or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("expected a verified loop kernel")
    if module.get_function_signature(module.get_function(name)) != ["*i32", "*i32", "i32", "i32", "i32"]:
        raise ValueError("expected X, Y, N, R, STRIDE")
    ops = []
    module.walk(lambda op: ops.append(op))
    by_value = {op.get_result(i).id(): op for op in ops for i in range(op.get_num_results())}
    used = set()

    def expect(condition, reason):
        if not condition:
            raise ValueError(reason)

    def unique(tag):
        selected = [op for op in ops if op.get_name() == tag]
        expect(len(selected) == 1, f"expected exactly one {tag}")
        return selected[0]

    def mark(op):
        used.add(tuple(op.get_result(i).id() for i in range(op.get_num_results())))
        return op

    def producer(value, tag, count):
        op = by_value.get(value.id())
        expect(op is not None and op.get_name() == tag and op.get_num_operands() == count, f"expected {tag}")
        return mark(op)

    def unary(value, tag):
        return producer(value, tag, 1).get_operand(0)

    def same(value, other):
        expect(value.id() == other.id(), "mismatched loop SSA operand")

    def constant(value, expected):
        op = producer(value, "arith.constant", 0)
        expect(op.get_constant_value() == expected, "unexpected recurrence constant")

    def check_memory(op):
        expect(not op.get_bool_attr("isVolatile") and not op.get_bool_attr("ignore_cta")
               and all(op.get_int_attr(key) in (None, 0) for key in ("cache", "evict")),
               "unsupported loop memory options")

    unique("tt.func")
    store = unique("tt.store")
    ret = unique("tt.return")
    loop = mark(unique("scf.for"))
    yld = unique("scf.yield")
    block, body = store.get_block(), yld.get_block()
    expect(ret.get_block().id() == block.id() == loop.get_block().id(), "expected straight-line entry")
    expect(loop.get_num_operands() == 5 and loop.get_num_results() == 2
           and yld.get_num_operands() == 2 and store.get_num_operands() == 3, "unexpected loop signature")
    x, y, n, rounds, stride = (block.get_argument(i) for i in range(5))
    def bound(value):
        op = by_value.get(value.id())
        if op is not None and op.get_name() == "arith.bitcast":
            source = mark(op).get_operand(0)
            expect(str(source.get_type()) == str(value.get_type()) == "i32", "unexpected cast")
            return source
        return value

    constant(bound(loop.get_operand(0)), 0)
    same(bound(loop.get_operand(1)), rounds)
    constant(bound(loop.get_operand(2)), 1)
    constant(loop.get_operand(3), 0)

    init = producer(loop.get_operand(4), "tt.addptr", 2)
    same(unary(init.get_operand(0), "tt.splat"), x)
    cols = init.get_operand(1)
    range_op = producer(cols, "tt.make_range", 0)
    width = range_op.get_int_attr("end")
    expect(range_op.get_int_attr("start") == 0 and width is not None and 1 <= width <= 64,
           "expected a bounded zero-based range")

    def mask(value):
        cmp = producer(value, "arith.cmpi", 2)
        expect(cmp.get_int_attr("predicate") == 2, "expected signed less-than")
        same(cmp.get_operand(0), cols)
        same(unary(cmp.get_operand(1), "tt.splat"), n)

    acc, pointer = body.get_argument(1), body.get_argument(2)
    total = producer(yld.get_operand(0), "arith.addi", 2)
    same(total.get_operand(0), acc)
    load = producer(total.get_operand(1), "tt.load", 3)
    check_memory(load)
    same(load.get_operand(0), pointer)
    mask(load.get_operand(1))
    constant(load.get_operand(2), 0)
    advance = producer(yld.get_operand(1), "tt.addptr", 2)
    same(advance.get_operand(0), pointer)
    same(unary(advance.get_operand(1), "tt.splat"), stride)
    out = producer(store.get_operand(0), "tt.addptr", 2)
    check_memory(store)
    same(unary(out.get_operand(0), "tt.splat"), y)
    same(out.get_operand(1), cols)
    same(store.get_operand(1), loop.get_result(0))
    mask(store.get_operand(2))

    for op in ops:
        tag = op.get_name()
        if tag in {"builtin.module", "tt.func", "tt.return", "tt.store", "scf.yield"}:
            continue
        expect(op.get_num_results() > 0, f"unexpected side effect {tag}")
        values = tuple(op.get_result(i).id() for i in range(op.get_num_results()))
        if values in used:
            continue
        if (str(op.get_result(0).get_type()) == "i32" and
                (tag == "ub.poison" or tag == "arith.constant" and op.get_constant_value() == 0)):
            continue
        raise ValueError(f"unexpected loop operation {tag}")

    source = Path(__file__).with_name("dynamic-control.mlir").read_text()
    source = source.split("func.func @scalar_while", 1)[0]
    return (source.replace("@loop_sum(", f"@{name}(", 1)
            .replace("%eight = arith.constant 8", f"%eight = arith.constant {width}", 1), width)
