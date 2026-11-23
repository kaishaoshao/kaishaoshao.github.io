"""Frontend-only validation using the pinned Triton ASTSource API; no device launch."""

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

from suite import STAGE_ORDER, cases, stage_reached


def make_ttir(item, tutorial_dot_contract=False, frontend_target="coral", *, backend_options=False):
    from triton.backends import backends
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource
    from triton._C.libtriton import ir

    kernels = importlib.import_module("kernels")
    function = getattr(kernels, item["kernel"])
    signature = {}
    for name in function.arg_names:
        if name in item["buffers"]:
            dtype = item["buffers"][name]["dtype"]
            signature[name] = {"i32": "*i32", "i8": "*i8", "f32": "*fp32", "bf16": "*bf16"}[dtype]
        elif name in item["scalars"]:
            signature[name] = "i32"
        else:
            signature[name] = "constexpr"
    # These options describe only language-to-TTIR checks. They do not enable ISA features.
    options = SimpleNamespace(arch="coral-rv32", backend_name="coral", debug=False, num_ctas=1,
                              sanitize_overflow=False, default_dot_input_precision="ieee",
                              allowed_dot_input_precisions=("ieee",), max_num_imprecise_acc_default=0,
                              deprecated_fp8_dot_operand_dtypes=(), supported_fp8_dtypes=())
    context = ir.context()
    ir.load_dialects(context)
    target = GPUTarget("coral", "coral-rv32", 1) if frontend_target == "coral" else GPUTarget("cuda", 80, 32)
    backend_name = "coral" if frontend_target == "coral" else "nvidia"
    backend = backends[backend_name].compiler(target)
    if frontend_target == "cuda" or backend_options:
        options = backend.parse_options({})
    backend.load_dialects(context)
    codegen = backend.get_codegen_implementation(options)
    if tutorial_dot_contract:
        import triton.language as tl

        def minimum_shape(lhs, rhs):
            if lhs.scalar != tl.int8 or rhs.scalar != tl.int8:
                raise ValueError("tutorial dot contract is INT8 only")
            return (16, 16, 32)

        codegen["min_dot_size"] = minimum_shape
    source = ASTSource(function, signature, constexprs=item["constants"])
    module = source.make_ir(target, options, codegen, backend.get_module_map(), context)
    if module.verify() is False:
        raise ValueError("TTIR verifier failed: " + item["kernel"])
    return str(module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGE_ORDER, required=True)
    parser.add_argument("--cumulative", action="store_true")
    parser.add_argument("--case", action="append", default=[], help="one exact case ID; repeat to select several")
    parser.add_argument("--tutorial-dot-contract", action="store_true",
                        help="proposed INT8 16x16x32 frontend bound, not implemented backend/hardware support")
    parser.add_argument("--frontend-target", choices=("coral", "cuda"), default="coral",
                        help="cuda explicitly selects an offline upstream language check")
    parser.add_argument("--backend-options", action="store_true",
                        help="use the actual CoralBackend.parse_options for a frontend check")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tutorial_dot_contract and args.frontend_target != "coral":
        parser.error("the tutorial dot contract applies only to the Coral frontend")
    if args.backend_options and (args.tutorial_dot_contract or args.frontend_target != "coral"):
        parser.error("--backend-options checks Coral without tutorial overrides")
    selected = [c for c in cases() if (stage_reached(args.stage, c["stage"]) if args.cumulative
                                     else c["stage"] == args.stage) and (not args.case or c["id"] in args.case)]
    if not selected or not set(args.case) <= {c["id"] for c in selected}:
        parser.error("case ID is unknown or outside the selected stage")
    if args.case and any(case["error"] for case in selected):
        parser.error("diagnostic cases require run_stage.py; select a positive case to generate TTIR")
    selected = [case for case in selected if not case["error"]]
    if not selected:
        parser.error("no positive frontend cases selected")
    args.output.mkdir(parents=True, exist_ok=True)
    seen, inventory = set(), []
    for case in selected:
        for index, item in enumerate(case["steps"]):
            key = json.dumps([item["kernel"], {n: b["dtype"] for n, b in item["buffers"].items()},
                              item["constants"]], sort_keys=True)
            if key in seen and not args.case:
                continue
            seen.add(key)
            text = make_ttir(item, args.tutorial_dot_contract, args.frontend_target,
                             backend_options=args.backend_options)
            filename = f"{case['id']}.{index}.ttir"
            (args.output / filename).write_text(text, encoding="utf-8")
            inventory.append({"case": case["id"], "kernel": item["kernel"], "file": filename})
    metadata = {"scope": "frontend-only", "frontend_target": args.frontend_target,
                "options": "backend" if args.backend_options or args.frontend_target == "cuda" else "tutorial",
                "dot_contract": "tutorial-proposal" if args.tutorial_dot_contract else "backend",
                "specializations": inventory}
    (args.output / "frontend.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"FRONTEND ONLY ({args.frontend_target}): {len(inventory)} TTIR specializations verified.")


if __name__ == "__main__":
    main()
