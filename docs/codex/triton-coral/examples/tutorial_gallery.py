"""Audit the pinned python/tutorials gallery and compile selected original kernels to TTIR."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

TOP = {
    "01-vector-add.py": ("portable", "FP32 masked vector add"),
    "02-fused-softmax.py": ("portable", "FP32 exp/div, row strides, reductions and persistent logical rows"),
    "03-matrix-multiplication.py": ("portable-subset", "FP16 dot, FP32 accumulator and fused activation; FP8 is separate"),
    "04-low-memory-dropout.py": ("portable", "explicit mask or seeded Philox, FP32 div and tails"),
    "05-layer-norm.py": ("portable", "forward statistics, backward atomics/barrier and nine pointer args"),
    "06-fused-attention.py": ("portable-subset", "FP16 descriptors/dot and online softmax; warp specialization and FP8 are separate"),
    "07-extern-functions.py": ("target-adapter", "Coral asin implementation and extern symbol mapping; CUDA/ROCm bitcode is target-specific"),
    "08-grouped-gemm.py": ("portable-subset", "pointer-table FP16 GEMM with device addresses; TMA path is separate"),
    "09-persistent-matmul.py": ("portable-subset", "pointer-based persistent GEMM with virtual program count; TMA/CLC/2-CTA paths are separate"),
    "10-block-scaled-matmul.py": ("target-adapter", "FP4/FP8 scaled dot, packed formats and reference precision; CUBLAS/NVIDIA/AMD routes are separate"),
    "11-programmatic-dependent-launch.py": ("portable-subset", "USE_GDC=False vector path; CUDA GDC has distinct launch/progress semantics"),
}

GLUON = {
    "01-intro.py": "Gluon frontend and explicit lane/register layout",
    "02-layouts.py": "Gluon layout conversion and reductions",
    "03-async-copy.py": "NVIDIA Ampere cp.async and shared-memory ordering",
    "04-tma.py": "Hopper TMA, mbarrier and asynchronous shared fences",
    "05-wgmma.py": "Hopper warp-group MMA and asynchronous completion",
    "06-tcgen05.py": "Blackwell tensor memory and tcgen05",
    "07-persistence.py": "persistent scheduling with TMA and NVIDIA MMA paths",
    "08-warp-specialization.py": "warp partitions, TMA and barriers",
    "09-tma-gather-scatter.py": "TMA gather/scatter and descriptor constraints",
    "10-tcgen05-copy.py": "Blackwell tensor-memory copy",
    "11-tcgen05-mma-scaled.py": "Blackwell scaled MMA and packed formats",
    "12-cluster-launch-control.py": "Blackwell CLC and CTA scheduling",
    "13-conv-im2col.py": "TMA im2col descriptor and hardware MMA",
    "14-multicta.py": "multi-CTA layouts, synchronization and distributed memory effects",
}


def inventory(gallery):
    scopes = dict(TOP)
    scopes.update({f"gluon/{name}": ("gluon-layout" if name[:2] in ("01", "02") else "gluon-target", need)
                   for name, need in GLUON.items()})
    actual = {path.relative_to(gallery).as_posix() for path in gallery.rglob("[0-9][0-9]-*.py")}
    if set(scopes) != actual:
        raise ValueError(f"gallery changed: added={sorted(actual - scopes.keys())}, removed={sorted(scopes.keys() - actual)}")
    return [{"file": filename, "route": route, "requires": requirement,
             "sha256": hashlib.sha256((gallery / filename).read_bytes()).hexdigest()}
            for filename, (route, requirement) in scopes.items()]


@dataclass(frozen=True)
class Probe:
    filename: str
    function: str
    dtypes: dict
    constants: dict
    checks: tuple
    frontend: str = "coral"
    helpers: tuple = ()


ADD = dict.fromkeys(("x_ptr", "y_ptr", "output_ptr"), "*fp32")
SOFTMAX = dict.fromkeys(("output_ptr", "input_ptr"), "*fp32")
DOT = dict.fromkeys(("a_ptr", "b_ptr", "c_ptr"), "*fp16")
TILE = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 2}
GROUP = dict.fromkeys(("group_a_ptrs", "group_b_ptrs", "group_c_ptrs"), "*u64")
GROUP.update(dict.fromkeys(("group_gemm_sizes", "g_lds"), "*i32"))
NORM = dict.fromkeys(("X", "Y", "W", "B", "Mean", "Rstd"), "*fp32") | {"eps": "fp32"}
NORM_BACKWARD = dict.fromkeys(("DX", "DY", "DW", "DB", "X", "W", "Mean", "Rstd"), "*fp32") | {"Lock": "*i32"}
ATTN = {"sm_scale": "fp32", "M": "*fp32"} | dict.fromkeys(("desc_q", "desc_k", "desc_v", "desc_o"), "*fp16")

PROBES = {
    "vector.add.b64": Probe("01-vector-add.py", "add_kernel", ADD, {"BLOCK_SIZE": 64}, ("arith.addf", "tt.load", "tt.store")),
    "vector.add.b128": Probe("01-vector-add.py", "add_kernel", ADD, {"BLOCK_SIZE": 128}, ("tensor<128xf32>", "arith.addf")),
    "softmax.b32": Probe("02-fused-softmax.py", "softmax_kernel", SOFTMAX, {"BLOCK_SIZE": 32, "num_stages": 1},
                         ("tt.get_num_programs", "scf.for", "tt.reduce", "math.exp", "arith.divf")),
    "softmax.b128": Probe("02-fused-softmax.py", "softmax_kernel", SOFTMAX, {"BLOCK_SIZE": 128, "num_stages": 2},
                          ("tensor<128xf32>", "tt.reduce", "math.exp", "tt.store")),
    "matmul.fp16": Probe("03-matrix-multiplication.py", "matmul_kernel", DOT, TILE | {"ACTIVATION": ""},
                         ("tt.dot", "scf.for", "tensor<16x16xf32>", "arith.truncf"), "cuda", ("leaky_relu",)),
    "matmul.leaky.fp16": Probe("03-matrix-multiplication.py", "matmul_kernel", DOT, TILE | {"ACTIVATION": "leaky_relu"},
                               ("tt.dot", "leaky_relu", "arith.select"), "cuda", ("leaky_relu",)),
    "dropout.mask": Probe("04-low-memory-dropout.py", "_dropout", {"x_ptr": "*fp32", "x_keep_ptr": "*i1",
                          "output_ptr": "*fp32", "p": "fp32"}, {"BLOCK_SIZE": 64}, ("arith.select", "arith.divf", "tt.store")),
    "dropout.seed": Probe("04-low-memory-dropout.py", "_seeded_dropout", {"x_ptr": "*fp32", "output_ptr": "*fp32",
                          "p": "fp32"}, {"BLOCK_SIZE": 128}, ("rand", "arith.select", "tt.store")),
    "layernorm.fwd": Probe("05-layer-norm.py", "_layer_norm_fwd_fused", NORM, {"BLOCK_SIZE": 64},
                           ("scf.for", "tt.reduce", "math.sqrt", "tt.store")),
    "layernorm.bwd_lock": Probe("05-layer-norm.py", "_layer_norm_bwd_dx_fused", NORM_BACKWARD,
                                {"GROUP_SIZE_M": 4, "BLOCK_SIZE_N": 32}, ("tt.atomic_cas", "tt.atomic_rmw", "ttg.barrier"), "cuda"),
    "layernorm.bwd_reduce": Probe("05-layer-norm.py", "_layer_norm_bwd_dwdb",
                                  dict.fromkeys(("DW", "DB", "FINAL_DW", "FINAL_DB"), "*fp32"),
                                  {"BLOCK_SIZE_M": 4, "BLOCK_SIZE_N": 16}, ("scf.for", "tt.reduce", "tt.store")),
    "attention.fwd.fp16": Probe("06-fused-attention.py", "_attn_fwd", ATTN,
                                {"HEAD_DIM": 32, "BLOCK_M": 16, "BLOCK_N": 16, "FP8_OUTPUT": False,
                                 "STAGE": 3, "warp_specialize": False, "IS_HOPPER": False},
                                ("tt.make_tensor_descriptor", "tt.dot", "math.exp2", "tt.descriptor_store"),
                                "cuda", ("_attn_fwd_inner", "_maybe_make_tensor_desc")),
    "attention.preprocess": Probe("06-fused-attention.py", "_attn_bwd_preprocess",
                                  {"O": "*fp16", "DO": "*fp16", "Delta": "*fp32"},
                                  {"BLOCK_M": 16, "HEAD_DIM": 32}, ("tt.reduce", "arith.mulf", "tt.store")),
    "extern.asin": Probe("07-extern-functions.py", "asin_kernel", {"x_ptr": "*fp32", "y_ptr": "*fp32"},
                         {"BLOCK_SIZE": 64}, ("tt.extern_elementwise", "__nv_asinf"), "cuda"),
    "grouped.fp16": Probe("08-grouped-gemm.py", "grouped_matmul_kernel", GROUP,
                           {"NUM_SM": 1, **{key: val for key, val in TILE.items() if key != "GROUP_SIZE_M"}},
                           ("tt.int_to_ptr", "tt.dot", "scf.while"), "cuda"),
    "persistent.fp16": Probe("09-persistent-matmul.py", "matmul_kernel_persistent", DOT, TILE | {"NUM_SMS": 1},
                              ("tt.dot", "tt.get_program_id", "scf.for"), "cuda", ("_compute_pid",)),
    "scaled.cdna4.mx_fp4": Probe("10-block-scaled-matmul.py", "block_scaled_matmul_kernel_cdna4",
                                 dict.fromkeys(("a_ptr", "b_ptr", "a_scales_ptr", "b_scales_ptr"), "*u8") | {"c_ptr": "*fp16"},
                                 {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 256, "mfma_nonkdim": 32},
                                 ("tt.dot_scaled", "tt.trans"), "hip"),
    "pdl.disabled": Probe("11-programmatic-dependent-launch.py", "add_kernel", ADD,
                          {"BLOCK_SIZE": 64, "USE_GDC": False}, ("arith.addf", "tt.store")),
    "pdl.enabled": Probe("11-programmatic-dependent-launch.py", "add_kernel", ADD,
                         {"BLOCK_SIZE": 64, "USE_GDC": True}, ("tt.grid_dependency_wait", "tt.grid_dependency_launch_dependents"), "cuda"),
}


def load_kernels(path, selected, extra=None):
    import triton
    import triton.language as tl

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definitions = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in selected:
            continue
        decorators = [item.func if isinstance(item, ast.Call) else item for item in node.decorator_list]
        decorator = next((item for item in decorators if ast.unparse(item) == "triton.jit"), None)
        if decorator is None:
            raise ValueError(f"{path.name}:{node.name} is no longer a Triton JIT kernel")
        # Kernels retain their source and line numbers. Skip host autotune/launch metadata.
        node.decorator_list = [decorator]
        definitions[node.name] = node
    if set(definitions) != set(selected):
        raise ValueError(f"{path.name}: missing {sorted(set(selected) - definitions.keys())}")
    key = "coral_gallery_" + path.stem.replace("-", "_")
    module = ModuleType(key)
    module.__file__ = str(path)
    module.__dict__.update(triton=triton, tl=tl)
    module.__dict__.update(extra or {})
    sys.modules[key] = module
    unit = ast.Module(body=list(definitions.values()), type_ignores=[])
    exec(compile(ast.fix_missing_locations(unit), str(path), "exec"), module.__dict__)
    return module


def make_source(gallery, probe):
    from triton.compiler.compiler import ASTSource
    extra = {}
    if probe.function == "asin_kernel":
        # Resolve the upstream libdevice proxy using the offline CUDA frontend.
        from triton.language.extra.cuda import libdevice
        extra["libdevice"] = libdevice
    module = load_kernels(gallery / probe.filename, (*probe.helpers, probe.function), extra)
    function = getattr(module, probe.function)
    assert set(probe.dtypes) | set(probe.constants) <= set(function.arg_names), function.arg_names
    signature = {name: ("constexpr" if name in probe.constants else probe.dtypes.get(name, "i32"))
                 for name in function.arg_names}
    return ASTSource(function, signature, constexprs=probe.constants)


def frontend_probe(gallery, probe):
    from triton._C.libtriton import ir
    from triton.backends import backends
    from triton.backends.compiler import GPUTarget

    target = {"coral": GPUTarget("coral", "coral-rv32", 1),
              "cuda": GPUTarget("cuda", 90, 32),
              "hip": GPUTarget("hip", "gfx950", 64)}[probe.frontend]
    key = {"cuda": "nvidia", "hip": "amd"}.get(probe.frontend, "coral")
    backend = backends[key].compiler(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    src = make_source(gallery, probe)
    module = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    if module.verify() is False:
        raise ValueError(f"invalid TTIR for {probe.function}")
    text = str(module)
    for op in probe.checks:
        assert op in text, (probe.function, op)
    if probe.function == "add_kernel" and not probe.constants.get("USE_GDC", False):
        assert "tt.grid_dependency_" not in text
    return text


def probe_coral_elf(gallery, out, name):
    import triton
    from triton.backends.compiler import GPUTarget
    from ch04.runtime_elf import decode_elf

    # Use the actual backend options and passes, with no testing backend overrides.
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    os.environ["TRITON_CACHE_DIR"] = str(out / "coral-cache")
    try:
        source = make_source(gallery, PROBES[name])
        compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
    except Exception as error:
        return {"case": name, "status": "compile-failed", "diagnostic": str(error)}
    try:
        elf = compiled.asm["elf"]
        entry, segments = decode_elf(elf)
    except (ValueError, KeyError) as error:
        return {"case": name, "status": "invalid-elf", "diagnostic": str(error)}
    (out / (name + ".elf")).write_bytes(elf)
    return {"case": name, "status": "elf-only", "entry": entry, "segments": len(segments)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=PROBES, help="limit the frontend test to these specializations")
    parser.add_argument("--inventory-only", action="store_true")
    backend_probes = parser.add_mutually_exclusive_group()
    backend_probes.add_argument("--probe-coral", action="store_true", help="also try the installed Coral compiler on three workloads")
    backend_probes.add_argument("--probe-all-coral", action="store_true",
                                help="compile each selected upstream probe with the installed Coral backend; ELF evidence only")
    args = parser.parse_args()
    if args.inventory_only and (args.case or args.probe_coral or args.probe_all_coral):
        parser.error("--inventory-only cannot be combined with frontend or backend probes")
    repo, out = args.repo.resolve(), args.output.resolve()
    gallery = repo / "python/tutorials"
    out.mkdir(parents=True, exist_ok=True)
    report = {"triton_commit": subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
              "scope": "source audit and frontend verification",
              "tutorials": inventory(gallery), "frontend": {}}
    for item in report["tutorials"]:
        print(f'{item["route"]:15} {item["file"]}: {item["requires"]}')
    if not args.inventory_only:
        os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
        import triton
        if not Path(triton.__file__).resolve().is_relative_to(repo):
            raise ValueError("use the Python environment for the audited Triton checkout")
        for name in args.case or PROBES:
            probe = PROBES[name]
            text = frontend_probe(gallery, probe)
            file = name + ".ttir"
            (out / file).write_text(text, encoding="utf-8")
            report["frontend"][name] = {"target": probe.frontend, "status": "ttir-only", "file": file,
                                         "source": probe.filename, "function": probe.function}
            print(f"PASS {name} ({probe.frontend} TTIR only)")
        if args.probe_coral or args.probe_all_coral:
            names = (args.case or PROBES) if args.probe_all_coral else (
                "vector.add.b64", "matmul.fp16", "layernorm.bwd_lock")
            report["coral_backend"] = triton.backends.backends["coral"].compiler.__module__
            report["coral_elf_validated_only"] = True
            report["coral_compile"] = [probe_coral_elf(gallery, out, name) for name in names]
            for result in report["coral_compile"]:
                print(f'Current Coral {result["case"]}: {result["status"]}')
    (out / "gallery.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(report['tutorials'])} tutorial files and verified {len(report['frontend'])} TTIR specializations")


if __name__ == "__main__":
    main()
