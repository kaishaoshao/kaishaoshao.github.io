"""Isolated reference backend used by run.py; no installed backend is changed."""
from dataclasses import dataclass
import hashlib
from itertools import count
from pathlib import Path
import subprocess

from triton.backends import backends
from triton.backends.coral.compiler import CoralOptions
from triton._C.libtriton import ir, passes

from entry_codegen import emit_entry
from lower import lower_kernel
from runtime_elf import decode_elf
from transport import segment_key

DEVICE = Path(__file__).with_name("device")
TARGET = ("--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32", "-mno-relax")
FLAGS = ("-O2", "-ffreestanding", "-fno-stack-protector", "-fno-unroll-loops", "-msmall-data-limit=0")


@dataclass(frozen=True)
class Options(CoralOptions):
    num_ctas: int = 1
    enable_fp_fusion: bool = False
    extern_libs: tuple = ()
    launch_cooperative_grid: bool = False
    abi_version: int = 0
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False


def make_reference_backend(sdk, output, images):
    sequence = count()
    base = backends["coral"].compiler
    tools = sdk / "bin"

    def run(tool, *args):
        subprocess.run([tools / tool, *args], check=True)

    def objects(source, output):
        includes = ("-I", DEVICE) if source.suffix != ".ll" else ()
        run("clang", *TARGET, *FLAGS, *includes, "-c", source, "-o", output)

    start, linux_start, harness = (output / f"{name}.o" for name in ("start", "linux_start", "linux_harness"))
    for name, obj in (("start.S", start), ("linux_start.S", linux_start), ("linux_harness.c", harness)):
        objects(DEVICE / name, obj)

    class ReferenceBackend(base):
        def hash(self):
            digest = hashlib.sha256(str(self.target).encode())
            for file in sorted(Path(__file__).parent.glob("*.py")) + sorted(DEVICE.iterdir()):
                digest.update(file.read_bytes())
            digest.update(subprocess.check_output([tools / "clang", "--version"]))
            return digest.hexdigest()

        def parse_options(self, options):
            result = Options(**{name: val for name, val in options.items()
                                if name in Options.__dataclass_fields__ and val is not None})
            if type(result.abi_version) is not int or result.abi_version not in (0, 2, 3):
                raise ValueError("NC_ABI_VERSION")
            if (result.num_warps != 1 or result.num_ctas != 1 or result.launch_cooperative_grid
                    or result.enable_fp_fusion or result.extern_libs or result.instrumentation_mode or result.fpsan_homomorphic_casts):
                raise ValueError("unsupported reference option")
            return result

        def add_stages(self, stages, options, language):
            stages["ttir"] = self.make_ttir
            stages["llir"] = lambda module, metadata: self.make_reference_llir(module, metadata, options)
            stages["elf"] = self.link_reference_elf

        @staticmethod
        def make_ttir(module, metadata):
            pm = ir.pass_manager(module.context)
            pm.enable_debug()
            passes.common.add_inliner(pm)
            pm.run(module, "coral_ch04")
            return module

        @staticmethod
        def make_reference_llir(module, metadata, options):
            name, kinds, version, code = lower_kernel(module, options.abi_version)
            artifact = output / f"{next(sequence):02d}-{name}"
            artifact.mkdir()
            metadata.update(name=name, coral_arg_kinds=kinds, abi_version=version, shared=0,
                            warp_size=1, num_warps=1, reference_artifact=artifact.name)
            source, llvm = artifact / "kernel.c", artifact / "kernel.ll"
            source.write_text(code)
            run("clang", *TARGET, *FLAGS, "-I", DEVICE, "-S", "-emit-llvm", source, "-o", llvm)
            run("opt", "-passes=verify", "-disable-output", llvm)
            return llvm.read_text()

        @staticmethod
        def link_reference_elf(llvm_ir, metadata):
            artifact = output / metadata["reference_artifact"]
            llvm = artifact / "kernel.ll"
            entry = artifact / "entry.c"
            llvm.write_text(llvm_ir)
            entry.write_text(emit_entry(metadata["name"], metadata["coral_arg_kinds"], metadata["abi_version"]))
            kernel_obj, entry_obj = artifact / "kernel.o", artifact / "entry.o"
            objects(llvm, kernel_obj)
            objects(entry, entry_obj)
            elf, linux = artifact / "coral.elf", artifact / "rv32-linux.elf"
            flags = ("-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined")
            run("ld.lld", *flags, "-T", DEVICE / "link.ld", start, entry_obj, kernel_obj, "-o", elf)
            run("ld.lld", *flags, "-T", DEVICE / "linux_link.ld", linux_start, harness, entry_obj, kernel_obj,
                "-o", linux)
            data = elf.read_bytes()
            _, segments = decode_elf(data)
            images[segment_key(segments)] = linux
            return data

    return ReferenceBackend
