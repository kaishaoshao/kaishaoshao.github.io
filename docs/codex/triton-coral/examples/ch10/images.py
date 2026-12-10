"""Build the actual block kernel and controller images from the ch10 fixture."""
import os
from pathlib import Path
import subprocess
import sys

EXAMPLES = Path(__file__).resolve().parents[1]
RUNTIME = EXAMPLES / "ch04"
DEVICE = RUNTIME / "device"


def pinned_firmware(coralnpu, out):
    root = out / "chip"
    prefix = "experiments/multicore"
    paths = (
        "device/kernel_abi.h", "device/complex_abi.h", "device/profile.h",
        "die/firmware/platform.h", "die/firmware/start.S",
        "die/firmware/runtime.c", "die/firmware/link.ld",
    )
    for name in paths:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(
            ["git", "-C", coralnpu, "show", f"f9ab975c:{prefix}/{name}"]))
    return root / "die/firmware"


def target_flags(sdk):
    flags = ("--target=riscv32-unknown-elf", "-march=rv32im", "-mabi=ilp32", "-mno-relax",
             "-O2", "-nostdlib", "-ffreestanding", "-fno-stack-protector", "-msmall-data-limit=0")
    return flags, "--ld-path=" + str(sdk / "bin" / "ld.lld")


def sdk_runner(sdk):
    def run(tool, *args):
        subprocess.run([sdk / "bin" / tool, *args], check=True)
    return run


def build_kernel(sdk, out, step):
    os.environ["TRITON_BACKENDS_IN_TREE"] = "1"
    if str(RUNTIME) not in sys.path:
        sys.path.insert(1, str(RUNTIME))

    from triton._C.libtriton import ir
    from dump_ttir import make_ttir
    from entry_codegen import emit_entry
    from lower import lower_kernel
    from runtime_elf import decode_elf

    run = sdk_runner(sdk)

    ttir = out / "block-add.ttir"
    ttir.write_text(make_ttir(step))
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(ttir), context)
    name, kinds, version, source = lower_kernel(module, 2)
    assert kinds == ["*i32", "*i32", "i32"] and version == 2
    kernel = out / "kernel.c"
    entry = out / "entry.c"
    kernel.write_text(source)
    entry.write_text(emit_entry(name, kinds, version))
    flags, lld = target_flags(sdk)
    elf = out / "block-add.elf"
    run("clang", *flags, "-S", "-emit-llvm", "-I", DEVICE, kernel, "-o", out / "block-add.ll")
    run("opt", "-passes=verify", "-disable-output", out / "block-add.ll")
    run("clang", *flags, lld, "-I", DEVICE, "-Wl,-T," + str(DEVICE / "link.ld"),
        DEVICE / "start.S", entry, out / "block-add.ll", "-o", elf)
    return decode_elf(elf.read_bytes())


def build_images(sdk, firmware, native, out, step):
    start, segments = build_kernel(sdk, out, step)
    flags, lld = target_flags(sdk)

    run = sdk_runner(sdk)

    segments_src = ["static const Segment kernel_segments[] = {"]
    image_src = []
    for i, segment in enumerate(segments):
        words = [int.from_bytes(segment["data"][j:j+4], "little")
                 for j in range(0, segment["memsz"], 4)]
        image_src.append(f"static const uint32_t image{i}[] = {{")
        for j in range(0, len(words), 8):
            image_src.append("  " + ", ".join(f"0x{x:08x}u" for x in words[j:j+8]) + ",")
        image_src.append("};")
        segments_src.append(f"  {{0x{segment['address']:x}u, {len(words)}u, image{i}}}")
        segments_src[-1] += ","
    segments_src.append("};")
    expected = step["expected"]["Y"]
    native_source = native.read_text() + "\n".join([
        "typedef struct { uint32_t addr, words; const uint32_t *data; } Segment;",
        *image_src, *segments_src,
        "static const uint32_t expected_output[] = {" +
        ", ".join(f"0x{x & 0xffffffff:08x}u" for x in expected) + "};",
        f"enum {{ ENTRY = {start}, COUNT = {len(expected)}, GRID = {step['grid'][0]} }};",
        '#include "boot_checks.h"',
    ]) + "\n"
    native.write_text(native_source)
    controller = out / "controller.elf"
    run("clang", *flags, lld, "-DNCORAL_PROFILE=1", "-Werror", "-fno-builtin",
        "-ffunction-sections", "-fdata-sections",
        "-Wl,--gc-sections,-T," + str(firmware / "link.ld"), "-I", firmware, "-I", Path(__file__).parent,
        firmware / "start.S", firmware / "runtime.c", native, "-o", controller)
    run("llvm-objcopy", "-O", "binary", controller, out / "controller.bin")
