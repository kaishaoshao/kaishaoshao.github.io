"""Run the real queue against a host fixture and link RV32 firmware pairs."""
import argparse
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(1, str(EXAMPLES / "ch09"))
sys.path.insert(1, str(EXAMPLES / "ch04"))

from images import pinned_firmware
from runtime_elf import decode_elf

DISPATCH = EXAMPLES / "ch10"
DEVICE = EXAMPLES / "ch04/device"
PINNED_EXTRAS = ("device/task_abi.h", "die/firmware/queue.c", "die/firmware/queue.h",
                 "die/firmware/memory.c")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--coralnpu", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    firmware = pinned_firmware(args.coralnpu, output)
    for path in PINNED_EXTRAS:
        destination = output / "chip" / path
        destination.write_bytes(subprocess.check_output(
            ["git", "-C", args.coralnpu, "show", "f9ab975c:experiments/multicore/" + path]))

    tools = args.sdk / "bin"
    sources = (firmware / "queue.c", DISPATCH / "dispatch.c", HERE / "tile_queue.c")
    warnings = ("-std=c11", "-Wall", "-Wextra", "-Werror")
    includes = ("-I", firmware, "-I", DISPATCH, "-I", HERE)
    subprocess.run([tools / "clang", *warnings, *includes, *sources, HERE / "check_dispatch.c",
                    "-o", output / "check-dispatch"], check=True)
    subprocess.run([output / "check-dispatch"], check=True)

    flags = ("--target=riscv32-unknown-elf", "-march=rv32im_zicsr", "-mabi=ilp32",
             "-mno-relax", "-nostdlib", "-O2", "-ffreestanding", "-fno-stack-protector",
             "-msmall-data-limit=0", "--ld-path=" + str(tools / "ld.lld"))
    leaf = output / "tile-add.elf"
    subprocess.run([tools / "clang", *flags, *warnings, "-I", DEVICE,
                    "-Wl,--no-undefined,-T," + str(DEVICE / "link.ld"),
                    DEVICE / "start.S", HERE / "tile_add.c", "-o", leaf], check=True)
    subprocess.run([tools / "clang", *flags, *warnings, "-I", DEVICE,
                    "-Wl,--no-undefined,-T," + str(DEVICE / "link.ld"),
                    DEVICE / "start.S", DISPATCH / "grid_ids.c", "-o",
                    output / "grid-ids.elf"], check=True)
    entry, segments = decode_elf(leaf.read_bytes())
    # coral_load copies the text to ITCM on each core. This leaf has no data.
    assert len(segments) == 1 and segments[0]["address"] == 0
    words = [word for word, in struct.iter_unpack("<I", segments[0]["data"])]
    (output / "tile_image.h").write_text(
        f"enum {{ TILE_ENTRY = {entry} }};\n"
        "static const uint32_t tile_image[] = {" +
        ", ".join(f"0x{word:08x}u" for word in words) + "};\n")
    (output / "hbf-input.bin").write_bytes(struct.pack("<257I", *(3 * i + 1 for i in range(257))))

    subprocess.run([tools / "clang", *flags[:-1], *warnings, *includes, "-c",
                    DISPATCH / "control_abi.c", "-o", output / "control-abi.o"], check=True)
    for lanes in (1, 2):
        controller = output / f"controller-{lanes}.elf"
        subprocess.run([tools / "clang", *flags, *warnings, *includes, "-I", output,
                        f"-DCORAL_LANES={lanes}", "-DNCORAL_PROFILE=1",
                        "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections,--no-undefined,-T,"
                        + str(firmware / "link.ld"), firmware / "start.S", firmware / "runtime.c",
                        firmware / "memory.c", *sources, DISPATCH / "mmio_backend.c", HERE / "controller.c",
                        "-o", controller], check=True)
        subprocess.run([tools / "llvm-objcopy", "-O", "binary", controller,
                        controller.with_suffix(".bin")], check=True)
    print("PASS RV32 link: grid-ids.elf, tile-add.elf, controller-1.elf, controller-2.elf")
    print("Firmware fixtures are compiled only. HBF loader must seed 0x80008000 for RTL.")
    print(output)


if __name__ == "__main__":
    main()
