import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .abi import unpack_frame

SHARED = 0x20000000
DONE = 0x20000C00
SIZE = 0x4000


class Core0QemuTransport:
    def __init__(self, executable="qemu-riscv32"):
        self.executable = executable
        self.memory = bytearray(SIZE)
        self.launches = []
        self.loaded = None

    def online(self):
        return True

    @staticmethod
    def region(address, size):
        if size < 0 or not SHARED <= address <= SHARED + SIZE - size:
            raise ValueError("outside simulated shared buffer")
        start = address - SHARED
        return slice(start, start + size)

    def write(self, address, payload):
        self.memory[self.region(address, len(payload))] = payload

    def read(self, address, size):
        return bytes(self.memory[self.region(address, size)])

    def load_companion(self, program):
        self.loaded = program

    def load_core0(self, segments):
        raise ValueError("compile with qemu=True for Core0QemuTransport")

    def run_core0(self, entry, frame):
        args = unpack_frame(frame)
        if entry != 0 or args["core_id"] != 0 or args["done"] != DONE:
            raise ValueError("unexpected core0 entry / completion address")
        self.write(DONE, bytes(4))
        if self.loaded is None:
            raise ValueError("no QEMU companion has been loaded")
        with TemporaryDirectory(prefix="coral-core0-qemu-") as directory:
            executable = Path(directory) / "core0.elf"
            executable.write_bytes(self.loaded)
            executable.chmod(0o700)
            result = subprocess.run([self.executable, str(executable)], check=True, timeout=15,
                                    input=frame.ljust(128, b"\0") + self.memory,
                                    capture_output=True)
        if len(result.stdout) != SIZE or result.stdout[DONE-SHARED:DONE-SHARED+4] != b"\1\0\0\0":
            raise ValueError("RV32 program did not write done")
        self.memory[:] = result.stdout
        self.launches.append(args)
