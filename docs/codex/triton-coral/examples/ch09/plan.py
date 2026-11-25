"""Bounded HBF → 3D DRAM → core0 DTCM plan with explicit serial dependencies."""
from dataclasses import dataclass

WINDOWS = {
    "hbf": (0x80000000, 0xC0000000),
    "dram": (0x60000000, 0x70000000),
    "dtcm": (0x40010100, 0x40017000),  # core0 DMA view, excludes frame and stack
}
HBF = 0x80008000
STAGING, OUTPUT = 0x60010000, 0x60020000
INPUT_LOCAL, OUTPUT_LOCAL = 0x40010100, 0x40011000


@dataclass(frozen=True)
class Span:
    region: str
    address: int
    size: int
    owner: int | None = None

    def check(self, write=False):
        if self.region == "dtcm" and self.owner != 0:
            raise ValueError("NC_OWNER")
        low, high = WINDOWS[self.region]
        if self.size <= 0 or not low <= self.address <= high - self.size:
            raise ValueError("NC_REGION_RANGE")
        if write and self.region == "hbf":
            raise ValueError("NC_READ_ONLY")
        if (self.address | self.size) & 3:
            raise ValueError("NC_DMA_ALIGNMENT")


@dataclass(frozen=True)
class Task:
    kind: str
    source: Span
    target: Span
    wait: int
    signal: int
    pid: int


def row_spans(base, rows, columns, row_stride):
    """Convert a strided i32 rectangle into exact byte spans."""
    if rows < 0 or columns < 0 or row_stride < columns:
        raise ValueError("invalid positive row stride")
    if not columns:
        return []
    return [(base + row * row_stride * 4, columns * 4) for row in range(rows)]


def build_plan(n, block):
    if not 0 < n <= 960 or type(block) is not int or block < 1 or block & (block - 1):
        raise ValueError("unsupported fixture dimensions")
    tasks = []
    for pid, first in enumerate(range(0, n, block)):
        begin, size = first * 4, min(n - first, block) * 4
        hbf = Span("hbf", HBF + begin, size)
        staging = Span("dram", STAGING + begin, size)
        local_in = Span("dtcm", INPUT_LOCAL + begin, size, 0)
        local_out = Span("dtcm", OUTPUT_LOCAL + begin, size, 0)
        dram_out = Span("dram", OUTPUT + begin, size)
        for kind, src, dst in (("copy", hbf, staging), ("copy", staging, local_in),
                               ("kernel", local_in, local_out), ("copy", local_out, dram_out)):
            tasks.append(Task(kind, src, dst, len(tasks), len(tasks) + 1, pid))
    return tasks


def validate(tasks):
    produced = {}
    routes = {("hbf", "dram"), ("dram", "dtcm"), ("dtcm", "dram")}
    for expected, task in enumerate(tasks, 1):
        src, dst = task.source, task.target
        src.check()
        dst.check(write=True)
        if src.size != dst.size or (src.region == dst.region and
                max(src.address, dst.address) < min(src.address + src.size, dst.address + dst.size)):
            raise ValueError("NC_DMA_RANGE")
        if task.wait != expected - 1 or task.signal != expected:
            raise ValueError("NC_DEPENDENCY")
        if task.kind == "copy":
            if (src.region, dst.region) not in routes:
                raise ValueError("NC_DMA_PATH")
        elif task.kind == "kernel":
            if src.region != "dtcm" or dst.region != "dtcm":
                raise ValueError("NC_OWNER")
        else:
            raise ValueError("NC_TASK")
        if src.region != "hbf" and produced.get(src) != task.wait:
            raise ValueError("NC_DEPENDENCY")
        if dst in produced:
            raise ValueError("NC_VERSION_REUSE")
        produced[dst] = task.signal
