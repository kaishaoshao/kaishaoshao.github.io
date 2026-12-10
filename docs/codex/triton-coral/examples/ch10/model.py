"""Memory model for differential tests. Events here are model state, never hardware logs."""
from dataclasses import dataclass
import struct

from plan import OUTPUT, validate


@dataclass(frozen=True)
class Event:
    generation: int
    token: int


class Model:
    def __init__(self):
        self.generation = 0
        self.reset()

    def reset(self):
        # In hardware this transition requires confirmed DMA/core quiescence.
        self.generation += 1
        self.done = 0
        self.failed = False
        self.memory = {}
        self.history = []

    def put(self, address, data):
        self.memory.update((address + offset, value) for offset, value in enumerate(data))

    def read(self, address, size):
        return bytes(self.memory[address + offset] for offset in range(size))

    def execute(self, tasks, delta, fault=None):
        validate(tasks)  # Complete preflight before any execution-side writes.
        if self.failed or self.done != 0:
            raise RuntimeError("NC_SESSION")
        for task in tasks:
            assert task.wait == self.done
            src, dst = task.source, task.target
            data = self.read(src.address, src.size)
            if task.kind == "copy" and fault and task.signal == fault[0]:
                completed = fault[1]
                if not 0 < completed < dst.size or completed & 3:
                    raise ValueError("invalid injected progress")
                self.put(dst.address, data[:completed])
                self.failed = True
                self.history.append(("dma_error", task.signal, completed))
                raise RuntimeError("NC_DMA_ERROR")
            if task.kind == "kernel":
                # The oracle outside this model uses the standard Triton case inputs.
                values = struct.iter_unpack("<I", data)
                data = b"".join(struct.pack("<I", (word + delta) & 0xffffffff) for word, in values)
            self.put(dst.address, data)
            self.done = task.signal
            self.history.append((task.kind, task.signal, dst.size))
        return Event(self.generation, self.done)

    def output(self, event, n):
        if self.failed or not event.token or event != Event(self.generation, self.done):
            raise ValueError("NC_STALE")
        return list(struct.unpack(f"<{n}i", self.read(OUTPUT, n * 4)))
