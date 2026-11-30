"""Validate and bind runtime arguments against the shared v2/v3 codec."""
from dataclasses import dataclass
import struct

from abi import CAPACITY, pack_frame, word



@dataclass(frozen=True, eq=False)
class DeviceBuffer:
    session: object
    address: int
    length: int
    dtype: str = "int32"

    def data_ptr(self):
        # JIT binder 用它读指针特化信息。返回的是 Coral 地址。
        return self.address

    def read_i32(self):
        with self.session.lock:
            if self.session.failed or self.session.allocations.get(self.address) is not self:
                raise ValueError("NC_INVALID_BUFFER")
            if not self.length:
                return []
            data = self.session.transport.read(self.address, 4 * self.length)
        return list(struct.unpack(f"<{self.length}i", data))


def allocate_i32(session, values):
    with session.lock:
        if session.failed:
            raise RuntimeError("NC_INVALID_SESSION")
        data = b"".join(struct.pack("<I", word(v)) for v in values)
        for index, (first, end) in enumerate(session.free_windows):
            address = (first + 15) & ~15
            limit = address + max(4, len(data))
            if limit > end:
                continue
            if data:
                try:
                    session.transport.write(address, data)
                except Exception:
                    session.failed = True
                    raise
            # 只在写入成功后登记句柄。本课先做可重现的 bump 分配。
            buffer = DeviceBuffer(session, address, len(values))
            session.allocations[address] = buffer
            session.free_windows[index] = (limit, end)
            return buffer
    raise MemoryError("NC_DEVICE_CAPACITY")


_PTR_KINDS = {"*i1", "*i8", "*i16", "*i32", "*i64", "*f32", "*fp32"}
_SCALAR_KINDS = {"i1", "i8", "i16", "i32", "f32", "fp32"}


def select_abi(kinds, requested=0):
    if any(kind not in _PTR_KINDS and kind not in _SCALAR_KINDS for kind in kinds):
        raise ValueError("NC_UNSUPPORTED_ARG")
    np = sum(1 for kind in kinds if kind in _PTR_KINDS)
    ns = sum(1 for kind in kinds if kind in _SCALAR_KINDS)
    version = requested or (2 if np <= 3 and ns <= 4 else 3)
    if version not in CAPACITY:
        raise ValueError("NC_ABI_VERSION")
    np_max, ns_max = CAPACITY[version]
    if np > np_max or ns > ns_max:
        raise ValueError("NC_ABI_CAPACITY")
    return version


def pack_runtime_args(version, kinds, args, session):
    select_abi(kinds, version)
    bindings, scalars = [], []
    for kind, arg in zip(kinds, args, strict=True):
        if kind == "*i32":
            if (not isinstance(arg, DeviceBuffer) or arg.session is not session
                    or arg.dtype != "int32"
                    or session.allocations.get(arg.address) is not arg):
                raise ValueError("NC_INVALID_BUFFER")
            bindings.append(arg.address)
        else:
            if type(arg) is not int or not -2**31 <= arg < 2**31:
                raise ValueError("NC_UNSUPPORTED_ARG")
            # pack_frame 把负 i32 保留为同一 32 位位模式。
            scalars.append(arg)
    return bindings, scalars
