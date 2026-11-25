"""Cross-build portable workload leaves and check their values against independent host arithmetic."""
import argparse
import ctypes as C
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
F32, U16, U32, U64 = C.c_float, C.c_uint16, C.c_uint32, C.c_uint64
FP, HP = C.POINTER(F32), C.POINTER(U16)
GUARD = -1234.0


def run(*command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def load(sdk, out):
    source = HERE / "PortableWorkloadLeaves.c"
    tools = sdk / "bin"
    flags = ("-O2", "-ffp-contract=off", "-fno-math-errno", "-Wall", "-Wextra", "-Werror")
    obj = out / "workload-rv32.o"
    run(tools / "clang", "--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32",
        "-ffreestanding", *flags, "-c", source, "-o", obj)
    assert not run(tools / "llvm-nm", "-u", obj, capture_output=True, text=True).stdout.strip()
    disassembly = run(tools / "llvm-objdump", "-d", obj, capture_output=True, text=True).stdout
    for mnemonic in ("mulhu", "fdiv.s", "fsqrt.s"):
        assert re.search(rf"\b{re.escape(mnemonic)}\b", disassembly), mnemonic
    (out / "workload-rv32.dis").write_text(disassembly, encoding="utf-8")

    lib = out / "workload-host.so"
    run(tools / "clang", *flags, "-shared", "-fPIC", source, "-lm", "-o", lib)
    code = C.CDLL(str(lib))
    code.coral_softmax_row_f32.argtypes = [FP, FP, U32]
    code.coral_softmax_row_f32.restype = C.c_int
    code.coral_philox_u32.argtypes = [U64, U32]
    code.coral_philox_u32.restype = U32
    code.coral_seeded_dropout_f32.argtypes = [FP, FP, U32, U32, U64, F32]
    code.coral_seeded_dropout_f32.restype = C.c_int
    code.coral_layer_norm_row_f32.argtypes = [FP, FP, FP, FP, FP, U32, F32]
    code.coral_layer_norm_row_f32.restype = C.c_int
    code.coral_half_to_float.argtypes = [U16]
    code.coral_half_to_float.restype = F32
    code.coral_dot_f16_f32.argtypes = [HP, HP, FP, U32, U32, U32, U32, U32, U32]
    code.coral_dot_f16_f32.restype = None
    return code


def float32(value):
    return F32(value).value


def softmax_cases(code):
    for values in ([], [1000], [1000 - i / 9 for i in range(17)],
                   [2 * math.sin(i) for i in range(65)], [0, -88, -90, -102, -104]):
        n = len(values)
        x, y = (F32 * n)(*values), (F32 * (n + 1))(*([GUARD] * (n + 1)))
        assert code.coral_softmax_row_f32(x, y, n) == 0 and y[n] == GUARD
        if n:
            exp = [math.exp(value - max(x)) for value in x]
            total = math.fsum(exp)
            assert math.isclose(math.fsum(y[:n]), 1.0, rel_tol=2e-6)
            for actual, value in zip(y[:n], exp, strict=True):
                assert math.isclose(actual, float32(value / total), rel_tol=2e-6, abs_tol=2**-149), (actual, value)
    x, y = (F32 * 2)(1, math.inf), (F32 * 2)(GUARD, GUARD)
    assert code.coral_softmax_row_f32(x, y, 2) == -1 and list(y) == [GUARD, GUARD]
    return 6


def word_from_philox(seed, offset):
    mod = 2**32
    state = (offset, 0, 0, 0)
    keys = (seed % mod, seed // mod)
    for _ in range(10):
        a_high, a_low = divmod(0xD2511F53 * state[0], mod)
        b_high, b_low = divmod(0xCD9E8D57 * state[2], mod)
        state = (b_high ^ state[1] ^ keys[0], b_low, a_high ^ state[3] ^ keys[1], a_low)
        keys = ((keys[0] + 0x9E3779B9) % mod, (keys[1] + 0xBB67AE85) % mod)
    return state[0]


def dropout_cases(code):
    assert code.coral_philox_u32(0, 0) == 0x6627e8d5
    n = 65
    x = (F32 * n)(*range(1, n + 1))
    for seed, offset, p in ((17, 0, 0.5), (17, 64, 0.25), (0x1234567800000011, 129, 0.5)):
        y = (F32 * (n + 1))(*([GUARD] * (n + 1)))
        assert code.coral_seeded_dropout_f32(x, y, n, offset, seed, p) == 0
        words = [word_from_philox(seed, offset + i) for i in range(n)]
        assert [code.coral_philox_u32(seed, offset + i) for i in range(n)] == words
        folded = [min(word, 0xffffffff - word) for word in words]
        random = [float32(float32(word) * float32(4.6566127342e-10)) for word in folded]
        expected = [float32(value / (1 - p)) if r > p else 0 for value, r in zip(x, random, strict=True)]
        assert list(y[:n]) == expected and y[n] == GUARD
    y = (F32 * n)(*([GUARD] * n))
    assert code.coral_seeded_dropout_f32(x, y, n, 0, 17, 1.0) == -1 and all(value == GUARD for value in y)
    return 4


def layer_norm_cases(code):
    eps = float32(1e-5)
    for values in ([9], [0.125] * 17, [((i % 17) - 8) / 8 for i in range(65)]):
        n = len(values)
        x, w, b = (F32 * n)(*values), (F32 * n)(*([1.5] * n)), (F32 * n)(*([0.25] * n))
        y, stats = (F32 * (n + 1))(*([GUARD] * (n + 1))), (F32 * 2)()
        assert code.coral_layer_norm_row_f32(x, w, b, y, stats, n, eps) == 0 and y[n] == GUARD
        mean = math.fsum(x) / n
        var = math.fsum((value - mean)**2 for value in x) / n
        inverse = 1 / math.sqrt(var + eps)
        assert math.isclose(stats[0], mean, abs_tol=2e-7) and math.isclose(stats[1], inverse, rel_tol=2e-6)
        for output, value in zip(y[:n], x, strict=True):
            assert math.isclose(output, (value - mean) * inverse * 1.5 + 0.25, rel_tol=2e-6, abs_tol=2e-7)
    y, stats = (F32 * 1)(GUARD), (F32 * 2)(GUARD, GUARD)
    assert code.coral_layer_norm_row_f32(None, None, None, y, stats, 0, eps) == -1
    assert y[0] == GUARD and list(stats) == [GUARD, GUARD]
    return 4


def half_bits(value):
    return struct.unpack("<H", struct.pack("<e", value))[0]


def matrix_cases(code):
    half_samples = (0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x7c00, 0xfc00, 0x7e00)
    for bits in half_samples:
        expected = struct.unpack("<e", struct.pack("<H", bits))[0]
        actual = code.coral_half_to_float(bits)
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert struct.pack("<f", expected) == struct.pack("<f", actual)
    for m, n, k in ((16, 16, 32), (17, 19, 35)):
        sa, sb, sc = k + 1, n + 2, n + 3
        a = [((i % 9) - 4) / 8 for i in range(m * sa)]
        b = [((i % 7) - 3) / 4 for i in range(k * sb)]
        ap, bp = (U16 * len(a))(*(half_bits(value) for value in a)), (U16 * len(b))(*(half_bits(value) for value in b))
        initial = [0.5 if i % sc < n else GUARD for i in range(m * sc)]
        c = (F32 * (m * sc))(*initial)
        cut = min(k, 16)
        code.coral_dot_f16_f32(ap, bp, c, m, n, cut, sa, sb, sc)
        code.coral_dot_f16_f32(C.cast(C.byref(ap, 2 * cut), HP), C.cast(C.byref(bp, 2 * cut * sb), HP),
                              c, m, n, k - cut, sa, sb, sc)
        for row in range(m):
            for col in range(n):
                expected = 0.5 + math.fsum(a[row * sa + step] * b[step * sb + col] for step in range(k))
                assert c[row * sc + col] == expected
            assert c[row * sc + n:(row + 1) * sc] == [GUARD] * (sc - n)
    return 12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="workload-leaves-", dir=args.out.resolve()))
    code = load(args.sdk, out)
    checks = {"softmax": softmax_cases(code), "philox_dropout": dropout_cases(code),
              "layer_norm": layer_norm_cases(code), "fp16_matrix": matrix_cases(code)}
    summary = {"execution": "host numeric reference", "target_codegen": "RV32IMF object", "checks": checks}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {sum(checks.values())} portable leaf checks; RV32 disassembly: {out / 'workload-rv32.dis'}")


if __name__ == "__main__":
    main()
