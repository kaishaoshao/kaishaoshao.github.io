"""Run selected upstream tutorial kernels in the Triton CPU interpreter."""
import argparse
import json
import os
from pathlib import Path

from tutorial_gallery import load_kernels


def run_reference(gallery, np):
    # A NumPy-backed adapter for the CPU interpreter's tensor protocol.
    class Buffer:
        def __init__(self, array):
            if not array.flags.c_contiguous:
                raise ValueError("the reference expects a contiguous backing allocation")
            self.array = array
            self.dtype = array.dtype

        def data_ptr(self):
            return self.array.ctypes.data

        def untyped_storage(self):
            return self

        def cpu(self):
            return self

        def new_empty(self, size, device):
            if device != "cpu":
                raise ValueError("expected a CPU allocation")
            return Buffer(np.empty(size, dtype=self.dtype))

        def storage_offset(self):
            return 0

        def size(self):
            return self.array.shape

        def stride(self):
            return tuple(stride // self.dtype.itemsize for stride in self.array.strides)

        def set_(self, storage, offset, size, stride):
            assert offset == 0 and storage.size() == size and storage.stride() == stride
            self.array = storage.array
            return self

        def copy_(self, source):
            np.copyto(self.array, source.array)
            return self

    cases = []

    def passed(name):
        cases.append(name)
        print(f"PASS {name} (CPU interpreter)")

    add = load_kernels(gallery / "01-vector-add.py", ("add_kernel",)).add_kernel
    pdl = load_kernels(gallery / "11-programmatic-dependent-launch.py", ("add_kernel",)).add_kernel
    for n in (0, 1, 63, 64, 65, 129):
        x = np.arange(n, dtype=np.float32) / 8
        y = 1 - x * 2
        out = np.full(n + 4, -999, dtype=np.float32)
        add[((n + 63) // 64,)](Buffer(x), Buffer(y), Buffer(out), n, BLOCK_SIZE=64)
        np.testing.assert_array_equal(out[:n], x + y)
        np.testing.assert_array_equal(out[n:], [-999] * 4)
        passed(f"vector-add.n{n}")
    pdl[(3,)](Buffer(x), Buffer(y), Buffer(out), 129, BLOCK_SIZE=64, USE_GDC=False)
    np.testing.assert_array_equal(out[:129], x + y)
    passed("pdl-disabled.n129")

    softmax = load_kernels(gallery / "02-fused-softmax.py", ("softmax_kernel",)).softmax_kernel
    for rows, cols, block, programs in ((3, 1, 1, 1), (5, 17, 32, 2), (3, 65, 128, 1)):
        x = np.full((rows, cols + 3), 10000, dtype=np.float32)
        x[:, :cols] = np.arange(cols, dtype=np.float32) / 9 + np.arange(rows)[:, None] * 40
        out = np.full((rows, cols + 5), -999, dtype=np.float32)
        softmax[(programs,)](Buffer(out), Buffer(x), cols + 3, cols + 5, rows, cols, BLOCK_SIZE=block, num_stages=1)
        values = x[:, :cols].astype("float64")
        exp = np.exp(values - values.max(axis=1, keepdims=True))
        np.testing.assert_allclose(out[:, :cols], exp / exp.sum(axis=1, keepdims=True), rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(out[:, :cols].sum(axis=1), 1, atol=2e-6)
        assert np.all(out[:, cols:] == -999)
        passed(f"softmax.{rows}x{cols}.grid{programs}")

    dropout = load_kernels(gallery / "04-low-memory-dropout.py", ("_dropout", "_seeded_dropout"))
    n = 129
    x = np.arange(1, n + 1, dtype=np.float32)
    for p, mask in ((0.0, np.ones(n, dtype=bool)), (0.25, np.arange(n) % 3 == 0), (0.5, np.zeros(n, dtype=bool))):
        out = np.full(n + 4, -999, dtype=np.float32)
        dropout._dropout[(3,)](Buffer(x), Buffer(mask), Buffer(out), n, p, BLOCK_SIZE=64)
        np.testing.assert_allclose(out[:n], np.where(mask, x / (1 - p), 0), rtol=1e-6)
        assert np.all(out[n:] == -999)
        passed(f"dropout.explicit.p{p}")
    seeded_results = {}
    for seed, block in ((17, 64), (17, 128), (123, 64)):
        out = np.full(n + 4, -999, dtype=np.float32)
        dropout._seeded_dropout[((n + block - 1) // block,)](Buffer(x), Buffer(out), n, 0.5, seed, BLOCK_SIZE=block)
        assert np.all((out[:n] == 0) | (out[:n] == x * 2))
        assert 0 < np.count_nonzero(out[:n]) < n and np.all(out[n:] == -999)
        seeded_results[seed, block] = out[:n].copy()
        passed(f"dropout.seed{seed}.b{block}")
    np.testing.assert_array_equal(seeded_results[17, 64], seeded_results[17, 128])
    assert not np.array_equal(seeded_results[17, 64], seeded_results[123, 64])
    passed("dropout.seed-consistency")

    norm = load_kernels(gallery / "05-layer-norm.py", ("_layer_norm_fwd_fused",))._layer_norm_fwd_fused
    for n, block in ((1, 8), (17, 16), (65, 32)):
        stride, rows, eps = n + 4, 2, 1e-5
        x = np.full((rows, stride), 10000, dtype=np.float32)
        x[0, :n] = 3
        x[1, :n] = np.arange(n, dtype=np.float32) / 3 - 2
        y = np.full_like(x, -999)
        weight = np.linspace(1, 2, n, dtype=np.float32)
        bias = np.linspace(-1, 1, n, dtype=np.float32)
        mean, rstd = (np.empty(rows, dtype=np.float32) for _ in range(2))
        norm[(rows,)](*(Buffer(a) for a in (x, y, weight, bias, mean, rstd)), stride, n, eps, BLOCK_SIZE=block)
        values = x[:, :n].astype("float64")
        avg = values.mean(axis=1)
        inv = 1 / np.sqrt(values.var(axis=1) + eps)
        expected = (values - avg[:, None]) * inv[:, None] * weight + bias
        np.testing.assert_allclose(mean, avg, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(rstd, inv, rtol=2e-5, atol=1e-7)
        np.testing.assert_allclose(y[:, :n], expected, rtol=2e-5, atol=2e-6)
        assert np.all(y[:, n:] == -999)
        passed(f"layernorm.fwd.n{n}.b{block}")

    matmul = load_kernels(gallery / "03-matrix-multiplication.py", ("leaky_relu", "matmul_kernel")).matmul_kernel
    for m, n, k, activation in ((16, 16, 32, ""), (17, 19, 35, "leaky_relu")):
        a = ((np.arange(m * k) % 11 - 5) / 8).astype("float16").reshape(m, k)
        b = ((np.arange(k * n) % 7 - 3) / 4).astype("float16").reshape(k, n)
        c = np.full((m, n + 3), -999, dtype=np.float16)
        grid = (((m + 15) // 16) * ((n + 15) // 16),)
        matmul[grid](Buffer(a), Buffer(b), Buffer(c), m, n, k, k, 1, n, 1, n + 3, 1,
                     BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=32, GROUP_SIZE_M=2, ACTIVATION=activation)
        expected = a.astype("float32") @ b.astype("float32")
        if activation:
            expected = np.where(expected >= 0, expected, expected * 0.01)
        np.testing.assert_array_equal(c[:, :n], expected.astype("float16"))
        assert np.all(c[:, n:] == -999)
        passed(f"matmul.{m}x{n}x{k}.{activation or 'plain'}")


    persistent = load_kernels(gallery / "09-persistent-matmul.py",
                              ("_compute_pid", "matmul_kernel_persistent")).matmul_kernel_persistent
    for programs in (1, 2):
        # Reuse the nonmultiple M/N/K buffers, changing only the logical work distribution.
        c.fill(-999)
        persistent[(programs,)](Buffer(a), Buffer(b), Buffer(c), m, n, k, k, 1, n, 1, n + 3, 1,
                                BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=32,
                                GROUP_SIZE_M=2, NUM_SMS=programs)
        np.testing.assert_array_equal(c[:, :n], (a.astype("float32") @ b.astype("float32")).astype("float16"))
        assert np.all(c[:, n:] == -999)
        passed(f"persistent-matmul.tail.grid{programs}")

    preprocess = load_kernels(gallery / "06-fused-attention.py", ("_attn_bwd_preprocess",))._attn_bwd_preprocess
    for heads, context in ((1, 16), (2, 32)):
        shape = (heads, context, 32)
        index = np.arange(heads * context * 32).reshape(shape)
        output = ((index % 11 - 5) / 8).astype("float16")
        gradient = ((index % 7 - 3) / 4).astype("float16")
        delta = np.full(heads * context + 4, -999, dtype=np.float32)
        preprocess[(context // 16, heads)](Buffer(output), Buffer(gradient), Buffer(delta), 1, heads, context,
                                          BLOCK_M=16, HEAD_DIM=32)
        expected = (output.astype("float32") * gradient.astype("float32")).sum(axis=-1)
        np.testing.assert_array_equal(delta[:-4], expected.ravel())
        assert np.all(delta[-4:] == -999)
        passed(f"attention.preprocess.h{heads}.ctx{context}")

    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["TRITON_INTERPRET"] = "1"
    try:
        import numpy as np
    except ImportError as error:
        parser.error(f"install NumPy in the Triton environment to run the CPU reference: {error}")
    import triton

    if not Path(triton.__file__).resolve().is_relative_to(args.repo.resolve()):
        parser.error("use the Python environment of the audited Triton checkout")
    cases = run_reference(args.repo.resolve() / "python/tutorials", np)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"execution": "triton-cpu-interpreter", "cases": cases}, indent=2) + "\n",
                           encoding="utf-8")
    print(f"PASS {len(cases)} upstream numerical checks (CPU interpreter)")


if __name__ == "__main__":
    main()
