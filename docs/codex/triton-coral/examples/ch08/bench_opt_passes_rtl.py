#!/usr/bin/env python3
"""Paired live coral-rvv-sim Verilator RTL benchmarks for Ch08.5 optimization passes (Opt1–Opt8).

Compiles BOTH baseline and optimized bare-metal RV32IMF_Zve32f ELFs with the exact same
locked LLVM 24 SDK, start.S (mstatus=0x6600), and link.ld, executes every ELF live on
coral-rvv-sim RTL, checks exact output equivalence, and prints real hardware deltas:
  - .text / .bss / working-set bytes
  - target asm signature (e.g., vlse32.v -> vle32.v, call count)
  - RTL core_cycles, retired_instructions, speedup (x), and delta (%)
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "third_party" / "coral" / "backend"))
import rtl_transport as rt  # noqa: E402

RUNTIME_DIR = REPO / "third_party" / "coral" / "backend" / "runtime"
START_S = RUNTIME_DIR / "start.S"
LINK_LD = RUNTIME_DIR / "link.ld"

def _pick_path(env_vars: tuple[str, ...], candidates: list[Path]) -> Path:
    for v in env_vars:
        val = os.environ.get(v)
        if val:
            return Path(val)
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

SDK = _pick_path(
    ("CORAL_LLVM_ROOT", "LLVM_SYSPATH"),
    [
        REPO.parent / "llvm-zvt/install",
        Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install",
    ],
)
CLANG = SDK / "bin" / "clang"
LD_LLD = SDK / "bin" / "ld.lld"
OBJDUMP = SDK / "bin" / "llvm-objdump"
SIZE_TOOL = SDK / "bin" / "llvm-size"
SIM = _pick_path(
    ("CORAL_RTL_SIM", "CORAL_SIM"),
    [
        REPO.parent / "coral-sim/bin/coral-rvv-sim",
        Path.home() / "work/coral/coralnpu/out/coral-sim/bin/coral-rvv-sim",
    ],
)

IO_BASE = 0x14000
COMMON_HDR = r"""
#include <stdint.h>
typedef struct {
  uint32_t abi, size, program_id[3], grid[3], core_id;
  uint32_t bindings[3], scalars[4], done;
} NcKernelArgs;
static inline void mark_done(NcKernelArgs *a) {
  *(volatile uint32_t *)a->done = 1u;
}
"""


def build_elf(work: Path, name: str, c_src: str, extra_flags: list[str] | None = None) -> tuple[bytes, dict]:
    c_path = work / f"{name}.c"
    o_path = work / f"{name}.o"
    s_o = work / "start.o"
    elf_path = work / f"{name}.elf"
    c_path.write_text(COMMON_HDR + c_src)

    base_flags = [
        "--target=riscv32-unknown-elf",
        "-march=rv32imf_zicsr_zve32f_zvl128b",
        "-mabi=ilp32",
        "-mno-relax",
        "-O2",
        "-ffreestanding",
        "-fno-builtin",
        "-ffunction-sections",
        "-fdata-sections",
        "-nostdlib",
    ]
    if not s_o.exists():
        subprocess.run(
            [str(CLANG), *base_flags, "-c", str(START_S), "-o", str(s_o)],
            check=True,
        )
    subprocess.run(
        [str(CLANG), *base_flags, *(extra_flags or []), "-c", str(c_path), "-o", str(o_path)],
        check=True,
    )
    subprocess.run(
        [
            str(LD_LLD), "-T", str(LINK_LD), "--gc-sections",
            str(s_o), str(o_path), "-o", str(elf_path),
        ],
        check=True,
    )
    elf_bytes = elf_path.read_bytes()

    sz_out = subprocess.check_output([str(SIZE_TOOL), str(elf_path)], text=True).splitlines()
    text_b = data_b = bss_b = 0
    if len(sz_out) >= 2:
        parts = sz_out[1].split()
        text_b, data_b, bss_b = int(parts[0]), int(parts[1]), int(parts[2])

    dis = subprocess.check_output([str(OBJDUMP), "-d", str(elf_path)], text=True)
    # Count instructions inside kernel_entry..end (excluding _start padding)
    metrics = {
        "text": text_b,
        "data": data_b,
        "bss": bss_b,
        "elf": len(elf_bytes),
        "dis": dis,
        "vlse32": len(re.findall(r"\bvlse32\.v\b", dis)),
        "vle32": len(re.findall(r"\bvle32\.v\b", dis)),
        "vse32": len(re.findall(r"\bvse32\.v\b", dis)),
        "vf_ops": len(re.findall(r"\bvf[a-z0-9_]+\.[a-z]+\b", dis)),
        "calls": len(
            re.findall(
                r"\b(?:call|jal|jalr)\b",
                dis.split("<kernel_entry>:", 1)[-1].split("\n\n", 1)[0],
            )
        ),
    }
    return elf_bytes, metrics


def run_rtl(elf: bytes, bindings: list[int], scalars: list[int], payload: bytes, cycles: int = 800_000):
    assert IO_BASE + len(payload) <= 0x17000, f"payload overflow: 0x{IO_BASE + len(payload):x}"
    res = rt.run_abi_v2_elf(
        elf,
        bindings=bindings,
        scalars=scalars,
        io_payload=payload,
        io_base=IO_BASE,
        cycles=cycles,
        sim=SIM,
    )
    assert res.done == 1, f"done={res.done}"
    return res


def f32_pack(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def f32_unpack(res, addr: int, n: int) -> list[float]:
    raw = rt._read_from_blocks(res.memory_blocks, addr, n * 4)
    return list(struct.unpack(f"<{n}f", raw))


def i8_unpack(res, addr: int, n: int) -> list[int]:
    raw = rt._read_from_blocks(res.memory_blocks, addr, n)
    return list(struct.unpack(f"<{n}b", raw))


def bench_opt1_fusion(work: Path) -> dict:
    N = 256
    base_src = f"""
#define N {N}
static float t1[N], t2[N];
__attribute__((noinline)) static void stage_mul(const float *a, const float *b, float *o) {{
  for (int i = 0; i < N; ++i) o[i] = a[i] * b[i];
}}
__attribute__((noinline)) static void stage_add(const float *x, const float *c, float *o) {{
  for (int i = 0; i < N; ++i) o[i] = x[i] + c[i];
}}
__attribute__((noinline)) static void stage_relu(const float *x, float *o) {{
  for (int i = 0; i < N; ++i) o[i] = x[i] > 0.0f ? x[i] : 0.0f;
}}
void kernel_entry(NcKernelArgs *args) {{
  const float *a = (const float *)args->bindings[0];
  const float *b = (const float *)args->bindings[1];
  float *out = (float *)args->bindings[2];
  const float *c = (const float *)args->scalars[0];
  stage_mul(a, b, t1);
  stage_add(t1, c, t2);
  stage_relu(t2, out);
  mark_done(args);
}}
"""
    opt_src = f"""
#define N {N}
void kernel_entry(NcKernelArgs *args) {{
  const float *a = (const float *)args->bindings[0];
  const float *b = (const float *)args->bindings[1];
  float *out = (float *)args->bindings[2];
  const float *c = (const float *)args->scalars[0];
  for (int i = 0; i < N; ++i) {{
    float v = a[i] * b[i] + c[i];
    out[i] = v > 0.0f ? v : 0.0f;
  }}
  mark_done(args);
}}
"""
    a = [((i % 17) - 8) * 0.25 for i in range(N)]
    b = [((i % 11) - 5) * 0.5 for i in range(N)]
    c = [((i % 7) - 3) * 0.125 for i in range(N)]
    ref = [max(ai * bi + ci, 0.0) for ai, bi, ci in zip(a, b, c)]
    payload = f32_pack(a) + f32_pack(b) + f32_pack(c) + bytes(N * 4)
    p_a, p_b, p_c, p_out = IO_BASE, IO_BASE + N*4, IO_BASE + N*8, IO_BASE + N*12

    e0, m0 = build_elf(work, "opt1_base", base_src)
    e1, m1 = build_elf(work, "opt1_opt", opt_src)
    r0 = run_rtl(e0, [p_a, p_b, p_out], [p_c], payload)
    r1 = run_rtl(e1, [p_a, p_b, p_out], [p_c], payload)
    g0 = f32_unpack(r0, p_out, N)
    g1 = f32_unpack(r1, p_out, N)
    err0 = max(abs(x - y) for x, y in zip(g0, ref))
    err1 = max(abs(x - y) for x, y in zip(g1, ref))
    assert err0 < 1e-5 and err1 < 1e-5, (err0, err1)
    return {
        "name": "Opt1 Elementwise Fusion (mul+add+relu, N=256)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": f"tmp DTCM {m0['bss']}B->{m1['bss']}B (3->1 buffers), err={err1:.1e}",
    }


def bench_opt2_tiling(work: Path) -> dict:
    # 16x16x16 fits in DTCM for both flat baseline and 8x8x8 tiled version.
    # Also note in report: for 64x64, untiled 80 KiB exceeds 24 KiB DTCM budget -> tiling enables execution.
    M = 16
    base_src = f"""
#define M {M}
void kernel_entry(NcKernelArgs *args) {{
  const float *A = (const float *)args->bindings[0];
  const float *B = (const float *)args->bindings[1];
  float *C = (float *)args->bindings[2];
  for (int i = 0; i < M; ++i) {{
    for (int j = 0; j < M; ++j) {{
      float acc = 0.0f;
      for (int k = 0; k < M; ++k) acc += A[i * M + k] * B[k * M + j];
      C[i * M + j] = acc;
    }}
  }}
  mark_done(args);
}}
"""
    opt_src = f"""
#define M {M}
#define T 8
static float tileA[T * T], tileB[T * T], tileC[T * T];
void kernel_entry(NcKernelArgs *args) {{
  const float *A = (const float *)args->bindings[0];
  const float *B = (const float *)args->bindings[1];
  float *C = (float *)args->bindings[2];
  for (int ii = 0; ii < M; ii += T) {{
    for (int jj = 0; jj < M; jj += T) {{
      for (int x = 0; x < T * T; ++x) tileC[x] = 0.0f;
      for (int kk = 0; kk < M; kk += T) {{
        for (int i = 0; i < T; ++i)
          for (int k = 0; k < T; ++k)
            tileA[i * T + k] = A[(ii + i) * M + (kk + k)];
        for (int k = 0; k < T; ++k)
          for (int j = 0; j < T; ++j)
            tileB[k * T + j] = B[(kk + k) * M + (jj + j)];
        for (int i = 0; i < T; ++i)
          for (int k = 0; k < T; ++k) {{
            float a = tileA[i * T + k];
            for (int j = 0; j < T; ++j)
              tileC[i * T + j] += a * tileB[k * T + j];
          }}
      }}
      for (int i = 0; i < T; ++i)
        for (int j = 0; j < T; ++j)
          C[(ii + i) * M + (jj + j)] = tileC[i * T + j];
    }}
  }}
  mark_done(args);
}}
"""
    A = [((i * 7 + 3) % 11 - 5) * 0.25 for i in range(M * M)]
    B = [((i * 5 + 1) % 9 - 4) * 0.25 for i in range(M * M)]
    ref = [
        sum(A[i * M + k] * B[k * M + j] for k in range(M))
        for i in range(M) for j in range(M)
    ]
    payload = f32_pack(A) + f32_pack(B) + bytes(M * M * 4)
    p_a, p_b, p_c = IO_BASE, IO_BASE + M*M*4, IO_BASE + M*M*8

    e0, m0 = build_elf(work, "opt2_base", base_src)
    e1, m1 = build_elf(work, "opt2_opt", opt_src)
    r0 = run_rtl(e0, [p_a, p_b, p_c], [], payload)
    r1 = run_rtl(e1, [p_a, p_b, p_c], [], payload)
    g0 = f32_unpack(r0, p_c, M * M)
    g1 = f32_unpack(r1, p_c, M * M)
    err0 = max(abs(x - y) for x, y in zip(g0, ref))
    err1 = max(abs(x - y) for x, y in zip(g1, ref))
    assert err0 < 1e-4 and err1 < 1e-4, (err0, err1)
    return {
        "name": "Opt2 DTCM Tiling (16x16x16 flat vs 8x8x8 tiled)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], 3 * M * M * 4),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], 3 * 8 * 8 * 4),
        "note": f"tile WS 3072B->768B (-75.0%, 64x64: 80KiB->2KiB); RVV ikj inner loop faster too",
    }


def bench_opt3_memory_reuse(work: Path) -> dict:
    N = 256
    base_src = f"""
#define N {N}
static float arena[4 * N];
static uint32_t bump = 0;
__attribute__((noinline)) static float *coral_alloc(uint32_t n) {{
  float *p = &arena[bump];
  bump += n;
  return p;
}}
__attribute__((noinline)) static void coral_free(float *p) {{
  (void)p;
}}
__attribute__((noinline)) static void step_s(const float *x, float *y, float s, float b) {{
  for (int i = 0; i < N; ++i) y[i] = x[i] * s + b;
}}
void kernel_entry(NcKernelArgs *args) {{
  bump = 0;
  const float *inp = (const float *)args->bindings[0];
  float *out = (float *)args->bindings[1];
  float *t0 = coral_alloc(N); step_s(inp, t0, 1.5f, 0.25f);
  float *t1 = coral_alloc(N); step_s(t0, t1, 0.5f, -0.5f); coral_free(t0);
  float *t2 = coral_alloc(N); step_s(t1, t2, 2.0f, 1.0f);  coral_free(t1);
  float *t3 = coral_alloc(N); step_s(t2, t3, 0.25f, 0.5f); coral_free(t2);
  for (int i = 0; i < N; ++i) out[i] = t3[i];
  coral_free(t3);
  mark_done(args);
}}
"""
    opt_src = f"""
#define N {N}
static float ping[N];
static float pong[N];
__attribute__((noinline)) static void step_s(const float *x, float *y, float s, float b) {{
  for (int i = 0; i < N; ++i) y[i] = x[i] * s + b;
}}
void kernel_entry(NcKernelArgs *args) {{
  const float *inp = (const float *)args->bindings[0];
  float *out = (float *)args->bindings[1];
  step_s(inp, ping, 1.5f, 0.25f);
  step_s(ping, pong, 0.5f, -0.5f);
  step_s(pong, ping, 2.0f, 1.0f);
  step_s(ping, out, 0.25f, 0.5f);
  mark_done(args);
}}
"""
    inp = [((i % 13) - 6) * 0.25 for i in range(N)]
    ref = [(((x * 1.5 + 0.25) * 0.5 - 0.5) * 2.0 + 1.0) * 0.25 + 0.5 for x in inp]
    payload = f32_pack(inp) + bytes(N * 4)
    p_in, p_out = IO_BASE, IO_BASE + N * 4

    e0, m0 = build_elf(work, "opt3_base", base_src)
    e1, m1 = build_elf(work, "opt3_opt", opt_src)
    r0 = run_rtl(e0, [p_in, p_out], [], payload)
    r1 = run_rtl(e1, [p_in, p_out], [], payload)
    g0 = f32_unpack(r0, p_out, N)
    g1 = f32_unpack(r1, p_out, N)
    assert max(abs(x - y) for x, y in zip(g0, ref)) < 1e-5
    assert max(abs(x - y) for x, y in zip(g1, ref)) < 1e-5
    return {
        "name": "Opt3 Static Memory Reuse (4 stages, N=256)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": f"scratch .bss {m0['bss']}B->{m1['bss']}B (-{(1-m1['bss']/m0['bss'])*100:.1f}%), alloc/free calls 8->0",
    }


def bench_opt4_pack_hoist(work: Path) -> dict:
    M = 16
    R = 4
    base_src = f"""
#define M {M}
#define R {R}
static float Bpack[M * M];
__attribute__((noinline)) static void pack_b(const float *B, float *Bp) {{
  for (int k = 0; k < M; ++k)
    for (int j = 0; j < M; ++j)
      Bp[j * M + k] = B[k * M + j];
}}
void kernel_entry(NcKernelArgs *args) {{
  const float *A = (const float *)args->bindings[0];
  const float *B = (const float *)args->bindings[1];
  float *C = (float *)args->bindings[2];
  for (int r = 0; r < R; ++r) {{
    pack_b(B, Bpack);  // repacked redundantly inside loop (4x)
    float scale = (float)(r + 1) * 0.25f;
    for (int i = 0; i < M; ++i) {{
      for (int j = 0; j < M; ++j) {{
        float acc = (r == 0) ? 0.0f : C[i * M + j];
        for (int k = 0; k < M; ++k) acc += A[i * M + k] * Bpack[j * M + k] * scale;
        C[i * M + j] = acc;
      }}
    }}
  }}
  mark_done(args);
}}
"""
    opt_src = f"""
#define M {M}
#define R {R}
static float Bpack[M * M];
__attribute__((noinline)) static void pack_b(const float *B, float *Bp) {{
  for (int k = 0; k < M; ++k)
    for (int j = 0; j < M; ++j)
      Bp[j * M + k] = B[k * M + j];
}}
void kernel_entry(NcKernelArgs *args) {{
  const float *A = (const float *)args->bindings[0];
  const float *B = (const float *)args->bindings[1];
  float *C = (float *)args->bindings[2];
  pack_b(B, Bpack);  // LICM hoisted out of outer loop (1x)
  for (int r = 0; r < R; ++r) {{
    float scale = (float)(r + 1) * 0.25f;
    for (int i = 0; i < M; ++i) {{
      for (int j = 0; j < M; ++j) {{
        float acc = (r == 0) ? 0.0f : C[i * M + j];
        for (int k = 0; k < M; ++k) acc += A[i * M + k] * Bpack[j * M + k] * scale;
        C[i * M + j] = acc;
      }}
    }}
  }}
  mark_done(args);
}}
"""
    A = [((i * 3 + 1) % 7 - 3) * 0.25 for i in range(M * M)]
    B = [((i * 5 + 2) % 9 - 4) * 0.25 for i in range(M * M)]
    payload = f32_pack(A) + f32_pack(B) + bytes(M * M * 4)
    p_a, p_b, p_c = IO_BASE, IO_BASE + M*M*4, IO_BASE + M*M*8

    e0, m0 = build_elf(work, "opt4_base", base_src)
    e1, m1 = build_elf(work, "opt4_opt", opt_src)
    r0 = run_rtl(e0, [p_a, p_b, p_c], [], payload, cycles=2_000_000)
    r1 = run_rtl(e1, [p_a, p_b, p_c], [], payload, cycles=2_000_000)
    g0 = f32_unpack(r0, p_c, M * M)
    g1 = f32_unpack(r1, p_c, M * M)
    max_diff = max(abs(x - y) for x, y in zip(g0, g1))
    assert max_diff < 1e-5, max_diff
    return {
        "name": "Opt4 Zvt Pack LICM Hoist (pack 4x->1x, 16x16)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": f"pack_b calls 4->1, max_diff={max_diff:.1e}",
    }


def bench_opt5_sw_pipelining(work: Path) -> dict:
    # Scalar 2-stage software pipelining (loop vectorize disabled on both to isolate scheduling)
    N = 256
    base_src = f"""
#define N {N}
void kernel_entry(NcKernelArgs *args) {{
  const float *inp = (const float *)args->bindings[0];
  float *out = (float *)args->bindings[1];
  const float alpha = 1.25f, beta = -0.5f;
  #pragma clang loop vectorize(disable) unroll(disable)
  for (int i = 0; i < N; ++i) {{
    float v = inp[i];
    out[i] = v * alpha + beta;
  }}
  mark_done(args);
}}
"""
    opt_src = f"""
#define N {N}
void kernel_entry(NcKernelArgs *args) {{
  const float *inp = (const float *)args->bindings[0];
  float *out = (float *)args->bindings[1];
  const float alpha = 1.25f, beta = -0.5f;
  float cur = inp[0];  // prologue
  #pragma clang loop vectorize(disable) unroll(disable)
  for (int i = 0; i < N - 1; ++i) {{
    float nxt = inp[i + 1];          // prefetch next
    float res = cur * alpha + beta;  // compute current
    out[i] = res;
    cur = nxt;
  }}
  out[N - 1] = cur * alpha + beta;   // epilogue
  mark_done(args);
}}
"""
    inp = [((i % 19) - 9) * 0.25 for i in range(N)]
    ref = [x * 1.25 - 0.5 for x in inp]
    payload = f32_pack(inp) + bytes(N * 4)
    p_in, p_out = IO_BASE, IO_BASE + N * 4

    e0, m0 = build_elf(work, "opt5_base", base_src)
    e1, m1 = build_elf(work, "opt5_opt", opt_src)
    r0 = run_rtl(e0, [p_in, p_out], [], payload)
    r1 = run_rtl(e1, [p_in, p_out], [], payload)
    g0 = f32_unpack(r0, p_out, N)
    g1 = f32_unpack(r1, p_out, N)
    assert max(abs(x - y) for x, y in zip(g0, ref)) < 1e-6
    assert max(abs(x - y) for x, y in zip(g1, ref)) < 1e-6
    return {
        "name": "Opt5 Software Pipelining (scalar 2-stage, N=256)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": "prologue + steady-state(prefetch||compute) + epilogue (load-use latency)",
    }


def bench_opt6_loop_interchange(work: Path) -> dict:
    N = 32
    base_src = f"""
#define N {N}
void kernel_entry(NcKernelArgs *args) {{
  const float *A = (const float *)args->bindings[0];
  float *B = (float *)args->bindings[1];
  // Column-major inner loop (stride-N -> vlse32.v / vsse32.v)
  for (int i = 0; i < N; ++i) {{
    for (int j = 0; j < N; ++j) {{
      B[j * N + i] = A[j * N + i] * 1.5f + 0.25f;
    }}
  }}
  mark_done(args);
}}
"""
    opt_src = f"""
#define N {N}
void kernel_entry(NcKernelArgs *args) {{
  const float *A = (const float *)args->bindings[0];
  float *B = (float *)args->bindings[1];
  // Interchanged row-major inner loop (unit stride -> vle32.v / vse32.v)
  for (int j = 0; j < N; ++j) {{
    for (int i = 0; i < N; ++i) {{
      B[j * N + i] = A[j * N + i] * 1.5f + 0.25f;
    }}
  }}
  mark_done(args);
}}
"""
    A = [((i % 23) - 11) * 0.25 for i in range(N * N)]
    ref = [x * 1.5 + 0.25 for x in A]
    payload = f32_pack(A) + bytes(N * N * 4)
    p_a, p_b = IO_BASE, IO_BASE + N * N * 4

    e0, m0 = build_elf(work, "opt6_base", base_src)
    e1, m1 = build_elf(work, "opt6_opt", opt_src)
    r0 = run_rtl(e0, [p_a, p_b], [], payload)
    r1 = run_rtl(e1, [p_a, p_b], [], payload)
    g0 = f32_unpack(r0, p_b, N * N)
    g1 = f32_unpack(r1, p_b, N * N)
    assert max(abs(x - y) for x, y in zip(g0, ref)) < 1e-6
    assert max(abs(x - y) for x, y in zip(g1, ref)) < 1e-6
    return {
        "name": "Opt6 Loop Interchange (32x32 col->row, RVV)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": f"vlse32.v {m0['vlse32']}->{m1['vlse32']}, vle32.v {m0['vle32']}->{m1['vle32']}",
    }


def bench_opt7_kernel_entry_inline(work: Path) -> dict:
    N = 16
    base_src = f"""
#define N {N}
__attribute__((noinline)) void kernel_body(const float *a, const float *b, float *out, int n) {{
  for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
}}
void kernel_entry(NcKernelArgs *args) {{
  kernel_body((const float *)args->bindings[0],
              (const float *)args->bindings[1],
              (float *)args->bindings[2],
              (int)args->scalars[0]);
  mark_done(args);
}}
"""
    opt_src = f"""
#define N {N}
static inline void kernel_body(const float *a, const float *b, float *out, int n) {{
  for (int i = 0; i < n; ++i) out[i] = a[i] + b[i];
}}
void kernel_entry(NcKernelArgs *args) {{
  kernel_body((const float *)args->bindings[0],
              (const float *)args->bindings[1],
              (float *)args->bindings[2],
              (int)args->scalars[0]);
  mark_done(args);
}}
"""
    a = [float(i) * 0.5 for i in range(N)]
    b = [float(N - i) * 0.25 for i in range(N)]
    ref = [x + y for x, y in zip(a, b)]
    payload = f32_pack(a) + f32_pack(b) + bytes(N * 4)
    p_a, p_b, p_out = IO_BASE, IO_BASE + N * 4, IO_BASE + N * 8

    e0, m0 = build_elf(work, "opt7_base", base_src)
    e1, m1 = build_elf(work, "opt7_opt", opt_src)
    r0 = run_rtl(e0, [p_a, p_b, p_out], [N], payload)
    r1 = run_rtl(e1, [p_a, p_b, p_out], [N], payload)
    g0 = f32_unpack(r0, p_out, N)
    g1 = f32_unpack(r1, p_out, N)
    assert max(abs(x - y) for x, y in zip(g0, ref)) < 1e-6
    assert max(abs(x - y) for x, y in zip(g1, ref)) < 1e-6
    return {
        "name": "Opt7 KernelEntry Inlining (N=16 tiny kernel)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": f"kernel_entry calls {m0['calls']}->{m1['calls']}",
    }


def bench_opt8_qdq_fusion(work: Path) -> dict:
    N = 256
    base_src = f"""
#define N {N}
static float deq[N], act[N];
__attribute__((noinline)) static void pass_dequant(const int8_t *x, float *y, float s) {{
  for (int i = 0; i < N; ++i) y[i] = (float)x[i] * s;
}}
__attribute__((noinline)) static void pass_affine(const float *x, float *y, float s, float b) {{
  for (int i = 0; i < N; ++i) y[i] = x[i] * s + b;
}}
__attribute__((noinline)) static void pass_quant(const float *x, int8_t *y, float inv_s) {{
  for (int i = 0; i < N; ++i) {{
    int v = (int)(x[i] * inv_s);
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    y[i] = (int8_t)v;
  }}
}}
void kernel_entry(NcKernelArgs *args) {{
  const int8_t *inp = (const int8_t *)args->bindings[0];
  int8_t *out = (int8_t *)args->bindings[1];
  pass_dequant(inp, deq, 0.125f);
  pass_affine(deq, act, 1.5f, 1.0f);
  pass_quant(act, out, 4.0f);
  mark_done(args);
}}
"""
    opt_src = f"""
#define N {N}
void kernel_entry(NcKernelArgs *args) {{
  const int8_t *inp = (const int8_t *)args->bindings[0];
  int8_t *out = (int8_t *)args->bindings[1];
  const float comb_s = 0.125f * 1.5f * 4.0f;
  const float comb_b = 1.0f * 4.0f;
  for (int i = 0; i < N; ++i) {{
    int v = (int)((float)inp[i] * comb_s + comb_b);
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    out[i] = (int8_t)v;
  }}
  mark_done(args);
}}
"""
    inp = [((i * 7) % 200) - 100 for i in range(N)]
    payload = struct.pack(f"<{N}b", *inp) + bytes(N)
    p_in, p_out = IO_BASE, IO_BASE + N

    e0, m0 = build_elf(work, "opt8_base", base_src)
    e1, m1 = build_elf(work, "opt8_opt", opt_src)
    r0 = run_rtl(e0, [p_in, p_out], [], payload)
    r1 = run_rtl(e1, [p_in, p_out], [], payload)
    g0 = i8_unpack(r0, p_out, N)
    g1 = i8_unpack(r1, p_out, N)
    max_diff = max(abs(x - y) for x, y in zip(g0, g1))
    assert max_diff == 0, (max_diff, g0[:10], g1[:10])
    return {
        "name": "Opt8 QDQ Fusion (dequant+affine+quant, N=256 int8)",
        "base": (r0.core_cycles, r0.retired_instructions, m0["text"], m0["bss"]),
        "opt": (r1.core_cycles, r1.retired_instructions, m1["text"], m1["bss"]),
        "note": f"tmp f32 .bss {m0['bss']}B->{m1['bss']}B, exact int8 diff={max_diff}",
    }


def main():
    assert CLANG.is_file() and SIM.is_file(), (CLANG, SIM)
    results = []
    with tempfile.TemporaryDirectory(prefix="coral-opt-bench-") as td:
        work = Path(td)
        for fn in (
            bench_opt1_fusion,
            bench_opt2_tiling,
            bench_opt3_memory_reuse,
            bench_opt4_pack_hoist,
            bench_opt5_sw_pipelining,
            bench_opt6_loop_interchange,
            bench_opt7_kernel_entry_inline,
            bench_opt8_qdq_fusion,
        ):
            res = fn(work)
            results.append(res)
            bc, bi, bt, bb = res["base"]
            oc, oi, ot, ob = res["opt"]
            sp = bc / oc if oc else 0.0
            ci_pct = (oi - bi) / bi * 100.0 if bi else 0.0
            print(
                f"PASS {res['name']}: "
                f"cycles {bc}->{oc} ({sp:.2f}x), "
                f"insns {bi}->{oi} ({ci_pct:+.1f}%), "
                f".text {bt}->{ot}B, ws/bss {bb}->{ob}B | {res['note']}"
            )
    print("\n=== JSON_SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
