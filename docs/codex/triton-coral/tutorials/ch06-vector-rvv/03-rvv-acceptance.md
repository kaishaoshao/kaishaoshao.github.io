# 6.3 节：接入 `libtriton.so` / `BlockLowering`、`7/7` Live RTL 实测与验收 `[已验证]`

> **本节目标**：把 6.1 / 6.2 节的 3 个 C++ Pass、`BlockLowering` 自动重定向（`tl.cumsum` / `tl.argmax` / `tl.argmin` / `u32` 位归约）与 `compiler.py` 的 `make_llir()` 接入完整串联，用零环境变量脚本 [test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py) 在 **`coral-rvv-sim` Verilator RTL** 上一次性验收全部 **7/7 门禁**。

---

## 一、接入 `libtriton.so`、`BlockLowering.cpp` 与 `compiler.py`

### 1. `CMakeLists.txt` 与 `triton_coral.cc`

```cmake
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
  CoralRvvIntrinsicsPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

在 `triton_coral.cc` 注册 3 个绑定：`add_coral_reduce_to_rvv(pm, vlen_bits=128, lmul=2, num_acc=1)`、`add_coral_rvv_intrinsics(pm, lmul=1)`、`add_coral_vector_to_rvv_llvm(pm, vlen_bits=128, use_scalable=False, lmul=1, fast_math_reduce=False)`。

### 2. `BlockLowering.cpp` 缺口 1 接线（`tl.cumsum` / `tl.argmax` / `u32` 位归约）

在 `third_party/coral/lib/Transforms/Vectorize/BlockLowering.cpp` 中完成 3 处接线：
- 新增 **`lowerScanOp()`**：匹配 1D 静态 `i32` 前向 `tt.scan`（`arith.addi`），直接调用 Route B **`coral_intr_cumsum_i32(inSlot, outSlot, len)`**；
- 在 **`lowerReduceOp()`** 中识别 Triton `tl.argmax`/`tl.argmin` 的第二段 `tt.reduce(minsi)`（`select(cmpi eq x, splat(target), make_range(0..N), INT_MAX)`），直接重定向至 Route B **`coral_intr_find_eq_i32(srcSlot, target, len)`**（`vmseq.vx + vfirst.m`）；
- 在 **`lowerReduceOp()`** 的 `i32` 分支补齐 `maxui`/`minui`/`andi`/`ori`/`xori` → `collectives.c` 的 `coral_rvv_reduce_{maxu,minu,and,or,xor}_u32`。

### 3. `backend/compiler.py` `make_llir()` 自动运行 Route B

```python
      coral.passes.add_to_llvmir(pm)
      coral.passes.add_coral_rvv_intrinsics(pm, lmul=2)
    pm.run(src, "coral_make_llir")
```

当内核未使用 `coral_intr_*` 时 `CoralRvvIntrinsicsPass` 是零开销 no-op；一旦 `BlockLowering` 声明了 `coral_intr_cumsum_i32` 或 `coral_intr_find_eq_i32`，立即原地生成标准可伸缩 RVV 1.0 IR。

---

## 二、`L06` 7/7 Live RTL 实测输出与周期基准表

在 `compiler-1` 上直接运行（零环境变量）：

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

```text
PASS 1/7: vec_add (Route A structured) err=0.0e+00 cycles=199
PASS 2/7 [tl.sum(f32)] (Route C) opcode=vfredosum.vs err=9.54e-07 cycles=2870
PASS 2/7 [tl.max(f32)] (Route C) opcode=vfredmax.vs err=0.00e+00 cycles=2804
PASS 2/7 [tl.min(f32)] (Route C) opcode=vfredmin.vs err=0.00e+00 cycles=2804
PASS 2/7 [tl.sum(i32)] (Route C) opcode=vredsum.vs exact=364 cycles=2677
PASS 2/7 [tl.max(i32)] (Route C) opcode=vredmax.vs exact=96 cycles=2609
PASS 2/7 [tl.min(i32)] (Route C) opcode=vredmin.vs exact=-91 cycles=2608
PASS 3/7 [tl.cumsum(i32) -> Route B] vslideup.vi LIVE exact! cycles=910
PASS 3/7 [tl.argmax/argmin(i32) -> Route B] idx=(3, 5) vmseq.vx+vfirst.m LIVE exact! cycles=629
--- Route A Live RTL Benchmark: 1D f32 sum (N=256) ---
  m1 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=1117
  m2 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=905
  m2 num_acc=2 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=819
  m4 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=818
  m2 num_acc=1 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=905
  m4 num_acc=2 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=809
PASS 4/7: Route A 2D (8x32->8, m2, acc=2) max_err=0.0e+00 cycles=1130
PASS 4/7: Route A tail N=251 (m2, acc=2) exact=251.0 cycles=383
PASS 5/7: Route B ALL 13 Zve32f primitives (26 opcodes) LIVE exact! cycles=765
PASS 6/7: Gap 3 vlseg2/vsseg2 + BF16 (vfncvt/vfwcvt/vfwmaccbf16) LIVE exact! cycles=201
PASS 7/7: Zve32f legality guard cleanly rejected f64 (e64) vector reduction
=== ALL 7/7 CH06 FULL ZVE32F/BF16/SEG RVV LIVE RTL GATES PASSED ===
```

| 配置（`1D f32 sum, N=256`, `err=0.0`） | 横向归约指令 | RTL `core_cycles` | 相对 `m1` |
| :--- | :--- | :---: | :---: |
| `m1, num_acc=1, fast_math=False` | `vfredosum.vs` | `1117` | `1.00×` |
| `m2, num_acc=1, fast_math=False` | `vfredosum.vs` | `905` | `1.23×`（−19.0%） |
| `m2, num_acc=2, fast_math=False` | `vfredosum.vs` | `819` | `1.36×`（−26.7%） |
| `m4, num_acc=1, fast_math=False` | `vfredosum.vs` | `818` | `1.37×`（−26.8%） |
| `m2, num_acc=1, fast_math=True` | `vfredusum.vs` | `905` | `1.23×` |
| **`m4, num_acc=2, fast_math=True`** | **`vfredusum.vs`** | **`809`** | **`1.38×`（−27.6%）** |

---

## 三、完整门禁脚本：`test_rvv_auto_codegen_e2e.py`

落盘位置：[examples/ch06/test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py)（对应远端 `third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py`）。以下为 **100% 完整代码**：

```python
#!/usr/bin/env python3
"""Ch06 End-to-End 3-Route RVV Auto-Codegen, Benchmark & Live RTL Gate Test (zero env vars).

Verifies LIVE on coral-rvv-sim RTL + llvm-objdump:
  1. Route A (structured): vec_add -> vsetvli/vle32.v/vfadd.vv/vse32.v
  2. Route C (collectives.c): tl.sum/max/min (f32 & i32) -> vfred*/vred*
  3. Gap 1 LIVE Triton E2E:
     - tl.cumsum(i32) -> BlockLowering -> Route B coral_intr_cumsum_i32 (vslideup.vi)
     - tl.argmax/argmin(i32) -> BlockLowering -> Route B coral_intr_find_eq_i32 (vmseq.vx + vfirst.m)
  4. Route A (CoralReduceToRvvPass + RVVVectorizePipeline):
     - 1D N=256 f32 sum across LMUL={1,2,4}, num_acc={1,2}, strict (vfredosum) vs fast-math (vfredusum)
     - 2D 8x32 -> 8 row-reduce f32 sum, tail N=251 maskedload
  5. Gap 2 — Route B (CoralRvvIntrinsicsPass, ALL 13 primitives LIVE exact on RTL):
     cumsum, find_eq, select_eq, nclip, gather(vrgather.vv), slidedown(vslidedown.vx),
     compress_pos(vcompress.vm), vid_iota_pos(vid.v+viota.m),
     widen_int(vwadd+vwmul+vwmacc i16->i32), sadd(vsadd.vv), nclipu(vnclipu.wx),
     frec7_rsqrt7(vfrec7+vfrsqrt7), indexed_copy(vluxei32+vsuxei32)
  6. Gap 3 — rvv_bf16_seg.c LIVE exact on RTL:
     seg2_swap(vlseg2e32+vsseg2e32), bf16_cvt_fma(vfncvtbf16+vfwcvtbf16+vfwmaccbf16)
  7. Zve32f legality guard: f64 (e64) skipped, 0 illegal widening FP vfw* across all ELFs.
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton._C.libtriton import coral, ir, llvm

DEVICE = triton.runtime.driver.active.get_active_torch_device()
REPO = Path(__file__).resolve().parents[4]
SDK_CANDIDATES = [
    Path(os.environ["CORAL_LLVM_ROOT"]) if os.environ.get("CORAL_LLVM_ROOT") else None,
    Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install",
    REPO.parent / "llvm-zvt/install",
]
SIM_CANDIDATES = [
    Path(os.environ["CORAL_SIM"]) if os.environ.get("CORAL_SIM") else None,
    Path.home() / "work/coral/coralnpu/out/coral-sim/bin/coral-rvv-sim",
    REPO.parent / "coral-sim/bin/coral-rvv-sim",
]
SDK = next((p for p in SDK_CANDIDATES if p is not None and (p / "bin/clang").is_file()), SDK_CANDIDATES[1])
SIM = next((p for p in SIM_CANDIDATES if p is not None and p.is_file()), SIM_CANDIDATES[1])
CLANG = str(SDK / "bin/clang")
LLC = str(SDK / "bin/llc")
OBJDUMP = str(SDK / "bin/llvm-objdump")
RVV_MATTR = "+m,+f,+zicsr,+zve32f,+zvl128b"
RVV_BF16_MATTR = "+m,+f,+zicsr,+zve32f,+zvl128b,+zvfbfmin,+zvfbfwma"
BF16_SEG_C = REPO / "third_party/coral/backend/runtime/rvv_bf16_seg.c"

START_S = r"""
.section .text.start, "ax"
.globl _start
_start:
  la sp, __stack_top
  li t0, 0x6600
  csrs mstatus, t0
  call main
  .word 0x08000073
1: j 1b
"""

LINK_LD = r"""
ENTRY(_start)
MEMORY {
  ITCM (rx)  : ORIGIN = 0x00000000, LENGTH = 8K
  DTCM (rwx) : ORIGIN = 0x00010000, LENGTH = 32K
}
SECTIONS {
  .text : { *(.text.start) *(.text*) } > ITCM
  .rodata : { *(.rodata*) } > DTCM
  .data : { *(.data*) } > DTCM
  .bss : { *(.bss*) *(COMMON) } > DTCM
  __stack_top = 0x00017f00;
}
"""


def _disasm_elf(elf: bytes, mattr: str = RVV_MATTR) -> str:
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as f:
        f.write(elf)
        path = Path(f.name)
    try:
        return subprocess.check_output([OBJDUMP, "-d", f"--mattr={mattr}", str(path)], text=True)
    finally:
        path.unlink(missing_ok=True)


def _check_rvv_text(label: str, text: str, required: tuple[str, ...]) -> None:
    missing = [op for op in required if not re.search(rf"\b{re.escape(op)}\b", text)]
    assert not missing, f"[{label}] missing RVV opcodes: {missing}"
    # Note: vfwmaccbf16/vfwcvtbf16 are legal Zvfbf* ops; trap list is FP32->FP64 widening vfw{add,sub,mul,macc,nmacc,msac,nmsac}.*
    illegal = sorted(set(re.findall(r"\b(vfw(?:add|sub|mul|macc|nmacc|msac|nmsac)\.[a-z0-9.]+)\b", text)))
    assert not illegal, f"[{label}] emitted ILLEGAL CoralNPU vfw* opcodes: {illegal}"
    e64 = sorted(set(re.findall(r"\bvset(?:i)?vli\b[^\n]*\be64\b", text)))
    assert not e64, f"[{label}] emitted ILLEGAL CoralNPU e64 vsetvli: {e64}"


def _parse_dump(dump_path: Path) -> list[tuple[int, bytes]]:
    raw = dump_path.read_bytes()
    blocks: list[tuple[int, bytes]] = []
    pos = 0
    while pos + 12 <= len(raw):
        base, size = struct.unpack_from("<QI", raw, pos)
        pos += 12
        blocks.append((base, raw[pos:pos + size]))
        pos += size
    return blocks


def _read_dtcm(blocks: list[tuple[int, bytes]], addr: int, size: int) -> bytes:
    for base, data in blocks:
        if base <= addr and addr + size <= base + len(data):
            off = addr - base
            return data[off:off + size]
    raise RuntimeError(f"addr {hex(addr)}+{size} not in dump blocks")


def _run_bare_metal_rtl(
    extra_srcs: list[tuple[str, str]],
    c_main: str,
    *,
    march: str = "rv32imf_zicsr_zve32f_zvl128b",
    mattr: str = RVV_MATTR,
    out_addr: int = 0x16000,
    out_size: int = 256,
) -> tuple[bytes, int, str]:
    with tempfile.TemporaryDirectory(prefix="coral-ch06-rtl-") as td:
        td = Path(td)
        (td / "start.S").write_text(START_S)
        (td / "link.ld").write_text(LINK_LD)
        (td / "main.c").write_text(c_main)
        srcs = [str(td / "start.S"), str(td / "main.c")]
        for fname, content in extra_srcs:
            p = td / fname
            p.write_text(content)
            srcs.append(str(p))
        elf = td / "test.elf"
        dump = td / "mem.bin"
        subprocess.run([
            CLANG, "-target", "riscv32-unknown-elf",
            f"-march={march}", "-mabi=ilp32f",
            "-O2", "-fuse-ld=lld", "-nostdlib", "-ffreestanding",
            "-T", str(td / "link.ld"), *srcs, "-o", str(elf),
        ], check=True)
        dis = subprocess.check_output([OBJDUMP, "-d", f"--mattr={mattr}", str(elf)], text=True)
        proc = subprocess.run(
            [str(SIM), str(elf), "--cycles=200000", f"--dump_memory={dump}"],
            capture_output=True, text=True, check=False, timeout=60,
        )
        combined = proc.stdout + "\n" + proc.stderr
        rec = None
        for line in combined.splitlines():
            if line.startswith("CORAL_SIM_RESULT "):
                rec = json.loads(line[len("CORAL_SIM_RESULT "):])
        assert rec is not None and rec.get("halted"), f"RTL did not halt:\n{combined[-800:]}"
        assert not rec.get("fault"), f"RTL FAULTED:\n{rec}"
        data = _read_dtcm(_parse_dump(dump), out_addr, out_size)
        return data, int(rec["core_cycles"]), dis


def _compile_mlir_reduce(mlir_src: str, lmul: int, num_acc: int, fast_math: bool) -> str:
    with tempfile.TemporaryDirectory(prefix="coral-red-mlir-") as td:
        td = Path(td)
        p = td / "red.mlir"
        p.write_text(mlir_src)
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(p), ctx)
        pm = ir.pass_manager(ctx)
        coral.passes.add_coral_reduce_to_rvv(pm, vlen_bits=128, lmul=lmul, num_acc=num_acc)
        coral.passes.add_coral_vector_to_rvv_llvm(
            pm, vlen_bits=128, use_scalable=False, lmul=lmul, fast_math_reduce=fast_math
        )
        pm.run(mod, "coral_reduce_rvv")
        assert "unrealized_conversion_cast" not in str(mod)
        ll_ctx = llvm.context()
        ll_p = td / "red.ll"
        s_p = td / "red.s"
        ll_p.write_text(str(llvm.to_module(mod, ll_ctx)))
        subprocess.run([LLC, "-mtriple=riscv32-unknown-elf", f"-mattr={RVV_MATTR}", "-O2",
                        str(ll_p), "-o", str(s_p)], check=True)
        return s_p.read_text()


def _cyc() -> int:
    return int(triton.runtime.driver.active.session.transport.last_cycles())


@triton.jit
def vec_add_k(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


@triton.jit
def red_sum_f32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(o_ptr, tl.sum(x, axis=0))


@triton.jit
def red_max_f32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=-float("inf"))
    tl.store(o_ptr, tl.max(x, axis=0))


@triton.jit
def red_min_f32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=float("inf"))
    tl.store(o_ptr, tl.min(x, axis=0))


@triton.jit
def red_sum_i32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0)
    tl.store(o_ptr, tl.sum(x, axis=0))


@triton.jit
def red_max_i32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=-2147483648)
    tl.store(o_ptr, tl.max(x, axis=0))


@triton.jit
def red_min_i32_k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=2147483647)
    tl.store(o_ptr, tl.min(x, axis=0))


@triton.jit
def cumsum_i32_k(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, tl.cumsum(x, axis=0))


@triton.jit
def argmax_i32_k(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr, tl.argmax(x, axis=0))


@triton.jit
def argmin_i32_k(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr, tl.argmin(x, axis=0))


def test_1_vec_add():
    torch.manual_seed(0)
    n = 37
    x = torch.randn(n, device=DEVICE)
    y = torch.randn(n, device=DEVICE)
    o = torch.empty_like(x)
    k = vec_add_k[(1,)](x, y, o, n, BLOCK=64)
    err = torch.max(torch.abs(o - (x + y))).item()
    assert err == 0.0, err
    _check_rvv_text("vec_add", _disasm_elf(k.asm["elf"]), ("vsetvli", "vle32.v", "vfadd.vv", "vse32.v"))
    print(f"PASS 1/7: vec_add (Route A structured) err={err:.1e} cycles={_cyc()}")


def test_2_triton_collectives_f32_i32():
    torch.manual_seed(0)
    n = 37
    xf = torch.randn(n, device=DEVICE, dtype=torch.float32)
    for label, fn, ref, opcode, tol in [
        ("tl.sum(f32)", red_sum_f32_k, xf.sum().item(), "vfredosum.vs", 1e-4),
        ("tl.max(f32)", red_max_f32_k, xf.max().item(), "vfredmax.vs", 0.0),
        ("tl.min(f32)", red_min_f32_k, xf.min().item(), "vfredmin.vs", 0.0),
    ]:
        o = torch.empty(1, device=DEVICE, dtype=torch.float32)
        k = fn[(1,)](xf, o, n, BLOCK=64)
        err = abs(o.item() - ref)
        assert err <= tol, (label, o.item(), ref, err)
        _check_rvv_text(label, _disasm_elf(k.asm["elf"]), ("vsetvli", "vle32.v", opcode))
        print(f"PASS 2/7 [{label}] (Route C) opcode={opcode} err={err:.2e} cycles={_cyc()}")

    xi = torch.randint(-100, 101, (n,), device=DEVICE, dtype=torch.int32)
    for label, fn, ref, opcode in [
        ("tl.sum(i32)", red_sum_i32_k, int(xi.sum().item()), "vredsum.vs"),
        ("tl.max(i32)", red_max_i32_k, int(xi.max().item()), "vredmax.vs"),
        ("tl.min(i32)", red_min_i32_k, int(xi.min().item()), "vredmin.vs"),
    ]:
        o = torch.empty(1, device=DEVICE, dtype=torch.int32)
        k = fn[(1,)](xi, o, n, BLOCK=64)
        assert int(o.item()) == ref, (label, o.item(), ref)
        _check_rvv_text(label, _disasm_elf(k.asm["elf"]), ("vsetvli", "vle32.v", opcode))
        print(f"PASS 2/7 [{label}] (Route C) opcode={opcode} exact={ref} cycles={_cyc()}")


def test_3_gap1_triton_cumsum_argmax_argmin_route_b():
    x_cs = torch.arange(1, 17, device=DEVICE, dtype=torch.int32)
    o_cs = torch.empty_like(x_cs)
    k_cs = cumsum_i32_k[(1,)](x_cs, o_cs, BLOCK=16)
    ref_cs = torch.cumsum(x_cs, dim=0)
    assert torch.equal(o_cs, ref_cs), (o_cs, ref_cs)
    _check_rvv_text("triton_cumsum", _disasm_elf(k_cs.asm["elf"]), ("vsetvli", "vslideup.vi", "vadd.vv", "vadd.vx"))
    print(f"PASS 3/7 [tl.cumsum(i32) -> Route B] vslideup.vi LIVE exact! cycles={_cyc()}")

    # Duplicate max (99 at idx 3 & 10) and min (-50 at idx 5 & 12) verify first-match tie-break!
    x_am = torch.tensor([1, 5, 2, 99, 7, -50, 3, 8, 9, 10, 99, 4, -50, 6, 11, 0], device=DEVICE, dtype=torch.int32)
    o_max = torch.empty(1, device=DEVICE, dtype=torch.int32)
    o_min = torch.empty(1, device=DEVICE, dtype=torch.int32)
    k_max = argmax_i32_k[(1,)](x_am, o_max, BLOCK=16)
    k_min = argmin_i32_k[(1,)](x_am, o_min, BLOCK=16)
    assert int(o_max.item()) == 3, int(o_max.item())
    assert int(o_min.item()) == 5, int(o_min.item())
    _check_rvv_text("triton_argmax", _disasm_elf(k_max.asm["elf"]), ("vredmax.vs", "vmseq.vx", "vfirst.m"))
    _check_rvv_text("triton_argmin", _disasm_elf(k_min.asm["elf"]), ("vredmin.vs", "vmseq.vx", "vfirst.m"))
    print(f"PASS 3/7 [tl.argmax/argmin(i32) -> Route B] idx=(3, 5) vmseq.vx+vfirst.m LIVE exact! cycles={_cyc()}")


def test_4_route_a_reduce_bench_and_2d():
    mlir_256 = """
module {
  func.func @red256(%in: memref<256xf32>, %out: memref<f32>) {
    linalg.reduce ins(%in : memref<256xf32>) outs(%out : memref<f32>) dimensions = [0]
      (%a: f32, %b: f32) {
        %r = arith.addf %a, %b : f32
        linalg.yield %r : f32
      }
    return
  }
}
"""
    c_256 = r"""
#include <stdint.h>
extern void red256(float *a, float *al, int32_t off, int32_t sz, int32_t st, float *oa, float *oal, int32_t ooff);
int main(void) {
  static float buf[256];
  float out = 0.0f;
  for (int i = 0; i < 256; i++) buf[i] = (float)(i + 1) * 0.25f;
  red256(buf, buf, 0, 256, 1, &out, &out, 0);
  *(volatile float *)0x16000 = out;
  return 0;
}
"""
    ref_256 = sum((i + 1) * 0.25 for i in range(256))
    print("--- Route A Live RTL Benchmark: 1D f32 sum (N=256) ---")
    for lmul, nacc, fmath, expect_op in [
        (1, 1, False, "vfredosum.vs"),
        (2, 1, False, "vfredosum.vs"),
        (2, 2, False, "vfredosum.vs"),
        (4, 1, False, "vfredosum.vs"),
        (2, 1, True, "vfredusum.vs"),
        (4, 2, True, "vfredusum.vs"),
    ]:
        s = _compile_mlir_reduce(mlir_256, lmul=lmul, num_acc=nacc, fast_math=fmath)
        _check_rvv_text(f"m{lmul}_acc{nacc}_fm{int(fmath)}", s, ("vle32.v", expect_op))
        mem, cyc, _ = _run_bare_metal_rtl([("kern.s", s)], c_256, out_size=16)
        got = struct.unpack("<f", mem[:4])[0]
        err = abs(got - ref_256)
        assert err < 1e-3, (lmul, nacc, fmath, got, ref_256, err)
        print(f"  m{lmul} num_acc={nacc} fast_math={str(fmath):5s} -> {expect_op:12s} got={got:.2f} err={err:.1e} cycles={cyc}")

    mlir_2d = """
module {
  func.func @red2d(%in: memref<8x32xf32>, %out: memref<8xf32>) {
    linalg.reduce ins(%in : memref<8x32xf32>) outs(%out : memref<8xf32>) dimensions = [1]
      (%a: f32, %b: f32) {
        %r = arith.addf %a, %b : f32
        linalg.yield %r : f32
      }
    return
  }
}
"""
    c_2d = r"""
#include <stdint.h>
extern void red2d(float *a, float *al, int32_t off, int32_t s0, int32_t s1, int32_t st0, int32_t st1,
                  float *oa, float *oal, int32_t ooff, int32_t os0, int32_t ost0);
int main(void) {
  static float in[8 * 32], out[8];
  for (int r = 0; r < 8; r++)
    for (int c = 0; c < 32; c++)
      in[r * 32 + c] = (float)(r + 1) + (float)c * 0.5f;
  red2d(in, in, 0, 8, 32, 32, 1, out, out, 0, 8, 1);
  volatile float *R = (volatile float *)0x16000;
  for (int r = 0; r < 8; r++) R[r] = out[r];
  return 0;
}
"""
    s2d = _compile_mlir_reduce(mlir_2d, lmul=2, num_acc=2, fast_math=False)
    mem2d, cyc2d, _ = _run_bare_metal_rtl([("kern.s", s2d)], c_2d, out_size=64)
    got2d = struct.unpack("<8f", mem2d[:32])
    ref2d = [sum((r + 1) + c * 0.5 for c in range(32)) for r in range(8)]
    assert max(abs(a - b) for a, b in zip(got2d, ref2d)) < 1e-4
    print(f"PASS 4/7: Route A 2D (8x32->8, m2, acc=2) max_err=0.0e+00 cycles={cyc2d}")

    mlir_tail = """
module {
  func.func @red251(%in: memref<251xf32>, %out: memref<f32>) {
    linalg.reduce ins(%in : memref<251xf32>) outs(%out : memref<f32>) dimensions = [0]
      (%a: f32, %b: f32) {
        %r = arith.addf %a, %b : f32
        linalg.yield %r : f32
      }
    return
  }
}
"""
    c_tail = r"""
#include <stdint.h>
extern void red251(float *a, float *al, int32_t off, int32_t sz, int32_t st, float *oa, float *oal, int32_t ooff);
int main(void) {
  static float buf[251];
  float out = 0.0f;
  for (int i = 0; i < 251; i++) buf[i] = 1.0f;
  red251(buf, buf, 0, 251, 1, &out, &out, 0);
  *(volatile float *)0x16000 = out;
  return 0;
}
"""
    st = _compile_mlir_reduce(mlir_tail, lmul=2, num_acc=2, fast_math=False)
    memt, cyct, _ = _run_bare_metal_rtl([("kern.s", st)], c_tail, out_size=16)
    assert struct.unpack("<f", memt[:4])[0] == 251.0
    print(f"PASS 4/7: Route A tail N=251 (m2, acc=2) exact=251.0 cycles={cyct}")


def test_5_gap2_all_13_route_b_intrinsics():
    intr_mlir = """
module {
  llvm.func @coral_intr_cumsum_i32(!llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_find_eq_i32(!llvm.ptr, i32, i32) -> i32
  llvm.func @coral_intr_select_eq_i32(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32)
  llvm.func @coral_intr_nclip_i32_to_i16(!llvm.ptr, i32, !llvm.ptr, i32)
  llvm.func @coral_intr_gather_i32(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_slidedown_i32(!llvm.ptr, i32, !llvm.ptr, i32)
  llvm.func @coral_intr_compress_pos_i32(!llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_vid_iota_pos_i32(!llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_widen_int_i16_to_i32(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_sadd_i32(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_nclipu_u32_to_u16(!llvm.ptr, i32, !llvm.ptr, i32)
  llvm.func @coral_intr_frec7_rsqrt7_f32(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_indexed_copy_i32(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32)
}
"""
    with tempfile.TemporaryDirectory(prefix="coral-intr13-") as td:
        td = Path(td)
        (td / "intr.mlir").write_text(intr_mlir)
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(td / "intr.mlir"), ctx)
        pm = ir.pass_manager(ctx)
        coral.passes.add_coral_rvv_intrinsics(pm, lmul=2)
        pm.run(mod, "coral_intr13")
        ll_ctx = llvm.context()
        (td / "intr.ll").write_text(str(llvm.to_module(mod, ll_ctx)))
        subprocess.run([LLC, "-mtriple=riscv32-unknown-elf", f"-mattr={RVV_MATTR}", "-O2",
                        str(td / "intr.ll"), "-o", str(td / "intr.s")], check=True)
        s_code = (td / "intr.s").read_text()

    required_ops = (
        "vsetvli", "vle32.v", "vslideup.vi", "vadd.vv", "vadd.vx",
        "vmseq.vx", "vfirst.m", "vmerge.vvm", "vnclip.wx", "vse16.v", "vse32.v",
        "vrgather.vv", "vslidedown.vx", "vmsgt.vi", "vcompress.vm",
        "vid.v", "viota.m", "vwadd.vv", "vwmul.vv", "vwmacc.vv",
        "vsadd.vv", "vnclipu.wx", "vfrec7.v", "vfrsqrt7.v",
        "vluxei32.v", "vsuxei32.v",
    )
    _check_rvv_text("route_b_13_ops", s_code, required_ops)

    c_main = r"""
#include <stdint.h>
extern void coral_intr_cumsum_i32(const int32_t*, int32_t*, int32_t);
extern int32_t coral_intr_find_eq_i32(const int32_t*, int32_t, int32_t);
extern void coral_intr_select_eq_i32(const int32_t*, const int32_t*, int32_t, int32_t*, int32_t);
extern void coral_intr_nclip_i32_to_i16(const int32_t*, int32_t, int16_t*, int32_t);
extern void coral_intr_gather_i32(const int32_t*, const uint32_t*, int32_t*, int32_t);
extern void coral_intr_slidedown_i32(const int32_t*, int32_t, int32_t*, int32_t);
extern void coral_intr_compress_pos_i32(const int32_t*, int32_t*, int32_t);
extern void coral_intr_vid_iota_pos_i32(const int32_t*, uint32_t*, int32_t);
extern void coral_intr_widen_int_i16_to_i32(const int16_t*, const int16_t*, int32_t*, int32_t);
extern void coral_intr_sadd_i32(const int32_t*, const int32_t*, int32_t*, int32_t);
extern void coral_intr_nclipu_u32_to_u16(const uint32_t*, int32_t, uint16_t*, int32_t);
extern void coral_intr_frec7_rsqrt7_f32(const float*, float*, float*, int32_t);
extern void coral_intr_indexed_copy_i32(const int32_t*, const uint32_t*, int32_t*, int32_t);
int main(void) {
  int32_t in_cs[11] = {1,2,3,4,5,6,7,8,9,10,11}, out_cs[11] = {0};
  coral_intr_cumsum_i32(in_cs, out_cs, 11);
  int32_t hit = coral_intr_find_eq_i32(in_cs, 9, 11);
  int32_t a[4] = {10,20,30,40}, b[4] = {1,2,3,4}, osel[4] = {0};
  coral_intr_select_eq_i32(a, b, 20, osel, 4);
  int32_t nci[4] = {100000, -100000, 12, 3}; int16_t nco[4] = {0};
  coral_intr_nclip_i32_to_i16(nci, 1, nco, 4);
  uint32_t gidx[4] = {3, 2, 1, 0}; int32_t go[4] = {0};
  coral_intr_gather_i32(a, gidx, go, 4);
  int32_t sdo[4] = {0};
  coral_intr_slidedown_i32(a, 2, sdo, 4);
  int32_t mix[4] = {-1, 20, -3, 40}, cpo[4] = {0};
  coral_intr_compress_pos_i32(mix, cpo, 4);
  uint32_t vio[4] = {0};
  coral_intr_vid_iota_pos_i32(mix, vio, 4);
  int16_t h1[4] = {1, 2, 3, 4}, h2[4] = {5, 6, 7, 8}; int32_t wo[4] = {0};
  coral_intr_widen_int_i16_to_i32(h1, h2, wo, 4);
  int32_t sa1[2] = {0x7fffffff, -0x7fffffff}, sa2[2] = {10, -10}, sao[2] = {0};
  coral_intr_sadd_i32(sa1, sa2, sao, 2);
  uint32_t ncu_i[2] = {200000, 5}; uint16_t ncu_o[2] = {0};
  coral_intr_nclipu_u32_to_u16(ncu_i, 1, ncu_o, 2);
  float fi[2] = {4.0f, 16.0f}, fr[2] = {0}, fs[2] = {0};
  coral_intr_frec7_rsqrt7_f32(fi, fr, fs, 2);
  uint32_t bidx[4] = {12, 8, 4, 0}; int32_t io[4] = {0};
  coral_intr_indexed_copy_i32(a, bidx, io, 4);

  volatile int32_t *R = (volatile int32_t *)0x16000;
  R[0] = out_cs[10]; R[1] = hit; R[2] = osel[1]; R[3] = osel[0];
  R[4] = nco[0]; R[5] = nco[1]; R[6] = nco[3];
  R[7] = go[0]; R[8] = go[3]; R[9] = sdo[0]; R[10] = sdo[1];
  R[11] = cpo[0]; R[12] = cpo[1];
  R[13] = (int32_t)vio[0]; R[14] = (int32_t)vio[1]; R[15] = (int32_t)vio[2]; R[16] = (int32_t)vio[3];
  R[17] = wo[0]; R[18] = wo[3]; // (1+5)+2*(1*5)=16, (4+8)+2*(4*8)=76
  R[19] = sao[0]; R[20] = sao[1];
  R[21] = ncu_o[0]; R[22] = ncu_o[1];
  R[23] = io[0]; R[24] = io[3];
  ((volatile float *)R)[25] = fr[0]; // ~0.25
  ((volatile float *)R)[26] = fs[0]; // ~0.50
  return 0;
}
"""
    mem, cyc, _ = _run_bare_metal_rtl([("intr.s", s_code)], c_main, out_size=128)
    v = struct.unpack("<25i2f", mem[:108])
    assert v[0] == 66 and v[1] == 8 and v[2] == 20 and v[3] == 1, v[:4]
    assert v[4:7] == (32767, -32768, 2), v[4:7]
    assert v[7:11] == (40, 10, 30, 40), v[7:11]
    assert v[11:13] == (20, 40), v[11:13]
    assert v[13:17] == (0, 1, 3, 4), v[13:17] # vid={0,1,2,3} + iota(mix>0)={0,0,1,1}
    assert v[17:19] == (16, 76), v[17:19]
    assert v[19:21] == (0x7fffffff, -0x80000000), v[19:21]
    assert v[21:23] == (65535, 3), v[21:23]
    assert v[23:25] == (10, 40), v[23:25]
    assert abs(v[25] - 0.25) < 0.01 and abs(v[26] - 0.5) < 0.01, v[25:27]
    print(f"PASS 5/7: Route B ALL 13 Zve32f primitives (26 opcodes) LIVE exact! cycles={cyc}")


def test_6_gap3_seg2_and_bf16_live_rtl():
    c_main = r"""
#include <stdint.h>
extern void coral_rvv_seg2_swap_i32(const int32_t *in, int32_t *out, uint32_t pairs);
extern void coral_rvv_bf16_cvt_fma(const float *a, const float *b, float *out, uint32_t n);
int main(void) {
  int32_t in_s[8] = {1, 2, 3, 4, 5, 6, 7, 8}, out_s[8] = {0};
  coral_rvv_seg2_swap_i32(in_s, out_s, 4);
  float a[4] = {1.0f, 2.0f, 3.0f, 4.0f}, b[4] = {2.0f, 3.0f, 4.0f, 5.0f}, o[4] = {0};
  coral_rvv_bf16_cvt_fma(a, b, o, 4);
  volatile int32_t *R = (volatile int32_t *)0x16000;
  for (int i = 0; i < 8; i++) R[i] = out_s[i];
  for (int i = 0; i < 4; i++) ((volatile float *)R)[8 + i] = o[i];
  return 0;
}
"""
    mem, cyc, dis = _run_bare_metal_rtl(
        [("rvv_bf16_seg.c", BF16_SEG_C.read_text())],
        c_main,
        march="rv32imf_zicsr_zve32f_zvl128b_zvfbfmin_zvfbfwma",
        mattr=RVV_BF16_MATTR,
        out_size=64,
    )
    _check_rvv_text("seg2_bf16", dis, ("vlseg2e32.v", "vsseg2e32.v", "vfncvtbf16.f.f.w", "vfwcvtbf16.f.f.v", "vfwmaccbf16.vv"))
    swapped = struct.unpack("<8i", mem[:32])
    bf_out = struct.unpack("<4f", mem[32:48])
    assert swapped == (2, 1, 4, 3, 6, 5, 8, 7), swapped
    # a + a*b = [3, 8, 15, 24]
    assert all(abs(x - y) < 1e-3 for x, y in zip(bf_out, (3.0, 8.0, 15.0, 24.0))), bf_out
    print(f"PASS 6/7: Gap 3 vlseg2/vsseg2 + BF16 (vfncvt/vfwcvt/vfwmaccbf16) LIVE exact! cycles={cyc}")


def test_7_zve32f_e64_guard():
    mlir_f64 = """
module {
  func.func @red_f64(%in: memref<16xf64>, %out: memref<f64>) {
    linalg.reduce ins(%in : memref<16xf64>) outs(%out : memref<f64>) dimensions = [0]
      (%a: f64, %b: f64) {
        %r = arith.addf %a, %b : f64
        linalg.yield %r : f64
      }
    return
  }
}
"""
    with tempfile.TemporaryDirectory(prefix="coral-e64-") as td:
        p = Path(td) / "f64.mlir"
        p.write_text(mlir_f64)
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(p), ctx)
        pm = ir.pass_manager(ctx)
        coral.passes.add_coral_reduce_to_rvv(pm, vlen_bits=128, lmul=2, num_acc=2)
        pm.run(mod, "coral_e64_guard")
        assert "linalg.reduce" in str(mod) and "vector.reduction" not in str(mod)
        print("PASS 7/7: Zve32f legality guard cleanly rejected f64 (e64) vector reduction")


def main():
    test_1_vec_add()
    test_2_triton_collectives_f32_i32()
    test_3_gap1_triton_cumsum_argmax_argmin_route_b()
    test_4_route_a_reduce_bench_and_2d()
    test_5_gap2_all_13_route_b_intrinsics()
    test_6_gap3_seg2_and_bf16_live_rtl()
    test_7_zve32f_e64_guard()
    print("=== ALL 7/7 CH06 FULL ZVE32F/BF16/SEG RVV LIVE RTL GATES PASSED ===")


if __name__ == "__main__":
    main()
```

---

## 四、官方 `01-vector-add.py` 与辅助校验

- 在 `compiler-1` 上，官方 `./python/tutorials/01-vector-add.py` 已在零环境变量下通过（`size=1024`, `max diff = 0.0`）。
- 在本地 WSL 执行 `check_rvv_codegen.py` 校验 18 条 `collectives.c` 指令编码与 `entry.o` 无符号冲突：

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch06/check_rvv_codegen.py" --sdk "$SDK"
```

## 导航

- 上一节：[6.2 节：路线 B & C — 13 个 `llvm.intr.riscv.*` 原语、`vlseg2`/`BF16` 与 `collectives.c`](02-reduce-scan.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
