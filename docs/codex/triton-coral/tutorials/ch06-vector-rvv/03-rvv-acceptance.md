# 6.3 节：接入 `libtriton.so`、三路线 Live RTL 实测与周期对比验收 `[已验证]`

> **本节目标**：把 6.1 / 6.2 节的 3 个 C++ Pass 编译进 `libtriton.so` 并暴露给 Python，用完整内嵌的零环境变量脚本 [test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py) 在 **`coral-rvv-sim` Verilator RTL** 上一次性验收全部 **5/5 门禁** 与真实周期对比，同时保留 `01-vector-add.py` 与 `check_rvv_codegen.py` 辅助校验。

---

## 一、接入 `libtriton.so`（`CMakeLists.txt` + `triton_coral.cc`）

在 `third_party/coral/lib/Transforms/Vectorize/CMakeLists.txt` 中，静态库 `TritonCoralRvvVectorize` 必须带 `-fno-rtti -fno-exceptions` 与 `POSITION_INDEPENDENT_CODE ON`：

```cmake
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
  CoralRvvIntrinsicsPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

在 `third_party/coral/triton_coral.cc` 中暴露 3 个带默认参数的绑定（向后兼容旧调用）：

```cpp
namespace mlir::coral {
std::unique_ptr<mlir::Pass> createCoralReduceToRvvPass(int64_t vlenBits, int64_t lmul, int64_t numAcc);
std::unique_ptr<mlir::Pass> createCoralRvvIntrinsicsPass(int64_t lmul);
void addCoralVectorToRVVLLVM(mlir::PassManager &pm, unsigned vlenBits, bool useScalable,
                             int64_t lmul, bool fastMathReduce);
} // namespace mlir::coral

// 在 init_triton_coral() 内注册：
  passes.def("add_coral_reduce_to_rvv",
             [](mlir::PassManager &pm, int64_t vlenBits, int64_t lmul, int64_t numAcc) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralReduceToRvvPass(vlenBits, lmul, numAcc));
             },
             py::arg("pm"), py::arg("vlen_bits") = 128,
             py::arg("lmul") = 2, py::arg("num_acc") = 1);
  passes.def("add_coral_rvv_intrinsics",
             [](mlir::PassManager &pm, int64_t lmul) {
               pm.addPass(mlir::coral::createCoralRvvIntrinsicsPass(lmul));
             },
             py::arg("pm"), py::arg("lmul") = 1);
  passes.def("add_coral_vector_to_rvv_llvm",
             [](mlir::PassManager &pm, unsigned vlenBits, bool useScalable,
                int64_t lmul, bool fastMathReduce) {
               mlir::coral::addCoralVectorToRVVLLVM(
                   pm, vlenBits, useScalable, lmul, fastMathReduce);
             },
             py::arg("pm"), py::arg("vlen_bits") = 128,
             py::arg("use_scalable") = false,
             py::arg("lmul") = 1,
             py::arg("fast_math_reduce") = false);
```

---

## 二、`L06` 三路线 Live RTL 实测与周期对比表

在 `compiler-1` 上直接运行（零环境变量）：

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

### A. 5/5 门禁实测输出（全部 0 非法 `vfw*`、0 `e64`、0 `unrealized_conversion_cast`）

```text
PASS 1/5: vec_add (Route A structured) err=0.0e+00 cycles=199
PASS 2/5 [tl.sum(f32)] (Route C) opcode=vfredosum.vs err=9.54e-07 cycles=2870
PASS 2/5 [tl.max(f32)] (Route C) opcode=vfredmax.vs err=0.00e+00 cycles=2804
PASS 2/5 [tl.min(f32)] (Route C) opcode=vfredmin.vs err=0.00e+00 cycles=2804
PASS 2/5 [tl.sum(i32)] (Route C) opcode=vredsum.vs exact=364 cycles=2677
PASS 2/5 [tl.max(i32)] (Route C) opcode=vredmax.vs exact=96 cycles=2609
PASS 2/5 [tl.min(i32)] (Route C) opcode=vredmin.vs exact=-91 cycles=2608
--- Route A Live RTL Benchmark: 1D f32 sum (N=256) ---
  m1 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=1116
  m2 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=904
  m2 num_acc=2 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=818
  m4 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=817
  m2 num_acc=1 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=904
  m4 num_acc=2 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=808
PASS 3/5: Route A 2D linalg.reduce (8x32->8, m2, acc=2) max_err=0.0e+00 cycles=1131
PASS 3/5: Route A tail N=251 (m2, acc=2) exact=251.0 cycles=383
PASS 4/5: Route B (CoralRvvIntrinsicsPass, m2) cumsum+find_eq+select_eq+nclip LIVE exact! cycles=530
PASS 5/5: Zve32f legality guard cleanly rejected f64 (e64) vector reduction
=== ALL 5/5 CH06 3-ROUTE RVV LIVE RTL TESTS & BENCHMARKS PASSED ===
```

### B. Route A 加速手段对比总结（`1D f32 sum, N=256`，`err=0.0`）

| 配置 | 横向归约指令 | RTL `core_cycles` | 相对 `m1` 基线 |
| :--- | :--- | :---: | :---: |
| `m1, num_acc=1, fast_math=False` | `vfredosum.vs` | `1116` | `1.00×` |
| `m2, num_acc=1, fast_math=False` | `vfredosum.vs` | `904` | `1.23×`（−19.0%） |
| `m2, num_acc=2, fast_math=False` | `vfredosum.vs` | `818` | `1.36×`（−26.7%） |
| `m4, num_acc=1, fast_math=False` | `vfredosum.vs` | `817` | `1.37×`（−26.8%） |
| `m2, num_acc=1, fast_math=True` | `vfredusum.vs` | `904` | `1.23×`（仅 1 次循环外归约） |
| **`m4, num_acc=2, fast_math=True`** | **`vfredusum.vs`** | **`808`** | **`1.38×`（−27.6%）** |

---

## 三、完整门禁脚本：`test_rvv_auto_codegen_e2e.py`

落盘位置：[examples/ch06/test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py)（对应远端 `third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py`）。以下为 **100% 完整代码**：

```python
#!/usr/bin/env python3
"""Ch06 End-to-End 3-Route RVV Auto-Codegen, Benchmark & Live RTL Gate Test (zero env vars).

Verifies LIVE on coral-rvv-sim RTL + llvm-objdump:
  1. Route A (structured): vec_add -> vsetvli/vle32.v/vfadd.vv/vse32.v
  2. Route C (collectives.c fallback): tl.sum/max/min (f32 & i32) -> vfred*/vred*
  3. Route A (CoralReduceToRvvPass + RVVVectorizePipeline):
     - 1D N=256 f32 sum cycle comparison across LMUL={1,2,4}, num_acc={1,2}, strict (vfredosum) vs fast-math (vfredusum)
     - 1D tail N=251 f32 sum (maskedload correctness)
     - 2D 8x32 -> 8 row-reduce f32 sum live on RTL
     - Zve32f e64 legality guard (f64 skipped safely, zero illegal vfw*/e64)
  4. Route B (CoralRvvIntrinsicsPass -> llvm.intr.riscv.*):
     - coral_intr_cumsum_i32 (vsetvli, vle32.v, vslideup.vi, vadd.vv, vadd.vx, vse32.v)
     - coral_intr_find_eq_i32 (vsetvli, vle32.v, vmseq.vx, vfirst.m)
     - coral_intr_select_eq_i32 (vsetvli, vle32.v, vmseq.vx, vmerge.vvm, vse32.v)
     - coral_intr_nclip_i32_to_i16 (vsetvli, vle32.v, vnclip.wx, vse16.v)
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


def _disasm_elf(elf: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as f:
        f.write(elf)
        path = Path(f.name)
    try:
        return subprocess.check_output([OBJDUMP, "-d", f"--mattr={RVV_MATTR}", str(path)], text=True)
    finally:
        path.unlink(missing_ok=True)


def _check_rvv_text(label: str, text: str, required: tuple[str, ...]) -> None:
    missing = [op for op in required if not re.search(rf"\b{re.escape(op)}\b", text)]
    assert not missing, f"[{label}] missing RVV opcodes: {missing}"
    illegal = sorted(set(re.findall(r"\b(vfw(?:add|sub|mul|macc|nmacc|msac|nmsac)[a-z0-9.]*)\b", text)))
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
    raise RuntimeError(f"addr {hex(addr)}+{size} not in dump blocks {[(hex(b), len(d)) for b, d in blocks]}")


def _run_bare_metal_rtl(s_code: str, c_main: str, out_addr: int = 0x16000, out_size: int = 128) -> tuple[bytes, int, str]:
    with tempfile.TemporaryDirectory(prefix="coral-ch06-rtl-") as td:
        td = Path(td)
        (td / "start.S").write_text(START_S)
        (td / "link.ld").write_text(LINK_LD)
        (td / "kern.s").write_text(s_code)
        (td / "main.c").write_text(c_main)
        elf = td / "test.elf"
        dump = td / "mem.bin"
        subprocess.run([
            CLANG, "-target", "riscv32-unknown-elf",
            "-march=rv32imf_zicsr_zve32f_zvl128b", "-mabi=ilp32f",
            "-O2", "-fuse-ld=lld", "-nostdlib", "-ffreestanding",
            "-T", str(td / "link.ld"),
            str(td / "start.S"), str(td / "kern.s"), str(td / "main.c"),
            "-o", str(elf),
        ], check=True)
        dis = subprocess.check_output([OBJDUMP, "-d", f"--mattr={RVV_MATTR}", str(elf)], text=True)
        proc = subprocess.run(
            [str(SIM), str(elf), "--cycles=200000", f"--dump_memory={dump}"],
            capture_output=True, text=True, check=False, timeout=60,
        )
        combined = proc.stdout + "\n" + proc.stderr
        rec = None
        for line in combined.splitlines():
            if line.startswith("CORAL_SIM_RESULT "):
                rec = json.loads(line[len("CORAL_SIM_RESULT "):])
        assert rec is not None and rec.get("halted"), f"RTL did not halt cleanly:\n{combined[-800:]}"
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
        ir_str = str(mod)
        assert "unrealized_conversion_cast" not in ir_str, ir_str
        ll_ctx = llvm.context()
        ll_str = str(llvm.to_module(mod, ll_ctx))
        ll_p = td / "red.ll"
        s_p = td / "red.s"
        ll_p.write_text(ll_str)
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
    print(f"PASS 1/5: vec_add (Route A structured) err={err:.1e} cycles={_cyc()}")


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
        print(f"PASS 2/5 [{label}] (Route C) opcode={opcode} err={err:.2e} cycles={_cyc()}")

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
        print(f"PASS 2/5 [{label}] (Route C) opcode={opcode} exact={ref} cycles={_cyc()}")


def test_3_route_a_reduce_bench_and_2d():
    # N=256 f32 sum: measure real hardware cycle differences on coral-rvv-sim!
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
typedef struct { float *alloc, *align; int32_t off; int32_t size; int32_t stride; } Mem1D;
typedef struct { float *alloc, *align; int32_t off; } Mem0D;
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
    configs = [
        (1, 1, False, "vfredosum.vs"),
        (2, 1, False, "vfredosum.vs"),
        (2, 2, False, "vfredosum.vs"),
        (4, 1, False, "vfredosum.vs"),
        (2, 1, True, "vfredusum.vs"),
        (4, 2, True, "vfredusum.vs"),
    ]
    print("--- Route A Live RTL Benchmark: 1D f32 sum (N=256) ---")
    for lmul, nacc, fmath, expect_op in configs:
        s = _compile_mlir_reduce(mlir_256, lmul=lmul, num_acc=nacc, fast_math=fmath)
        _check_rvv_text(f"m{lmul}_acc{nacc}_fm{int(fmath)}", s, ("vle32.v", expect_op))
        mem, cyc, _ = _run_bare_metal_rtl(s, c_256, out_size=16)
        got = struct.unpack("<f", mem[:4])[0]
        err = abs(got - ref_256)
        assert err < 1e-3, (lmul, nacc, fmath, got, ref_256, err)
        print(f"  m{lmul} num_acc={nacc} fast_math={str(fmath):5s} -> {expect_op:12s} got={got:.2f} err={err:.1e} cycles={cyc}")

    # 2D innermost-axis reduce: 8x32 -> 8 live on RTL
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
  static float in[8 * 32];
  static float out[8];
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
    _check_rvv_text("red2d", s2d, ("vle32.v", "vfredosum.vs"))
    mem2d, cyc2d, _ = _run_bare_metal_rtl(s2d, c_2d, out_size=64)
    got2d = struct.unpack("<8f", mem2d[:32])
    ref2d = [sum((r + 1) + c * 0.5 for c in range(32)) for r in range(8)]
    max_err2d = max(abs(a - b) for a, b in zip(got2d, ref2d))
    assert max_err2d < 1e-4, (got2d, ref2d)
    print(f"PASS 3/5: Route A 2D linalg.reduce (8x32->8, m2, acc=2) max_err={max_err2d:.1e} cycles={cyc2d}")

    # 1D non-multiple tail N=251 maskedload check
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
    _check_rvv_text("red251", st, ("vle32.v", "vfredosum.vs"))
    memt, cyct, _ = _run_bare_metal_rtl(st, c_tail, out_size=16)
    gott = struct.unpack("<f", memt[:4])[0]
    assert gott == 251.0, gott
    print(f"PASS 3/5: Route A tail N=251 (m2, acc=2) exact={gott:.1f} cycles={cyct}")


def test_4_route_b_intrinsics_live_rtl():
    intr_mlir = """
module {
  llvm.func @coral_intr_cumsum_i32(!llvm.ptr, !llvm.ptr, i32)
  llvm.func @coral_intr_find_eq_i32(!llvm.ptr, i32, i32) -> i32
  llvm.func @coral_intr_select_eq_i32(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32)
  llvm.func @coral_intr_nclip_i32_to_i16(!llvm.ptr, i32, !llvm.ptr, i32)
}
"""
    with tempfile.TemporaryDirectory(prefix="coral-intr-") as td:
        td = Path(td)
        (td / "intr.mlir").write_text(intr_mlir)
        ctx = ir.context()
        ir.load_dialects(ctx)
        coral.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(td / "intr.mlir"), ctx)
        pm = ir.pass_manager(ctx)
        coral.passes.add_coral_rvv_intrinsics(pm, lmul=2)
        pm.run(mod, "coral_intr")
        ll_ctx = llvm.context()
        (td / "intr.ll").write_text(str(llvm.to_module(mod, ll_ctx)))
        subprocess.run([LLC, "-mtriple=riscv32-unknown-elf", f"-mattr={RVV_MATTR}", "-O2",
                        str(td / "intr.ll"), "-o", str(td / "intr.s")], check=True)
        s_code = (td / "intr.s").read_text()
    _check_rvv_text(
        "route_b_intrinsics", s_code,
        ("vsetvli", "vle32.v", "vslideup.vi", "vadd.vv", "vadd.vx", "vmseq.vx", "vfirst.m", "vmerge.vvm", "vnclip.wx", "vse16.v", "vse32.v"),
    )
    c_main = r"""
#include <stdint.h>
extern void coral_intr_cumsum_i32(const int32_t *in, int32_t *out, int32_t n);
extern int32_t coral_intr_find_eq_i32(const int32_t *in, int32_t target, int32_t n);
extern void coral_intr_select_eq_i32(const int32_t *a, const int32_t *b, int32_t target, int32_t *out, int32_t n);
extern void coral_intr_nclip_i32_to_i16(const int32_t *in, int32_t shift, int16_t *out, int32_t n);
int main(void) {
  int32_t in_cs[11] = {1,2,3,4,5,6,7,8,9,10,11};
  int32_t out_cs[11] = {0};
  coral_intr_cumsum_i32(in_cs, out_cs, 11);
  int32_t hit = coral_intr_find_eq_i32(in_cs, 9, 11);
  int32_t miss = coral_intr_find_eq_i32(in_cs, 99, 11);
  int32_t a[6] = {5, 1, 5, 2, 5, 3};
  int32_t b[6] = {10, 20, 30, 40, 50, 60};
  int32_t out_sel[6] = {0};
  coral_intr_select_eq_i32(a, b, 5, out_sel, 6);
  int32_t nc_in[5] = {100000, -100000, 12, -12, 3};
  int16_t nc_out[5] = {0};
  coral_intr_nclip_i32_to_i16(nc_in, 1, nc_out, 5);
  volatile int32_t *R = (volatile int32_t *)0x16000;
  for (int i = 0; i < 11; i++) R[i] = out_cs[i];
  R[11] = hit;
  R[12] = miss;
  for (int i = 0; i < 6; i++) R[13 + i] = out_sel[i];
  for (int i = 0; i < 5; i++) R[19 + i] = (int32_t)nc_out[i];
  return 0;
}
"""
    mem, cyc, _ = _run_bare_metal_rtl(s_code, c_main, out_size=128)
    vals = struct.unpack("<24i", mem[:96])
    assert vals[0:11] == (1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66), vals[0:11]
    assert vals[11] == 8 and vals[12] == -1, vals[11:13]
    assert vals[13:19] == (5, 20, 5, 40, 5, 60), vals[13:19]
    assert vals[19:24] == (32767, -32768, 6, -6, 2), vals[19:24]
    print(f"PASS 4/5: Route B (CoralRvvIntrinsicsPass, m2) cumsum+find_eq+select_eq+nclip LIVE exact! cycles={cyc}")


def test_5_zve32f_e64_guard():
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
        out_ir = str(mod)
        assert "linalg.reduce" in out_ir and "vector.reduction" not in out_ir, out_ir
        print("PASS 5/5: Zve32f legality guard cleanly rejected f64 (e64) vector reduction")


def main():
    test_1_vec_add()
    test_2_triton_collectives_f32_i32()
    test_3_route_a_reduce_bench_and_2d()
    test_4_route_b_intrinsics_live_rtl()
    test_5_zve32f_e64_guard()
    print("=== ALL 5/5 CH06 3-ROUTE RVV LIVE RTL TESTS & BENCHMARKS PASSED ===")


if __name__ == "__main__":
    main()
```

---

## 四、官方 `01-vector-add.py` 与辅助校验（18 指令编码 / 链接冲突）

### A. 官方 `01-vector-add.py`

在 `compiler-1` 上，官方 `./python/tutorials/01-vector-add.py` 已在零环境变量下通过（`size=1024`, `max diff = 0.0`），并经 `llvm-objdump` 确认发射 `vsetvli` / `vle32.v` / `vfadd.vv` / `vse32.v`。

### B. 辅助校验：18 指令编码与 `entry.o` 链接冲突

在本地 WSL（无须 `compiler-1`），用独立脚本校验 `collectives.c` 的 18 条 RVV 指令编码、`_RUNTIME_EXTRA_SRCS` 无 `kernel_entry()` 冲突，以及全部 3 个 C++ Pass 的 LLVM 24 严格编译：

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch06/check_rvv_codegen.py" --sdk "$SDK"
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror   -isystem "$SDK/include" "$DOCS/examples/ch06/CoralRvvIntrinsicsPass.cpp"
```

---

## 五、距离「大部分 `Zve32f` 自动生成」的下一步清单

1. **Triton IR → Route B 自动接线**：在 `BlockLowering` 中把 `tl.cumsum`、`tl.argmax`、`tl.argmin`、复杂 `tl.where` 自动重定向到 Route B 的 `coral_intr_*`；
2. **扩充 Route B 原语**：补充 `vrgather.vv`、`vcompress.vm`、`vslidedown.vx`、`viota.m`、`vid.v`、`vwadd/vwmul/vwmacc`、`vsadd/vnclipu` 与 `vfrec7/vfrsqrt7`；
3. **Route A 可伸缩化**：将 `CoralReduceToRvvPass` 逐步迁移至 `<vscale x 2*LMUL x T>` + `tu` 动态尾块，并把 `fastMathReduce` 与第 8 章 `softmax`/`layernorm` 端到端融合基准打通。

## 导航

- 上一节：[6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核](02-reduce-scan.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
