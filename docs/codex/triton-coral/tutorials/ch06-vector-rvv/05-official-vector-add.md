# 6.5 节：实战 — 官方 Triton `01-vector-add.py`（标量 vs RVV） `[已验证]`

> **本节定位**：用一个**完全未魔改计算逻辑**的 Triton 官方 `01-vector-add.py` 核函数，把前面学到的编译、驱动、DTCM 传输与 RVV 指令生成串起来。同一份脚本支持 **`--mode scalar`**（学完第 4 章就能提前跑通）与 **`--mode rvv`**（本章验证标准 `vsetvli / vle32.v / vfadd.vv / vse32.v`）。

---

## 一、从 Python 到 RVV 汇编，中间到底发生了什么？

1. **Triton 前端参数**：注意装饰器上的 `@triton.jit(do_not_specialize=("n_elements",))`。默认情况下 Triton 会为 `n_elements == 16` 的倍数或 `== 1` 生成特化版本；关掉它能确保运行时任意尾长（比如 `n=37`）都走同一份内核，验证真正的 `mask = offsets < n_elements` 边界保护。
2. **DTCM 大小约束**：官方 GPU 教程默认 `size = 98432`，但 CoralNPU 默认单核模拟器只有 **32 KiB DTCM（其中 20 KiB I/O 缓冲池 `[0x12000, 0x17000)`）**。所以 3 个张量（`x`、`y`、`out`）总大小必须放进 20 KiB 内；在 `compiler-1` 上的官方 `01-vector-add.py` 因此设为 `size = 1024`（3×4 KiB = 12 KiB），而本脚本使用更小的测试块（`BLOCK=64/128`）来同时核对整块与非整除尾块。
3. **两条编译路径的汇编对照**：
   - **`--mode scalar`**：经过第 2.4–3.1 节的标量 `BlockLowering`，反汇编里应该看到 **`fadd.s`**（普通 RV32F 单精度标量加法）；
   - **`--mode rvv`**：经过第 5 章 `structured` + 本章 Route A，LLVM 自动把连续 `linalg.generic` 向量化为 **`vseti?vli` + `vle32.v` + `vfadd.vv` + `vse32.v`**（在 `L06` 上实测 `err=0.0`，仅 **`199c`**）。

---

## 二、怎么跑？

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral

# 在 triton-coral 仓库根目录运行（支持 --mode scalar / rvv / both）：
TRITON_BACKENDS_IN_TREE=1 .venv/bin/python -B   "$DOCS/examples/ch06/official_vector_add_rvv.py" --mode scalar

TRITON_BACKENDS_IN_TREE=1 .venv/bin/python -B   "$DOCS/examples/ch06/official_vector_add_rvv.py" --mode rvv

# 如果本地暂未编出 coral-rvv-sim，可只做编译与反汇编检查：
TRITON_BACKENDS_IN_TREE=1 .venv/bin/python -B   "$DOCS/examples/ch06/official_vector_add_rvv.py" --mode rvv --compile-only
```

---

## 三、完整源码：`official_vector_add_rvv.py`

```python
#!/usr/bin/env python3
"""6.4 节配套：用正式 triton-coral 后端编译并实跑 Triton 官方 01-vector-add.py。

支持在同一个脚本里对照两条编译路径：
  --mode scalar : 第 2.4–3.1 节标量 RV32F 基线（断言生成 fadd.s）
  --mode rvv    : 第 6 章 RVV 1.0 (Zve32f) 向量路径（断言生成 vseti?vli/vle32.v/vfadd.vv/vse32.v）
  --mode both   : 依次执行两种校验（默认使用 --mode rvv）

在 triton-coral 仓库根目录运行：
    TRITON_BACKENDS_IN_TREE=1 .venv/bin/python -B \
      "$DOCS/examples/ch06/official_vector_add_rvv.py" --mode rvv

仅检查编译与反汇编（不启动 RTL）：
    ... official_vector_add_rvv.py --mode rvv --compile-only
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def build_kernel():
    import triton
    import triton.language as tl

    # 原版 Triton python/tutorials/01-vector-add.py 计算与访存逻辑（仅固定 n_elements 为运行时参数）。
    @triton.jit(do_not_specialize=("n_elements",))
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)

    return add_kernel


def check_disasm(dis: str, mode: str) -> None:
    if mode == "rvv":
        assert re.search(r"\bvseti?vli\b", dis), "missing vsetvli/vsetivli"
        assert re.search(r"\bvle32\.v\b", dis), "missing vle32.v"
        assert re.search(r"\bvfadd\.vv\b", dis), (
            "expected RVV vfadd.vv (ensure BlockLowering is bypassed when RVV is enabled)"
        )
        assert re.search(r"\bvse32\.v\b", dis), "missing vse32.v"
    else:
        assert re.search(r"\bfadd\.s\b", dis), "expected scalar RV32F fadd.s"


def run_one_mode(mode: str, sdk: Path, out_dir: Path, block_sizes: tuple[int, ...],
                 lengths: tuple[int, ...], compile_only: bool) -> None:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    add_kernel = build_kernel()
    target = GPUTarget("coral", "coral-rv32", 1)
    objdump = str(sdk / "bin/llvm-objdump")
    mattr = "+m,+f,+zve32f,+zvl128b" if mode == "rvv" else "+m,+f"
    guard_val = -9999.0
    guards = 4

    for block_size in block_sizes:
        source = ASTSource(
            add_kernel,
            {"x_ptr": "*fp32", "y_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
            constexprs={"BLOCK_SIZE": block_size},
        )
        compiled = triton.compile(source, target=target)
        llir = compiled.asm["llir"]
        elf = compiled.asm["elf"]
        assert elf.startswith(b"\x7fELF"), "expected real RV32 ELF"

        elf_path = out_dir / f"add_kernel_{mode}_b{block_size}.elf"
        (out_dir / f"add_kernel_{mode}_b{block_size}.ll").write_text(llir, encoding="utf-8")
        elf_path.write_bytes(elf)

        dis = subprocess.check_output([objdump, "-d", f"--mattr={mattr}", str(elf_path)], text=True)
        (out_dir / f"add_kernel_{mode}_b{block_size}.dis").write_text(dis, encoding="utf-8")
        check_disasm(dis, mode)
        print(f"PASS compile/disasm [{mode}]: BLOCK={block_size}, elf={len(elf)}B")

        if compile_only:
            continue

        from triton.backends.coral.rtl_transport import DTCM_IO_BASE, run_abi_v2_elf

        for n in lengths:
            grid_x = (n + block_size - 1) // block_size
            xs = [float(i) * 0.5 - 3.0 for i in range(n)]
            ys = [float(i) * 1.25 + 1.0 for i in range(n)]
            init_out = [guard_val] * (n + guards)
            stride = ((n + guards) * 4 + 15) & ~15
            x_addr = DTCM_IO_BASE
            y_addr = x_addr + stride
            out_addr = y_addr + stride
            out_off = out_addr - DTCM_IO_BASE

            io_buf = bytearray(out_off + (n + guards) * 4)
            io_buf[0 : n * 4] = pack_f32(xs)
            io_buf[stride : stride + n * 4] = pack_f32(ys)
            io_buf[out_off : out_off + (n + guards) * 4] = pack_f32(init_out)

            total_cycles = 0
            total_insns = 0
            for pid_x in range(grid_x):
                res = run_abi_v2_elf(
                    elf,
                    bindings=[x_addr, y_addr, out_addr],
                    scalars=[n],
                    io_payload=bytes(io_buf),
                    io_base=DTCM_IO_BASE,
                    program_id=(pid_x, 0, 0),
                    num_programs=(grid_x, 1, 1),
                )
                assert res.done == 1
                total_cycles += res.core_cycles
                total_insns += res.retired_instructions
                out_bytes = res.read_bytes(out_addr, (n + guards) * 4)
                init_out = unpack_f32(out_bytes)
                io_buf[out_off : out_off + (n + guards) * 4] = out_bytes

            expected = [a + b for a, b in zip(xs, ys)]
            assert init_out[:n] == expected, (mode, block_size, n, init_out[:5], expected[:5])
            assert init_out[n:] == [guard_val] * guards, "tail guard corrupted!"
            print(
                f"PASS RTL [{mode}]: BLOCK={block_size}, N={n}, grid={grid_x}, "
                f"total_cycles={total_cycles}, total_insns={total_insns}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rvv", "scalar", "both"), default="rvv")
    parser.add_argument(
        "--sdk",
        type=Path,
        default=Path(os.environ.get(
            "CORAL_LLVM_ROOT",
            os.environ.get(
                "LLVM_SYSPATH",
                str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
            ),
        )),
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/coral-ch06-vecadd"))
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    modes = ("scalar", "rvv") if args.mode == "both" else (args.mode,)
    for mode in modes:
        run_one_mode(mode, args.sdk.resolve(), args.out.resolve(), (64, 128), (37, 100), args.compile_only)


if __name__ == "__main__":
    main()
```

## 导航

- 上一节：[6.4 节：路线 C — `rvv_bf16_seg.c` 与 `collectives.c` 微内核](04-leaf-kernels.md)
- 下一节：[6.6 节：接入 `libtriton.so`、`7/7` Live RTL 实测与验收](06-rvv-acceptance.md)
- 返回：[全书总目录](../../README.md)
