# 6.4 节：用 RVV 跑通 Triton 官方 `01-vector-add.py`（端到端收官）

## 1. 这节课做什么

本节把原本放在第 8 章的官方 `01-vector-add.py` 验收**提前并升级为第 6 章收官实战**——用同一份 Triton 官方 `add_kernel` 源码，在 `coral-rvv-sim`（`VLEN=128`, `ZVE32F_ON`）上完整跑通并对比两条路径：

| 模式 | 对应章节 | 预期核心指令 | 作用 |
| --- | --- | --- | --- |
| `--mode scalar` | 第 2.4–3.1 节（`BlockLowering.cpp`） | `fadd.s`（`flw`/`fsw` 或未对齐 `lbu`/`sb`） | **标量 RV32F 基线**（学完第 4 章即可跑通） |
| `--mode rvv` | 第 6 章（`RVVVectorizePipeline.cpp`） | `vseti?vli` + `vle32.v` + **`vfadd.vv`** + `vse32.v` | **RVV 1.0 向量收官验收** |

## 2. 切换检查清单（避免退回标量！）

第 3.1 节的 `BlockLowering.cpp` 会把一维 `tensor<BLOCK x T>` 提前标量化进 `scf.for`。在本节运行 `--mode rvv` 前，务必确认：

1. `third_party/coral/backend/runtime/start.S` 已开启 `mstatus.FS | mstatus.VS`（`0x6600`）；
2. `third_party/coral/backend/compiler.py` 的 `_CORAL_FLAGS` 已切到 `-march=rv32imf_zicsr_zve32f_zvl128b`；
3. **开启 RVV 管线时跳过 3.1 的标量化 `BlockLowering`**，让 `add_kernel` 走 `Ch05 结构化 → RVVVectorizePipeline → CoralRV32VectorToLLVMPass`，否则反汇编只会看到标量 `fadd.s` 而非 `vfadd.vv`。

## 3. 完整验证脚本（`examples/ch06/official_vector_add_rvv.py`）

配套脚本位于 [examples/ch06/official_vector_add_rvv.py](../../examples/ch06/official_vector_add_rvv.py)，复用 [examples/ch04/rtl_transport.py](../../examples/ch04/rtl_transport.py) 的 `run_abi_v2_elf` 在 `coral-rvv-sim` 上实跑 `BLOCK_SIZE=64/128`、`N=37/100`（含 4 个 `-9999.0` 尾哨兵，总缓冲远小于 20 KiB DTCM 数据池）：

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

## 4. 运行与通过标准

在 `triton-coral` 仓库根目录执行：

```bash
# RVV 向量路径（完成第 6 章后）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -B \
  "$CORAL_TUTORIAL/ch06/official_vector_add_rvv.py" --mode rvv

# 标量 RV32F 基线（第 4 章后即可先跑，用于对比 cycles / insns）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -B \
  "$CORAL_TUTORIAL/ch06/official_vector_add_rvv.py" --mode scalar
```

| 检查项 | 通过条件 |
| --- | --- |
| **反汇编静态证据** | `--mode rvv` 命中 `vseti?vli`、`vle32.v`、`vfadd.vv`、`vse32.v`；`--mode scalar` 命中 `fadd.s` |
| **数值与尾哨兵** | `BLOCK_SIZE=64/128`、`N=37/100` 下全部输出精确匹配，末尾 4 个 `-9999.0` 哨兵未被覆盖 |
| **性能对照** | 对比同一份 `01-vector-add.py` 在 `scalar` vs `rvv` 模式下的 `total_cycles` 与 `total_insns` |

### 实测基线（`compiler-1` + `coral-rvv-sim` Verilator RTL，VLEN=128 / Zve32f）

| 配置 | Scalar (`fadd.s`) `cycles / insns` | RVV (`vfadd.vv`) `cycles / insns` | 周期加速比 | 指令缩减 |
| --- | ---: | ---: | ---: | ---: |
| `BLOCK_SIZE=64, N=37, grid=1` | `1868 / 1612` | **`439 / 315`** | **4.26×** | **5.12×** |
| `BLOCK_SIZE=64, N=100, grid=2` | `4853 / 4056` | **`900 / 630`** | **5.39×** | **6.44×** |
| `BLOCK_SIZE=128, N=37, grid=1` | `2060 / 1996` | **`759 / 587`** | **2.71×** | **3.40×** |
| `BLOCK_SIZE=128, N=100, grid=1` | `4769 / 4012` | **`819 / 587`** | **5.82×** | **6.83×** |

- ELF 体积同步由 `5636 B` 降至 **`5380 B`**（`-256 B`）；
- 标准 `kernel[grid](...)` JIT（`L04/test_jit_rtl.py`）开启 `CORAL_ENABLE_RVV=1` 后同样 4/4 全通过（`add_kernel[(1,)]`: `1867 → 439` cycles；`abi_v3_kernel`: `773 → 209` cycles）；
- `examples/ch06/collectives.c` 的 **14 个 `coral_rvv_*` 归约/扫描/最值索引函数**在 `coral-rvv-sim` 真实 RTL 上一次通过全部 16 项数值与边界断言（`done=1, core_cycles=991, retired_instructions=550`，零非法指令异常）。
- **LLVM 24 实现提示**：在 `BlockRvvLowering` 中构造 `vector<4xT>` 广播应使用 `LLVM::PoisonOp + InsertElementOp + ShuffleVectorOp`（LLVM 24 已移除 `mlir::LLVM::SplatOp`），并在 `ConvertTritonCoralToLLVM` 放行 1D `vector<4xT>` 与 `!tt.ptr -> !llvm.ptr` 桥接消解（`BridgeCastLowering`）。

> **历史参考备注**：原 `8.3` 节（已合并到本节并删除冗余页面）提及的 `examples/ch08/core0_gallery.py` 汇总回归已并入 [8.3 节（原 8.4）：Softmax、Dropout 与 LayerNorm](../ch08-single-core-coverage/03-softmax-dropout-layernorm.md)。

---

## 导航

- 上一节：[6.3 节：把设备指令证据与硬件支持矩阵纳入累计验收](03-rvv-instructions.md)
- 下一节：[6.5 节：自动向量化完全指南（三条路径、目录分层与 `vfmacc.vf` 实战）](05-auto-vectorization-guide.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
