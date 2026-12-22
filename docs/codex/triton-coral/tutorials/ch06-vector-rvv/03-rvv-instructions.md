# 6.3 节：把设备指令证据与硬件支持矩阵纳入累计验收

## 1. 这节课做什么

本节把第 6 章的向量化能力纳入正式累计验收（对应 `run_stage.py --stage S5`），重点解决两个常见问题：
1. **只看输出数值正确，不足以证明后端真的跑在了 RVV 向量单元上**（因为回退成标量循环也能算出相同数字）；
2. **明确 CoralNPU 真实 RTL 到底支持哪些 RVV 1.0 指令、哪些会在译码期 trap**，避免盲目按通用 RVV 1.0 写降级。

---

## CoralNPU 真实支持 vs 非法 RVV 指令映射总表

下面这张表直接对照 CoralNPU RTL 仓库 `hdl/chisel/src/coralnpu/flags.bzl`、`rvv/RvvAlu.scala` 与 `rvv/RvvDecode.scala` 整理。`rvv_core_mini_axi_sim`（`coral-rvv-sim`）构建参数为 **`-DVLEN_128 -DZVE32F_ON --enableRvv=True --enableFloat=True --enableZfbfmin=True --enableVectorBf16=True`**：

| 指令类别 | CoralNPU 真实支持指令（`RvvAluOp` / `RvvDecode`） | 对应 Triton / MLIR 算子 | 第 6 章校验覆盖 |
| --- | --- | --- | --- |
| **配置与访存** | `vsetvli` / `vsetivli` / `vle*.v` / `vse*.v`、unit-stride / strided / indexed 访存 | `tt.load` / `tt.store` / `vector.maskedload` | `vsetvli`、`vle32.v`、`vse32.v`（已验证） |
| **整数算术与饱和** | `vadd` / `vsub` / `vrsub`、`vsadd(u)` / `vssub(u)` / `vsmul`、`vadc` / `vmadc` / `vsbc` / `vmsbc` | `arith.addi` / `subi`、饱和运算 | `vadd.vv` / `vadd.vx`（已验证） |
| **极值与位运算** | `vmin(u)` / `vmax(u)`、`vand` / `vor` / `vxor` | `arith.minsi`/`maxsi`/`andi`/`ori`/`xori` | 通过 `vred*` 覆检，逐 lane 待 Ch08/09 扩测 |
| **移位与窄化/量化** | `vsll` / `vsrl` / `vsra` / `vssrl` / `vssra`、`vnsrl` / `vnsra`、`vnclip(u)` | 移位、QDQ INT8 饱和窄化（见 [9.2 节](../ch09-industrial-opt-patterns/02-rvv-and-zvt-deep-opt.md)） | 第 9 章进阶覆盖 |
| **掩码与比较** | `vmseq` / `vmsne` / `vmslt(u)` / `vmsle(u)` / `vmsgt(u)`、`vmerge` / `vmv` / `vmv{1,2,4,8}r` | `arith.cmpi` / `arith.select` / `tl.where` | `vmseq.vx`（已验证） |
| **排列、滑移与掩码索引** | `vslideup` / `vslidedown`、`vrgather` / `vrgatherei16`、`vcpop` / `vfirst`、`vmsbf`/`vmsof`/`vmsif`/`viota`、`vcompress` | `tl.cumsum`、`tl.argmax`/`argmin`、非零统计 | `vslideup.vx`、`vslidedown.vx`、`vfirst.m`（已验证） |
| **整数归约** | `vredsum` / `vredmax(u)` / `vredmin(u)` / `vredand` / `vredor` / `vredxor`、`vwredsum(u)` | `tl.sum` / `tl.max` / `tl.min` / 位归约 | **8 种 `vred*` 全部已验证** |
| **单精度浮点向量（`Zve32f`）** | 标准 `vfadd`/`vfsub`/`vfmul`/`vfmadd` 等、`vfredusum` / `vfredosum` / `vfredmax` / `vfredmin` | FP32 `tl.sum` / `tl.max` / `tl.min` / 逐元素 | `vfadd.vv`、`vfredosum.vs`、`vfredmax.vs`、`vfredmin.vs`（已验证） |
| **BF16 向量（`enableVectorBf16=True`）** | `vfncvtbf16` / `vfwcvtbf16` / `vfwmaccbf16` | BF16 混合精度转换与累加 | Ch07/Ch08 扩展范围 |
| **译码期非法（会 trap！）** | **`vfwadd` / `vfwsub` / `vfwmul` / `vfwmacc` / `vfwnmacc` / `vfwmsac` / `vfwnmsac`**（未实现的宽化浮点）及 64-bit `e64`（`Zve32*` 仅限 ≤32-bit 元素） | **严禁发射！** 若需更高精度请用标量或分段软件实现 | `RvvDecode.scala` `isIllegalFloat()` |

---

## 2. 编译、运行并检查指令

### A. 跑通参考 RVV 套件（同一 ELF 覆盖 VLEN=128 与 VLEN=256）

按 [统一命令](../../README.md#第-6-到-10-章参考测试) 设置环境，然后执行：

```bash
"$py" -B "$examples/ch06/run.py" --sdk "$sdk" --out "$out" --qemu "$qemu_rvv"
```

> **QEMU 版本提示**：`qemu_rvv` 需支持 RVV 1.0 与可配 `VLEN`（已验证 QEMU 7.2+；部分旧 WSL 默认的 QEMU 6.2 在 `-cpu rv32,v=true` 时不支持 RVV 1.0）。`run.py` 会自动传入 `-DCORAL_STANDALONE_FIXTURE` 启用夹具入口，并校验 `vredsum.vs`、`vredmax.vs`、`vle32.v`、`vslideup.vx`、`vse32.v`、`vmseq.vx`、`vfirst.m`。

通过时打印：
```text
PASS ch06: 22 RV32/QEMU checks, VLEN 128 and 256
```

### B. 顺手验证 6.1 节 MLIR Vector IR → RV32V 汇编（`llc` 快速自检）

把 [6.1 节](01-vlen-vectorization.md) 生成的 `masked-copy-llvm.mlir` 翻译成 LLVM IR 并用锁定 SDK 的 `llc` 观察实际生成的 RVV 指令：

```bash
"$CORAL_LLVM_BUILD/bin/mlir-translate" --mlir-to-llvmir \
  "$CORAL_TEST_OUT/masked-copy-llvm.mlir" -o "$CORAL_TEST_OUT/masked-copy.ll"

"$CORAL_LLVM_BUILD/bin/llc" -mtriple=riscv32-unknown-elf \
  -mattr=+m,+f,+zve32f,+zvl128b -target-abi=ilp32 -O2 \
  "$CORAL_TEST_OUT/masked-copy.ll" -o - | grep -E "vset|vle|vse|vmv"
```

### C. 无需 RVV QEMU 的独立编码、链接与 C++ 编译自检（推荐）

无需安装 QEMU 7.2，直接运行 [examples/ch06/check_rvv_codegen.py](../../examples/ch06/check_rvv_codegen.py)，它会一次完成四项实测：
1. 以 `rv32imf_zicsr_zve32f_zvl128b`（**不定义** `CORAL_STANDALONE_FIXTURE`）交叉编译 [collectives.c](../../examples/ch06/collectives.c)，并用 `ld.lld` 与一个定义 `kernel_entry()` 的 `entry_stub.o` 真实链接，**证明零符号冲突**；
2. 用 `llvm-objdump -d --mattr=+m,+f,+zve32f,+zvl128b` 逐条核对 **18 条必查 RVV 1.0 指令**（含全部 8 种 `vred*`、3 种 `vfred*`、`vmseq.vx`、`vfirst.m`、`vslideup.vx`、`vslidedown.vx`）；
3. 用 `-std=c++20 -Wall -Wextra -Werror` 把 **两份 C++ MLIR Pass**（[RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) 和 [CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp)）针对锁定 LLVM 24 头文件编译成真实 `.o` 目标文件；
4. 验证 `vector<4xf32>` 加法与 `vector.reduction`（`i32` / `f32`）经统一 32-bit `index` 降级后**零 `unrealized_conversion_cast`**，且 `llc` 生成 `vfadd.vv`、`vredsum.vs`、`vfredosum.vs`。

```bash
python3 -B docs/codex/triton-coral/examples/ch06/check_rvv_codegen.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}"
```

实测输出：

```text
PASS ch06 RVV codegen (18 opcodes, entry.o link OK): vsetvli=16, vle32.v=16, vse32.v=1, vredsum.vs=1, vredmax.vs=2, vredmin.vs=2, vredmaxu.vs=1, vredminu.vs=1, vredand.vs=1, vredor.vs=1, vredxor.vs=1, vfredosum.vs=1, vfredmax.vs=1, vfredmin.vs=1, vmseq.vx=2, vfirst.m=2, vslideup.vx=1, vslidedown.vx=1; RVVVectorizePipeline.o=82360B, CoralReduceToRvvPass.o=102752B; MLIR->RV32V(vfadd.vv,vredsum.vs,vfredosum.vs)=OK
```

### D. 在你的 `triton-coral` 仓库中动手接入 RVV 管线清单

当你在自己的 `triton-coral` 练习仓库推进到第 6 章时，按以下 4 步接入正式主线：

1. **拷贝文件**：把 `examples/ch06/RVVVectorizePipeline.cpp` 与 `examples/ch06/CoralReduceToRvvPass.cpp` 放入 `third_party/coral/lib/TritonCoralToLLVM/`；把 `examples/ch06/collectives.c` 放入 `third_party/coral/backend/runtime/`（并在 `_RUNTIME_EXTRA_SRCS` 中启用 `"collectives.c"`，**不定义** `CORAL_STANDALONE_FIXTURE`）。
2. **更新 `third_party/coral/lib/TritonCoralToLLVM/CMakeLists.txt`**：加入 `RVVVectorizePipeline.cpp` 与 `CoralReduceToRvvPass.cpp`，在 `LINK_LIBS` 补充 `MLIRVectorTransforms`、`MLIRVectorToSCF`、`MLIRVectorToLLVM`、`MLIRLLVMCommonConversion`、`MLIRMemRefToLLVM`、`MLIRArithToLLVM`、`MLIRMathToLLVM`、`MLIRFuncToLLVM`、`MLIRControlFlowToLLVM`、`MLIRUBToLLVM`。
3. **更新 `third_party/coral/triton_coral.cc` 与 `backend/compiler.py`**：暴露 `coral.passes.add_rvv_to_llvmir(pm, vlen_bits=128, scalable=False)`，把 `_CORAL_FLAGS` 升为 `-march=rv32imf_zicsr_zve32f_zvl128b`，并按 [6.1 节](01-vlen-vectorization.md#35-接入-coral-后端startscompilerpy-与-rvvvectorizepipeline-升级) 在 `start.S` 中开启 `mstatus.FS | mstatus.VS`（`0x6600`）。
4. **验证编译与反汇编**：编译通过后，用 `llvm-objdump -d --mattr=+m,+f,+zve32f,+zvl128b` 检查导出的 ELF 包含 `vsetvli` 与向量算术/归约指令。

## 3. 正式设备累计门禁（G5）

正式后端接通 [RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) 与 Coral 设备适配器后，执行完整累计回归（同时回归第 2–5 章标量/Block/JIT/结构化用例）：

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S5 --cumulative \
  --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/g5"
```

### 通过标准

- `S5.reduce_sum.n1000`、`S5.argmax.n5`、`S5.scan.jit` 等全部用例数值与保护字 100% 通过。
- 对 `signed sum` / `max` 保存同一装载 ELF 的反汇编和真实指令轨迹：执行 PC 必须落在当前 launch 区间，且能反向映射到 `.text` 可执行段的实际 RVV 机器码（详见 [证据协议](../../README.md#真实执行适配器协议版本2)）。
- 仅出现 `vsetvli` 配置指令但无实际向量计算指令不予通过。

## 4. 第 6 章收官实战：用 RVV 跑通官方 `01-vector-add.py`（`vfadd.vv` 端到端闭环）

完成 6.1–6.3 后，你可以**不必等到 8.3**，直接拿 Triton 官方 `python/tutorials/01-vector-add.py` 的原版 `add_kernel` 在 `coral-rvv-sim`（`VLEN=128`, `ZVE32F_ON`）上跑一次 **RVV 向量版端到端验收**，并与第 3–4 章的标量 RV32F（`fadd.s`）版本对比周期数和指令数：

> **关键切换检查（避免退回标量！）**：
> 第 3.1 节的 `BlockLowering.cpp` 会把一维 `tensor<BLOCK x T>` 提前标量化进 `scf.for`。在本节验证 RVV 版 `add_kernel` 时，务必确认：
> 1. `start.S` 已开启 `mstatus.FS | mstatus.VS`（`0x6600`）；
> 2. `compiler.py` 已切到 `-march=rv32imf_zicsr_zve32f_zvl128b`；
> 3. **开启 RVV 管线时跳过 3.1 的标量化 `BlockLowering`**，让 `add_kernel` 走 `Ch05 结构化 → RVVVectorizePipeline → CoralRV32VectorToLLVMPass`，否则反汇编只会看到标量 `fadd.s` 而非 `vfadd.vv`！

将下面脚本保存为 `third_party/coral/unittest/L06/official_vector_add_rvv.py` 并运行：

```python
import os
import re
import struct
import subprocess
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE, run_abi_v2_elf
from triton.compiler import ASTSource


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


def pack_f32(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(raw):
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


sdk = Path(os.environ.get("CORAL_LLVM_ROOT",
                          Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"))
out_dir = Path("/tmp/coral-ch06-vecadd")
out_dir.mkdir(parents=True, exist_ok=True)
target = GPUTarget("coral", "coral-rv32", 1)
guard_val = -9999.0

for block_size in (64, 128):
    source = ASTSource(
        add_kernel,
        {"x_ptr": "*fp32", "y_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": block_size},
    )
    compiled = triton.compile(source, target=target)
    elf = compiled.asm["elf"]
    elf_path = out_dir / f"add_kernel_rvv_b{block_size}.elf"
    elf_path.write_bytes(elf)

    # 1) 静态证据：确认真正生成 RVV 1.0 (Zve32f) 向量指令，而非标量 fadd.s 回退。
    dis = subprocess.check_output(
        [str(sdk / "bin/llvm-objdump"), "-d", "--mattr=+m,+f,+zve32f,+zvl128b", str(elf_path)],
        text=True,
    )
    assert re.search(r"\bvseti?vli\b", dis), "missing vsetvli/vsetivli"
    assert re.search(r"\bvle32\.v\b", dis), "missing vle32.v"
    assert re.search(r"\bvfadd\.vv\b", dis), "expected RVV vfadd.vv (check BlockLowering bypass)"
    assert re.search(r"\bvse32\.v\b", dis), "missing vse32.v"

    # 2) 动态 RTL 实跑（覆盖非整除尾块 + 4 个尾部哨兵保护，远小于 20 KiB DTCM 数据池）。
    for n in (37, 100):
        grid_x = (n + block_size - 1) // block_size
        xs = [float(i) * 0.5 - 3.0 for i in range(n)]
        ys = [float(i) * 1.25 + 1.0 for i in range(n)]
        guards = 4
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
            out_bytes = res.read_bytes(out_addr, (n + guards) * 4)
            init_out = unpack_f32(out_bytes)
            io_buf[out_off : out_off + (n + guards) * 4] = out_bytes

        expected = [a + b for a, b in zip(xs, ys)]
        assert init_out[:n] == expected, (block_size, n, init_out[:5], expected[:5])
        assert init_out[n:] == [guard_val] * guards, "tail guard corrupted!"
        print(f"PASS ch06 RVV 01-vector-add: BLOCK={block_size}, N={n}, grid={grid_x}, "
              f"last_cycles={res.core_cycles}, last_insns={res.retired_instructions}")
```

> **和 8.3 节的分工**：本节验收的是 **RVV 向量版（`vle32.v` / `vfadd.vv` / `vse32.v`）** `01-vector-add.py`；[8.3 节](../ch08-single-core-coverage/03-official-fp32-vector-add.md) 则保留 **标量 RV32F（`fadd.s`）基线对照** 与官方教程汇总回归（`core0_gallery.py`），你可以直接对比两者的 `core_cycles` / `retired_insns` 看到 RVV 向量化的加速比。

---

## 导航

- 上一节：[6.2 节：实现归约、向量化并列 argmax/argmin 与整数扫描](02-reduce-scan.md)
- 下一章：[7.1 节：提供 Coral 真实 dot 形状和类型契约](../ch07-matrix-zvt/01-dot-contract.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
