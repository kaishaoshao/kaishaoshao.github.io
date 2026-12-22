# 8.3 节：在 Coral 计算核运行官方 FP32 Vector Add

## 1. 这节课做什么

`S9-03` 把 Triton 官方 `python/tutorials/01-vector-add.py` 的原版 `add_kernel` 直接编译到 Coral 计算核并跑通数值与保护区验收。

> **与第 2–6 章的分工说明**：
> - **标量 RV32F 基线**：在 [2.4–3.1 节](../ch03-block-mask/01-vector-add-loop.md) 中已能直接编出标量 `fadd.s` 版 `add_kernel`；
> - **RVV 向量版（`vfadd.vv`）**：完成第 6 章后，建议优先在 [6.3 节第 4 节](../ch06-vector-rvv/03-rvv-instructions.md#4-第-6-章收官实战用-rvv-跑通官方-01-vector-addpyvfaddvv-端到端闭环) 直接跑通 RVV 版官方 `01-vector-add.py` 并对比周期数与指令数；
> - 本节（`8.3`）保留标量 RV32F 基线与官方教程汇总回归（`core0_gallery.py`）。注意若与 Ch06/Ch07 共用 `start.S`，应保留 `mstatus = 0x6600`（FS+VS）或 `0x60006600`（FS+VS+Zvt），不要回退成纯 `0x6000`。

> **与第 2–3 章的直接承接（无需重复造轮子）**：
> 在你已经完成的 [2.4 节](../ch02-scalar-single-core/04-full-scalar-and-scf.md)、[2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md)、[3.0 节](../ch03-block-mask/00-abi-v2-program-context.md) 和 [3.1 节](../ch03-block-mask/01-vector-add-loop.md) 中，**正式后端已经原生具备跑通官方 FP32 `add_kernel` 的全部能力**：
> - `2.4` 已支持 `*f32` 全局指针、`AddPtrLowering`、`arith.addf` 与带 `scf.if` 保护的 `Load/StoreLowering`；
> - `2.5` 的 `start.S` 已开启 RV32F 浮点状态（`mstatus.FS = 0x6000` + `csrw 0x003, zero`），`entry_codegen.py` 已支持 `*f32` 指针与 `i32` 标量；
> - `3.0` 已接通 `tl.program_id(0)` 与 `with_context=True`；
> - `3.1` 的通用 `BlockLowering.cpp` 已把一维 `tensor<BLOCK x f32>` 自动标量化进 `scf.for` 复用 2.4 降级。
>
> 因此，**本节不需要再往 `TritonCoralToLLVM.cpp` 塞入专用的 `Fp32VectorAdd.cpp`，也不需要新建重复的 `fp32_start.S` 或 `fp32_entry.c`**——直接用现有后端即可把上游官方源码编成 RV32F ELF！（本节实际上在学完第 4 章后即可提前运行；放在 8.3–8.5 是为了将 Triton 官方 `python/tutorials` 端到端实战检验集中编排：`01-vector-add` → `02-fused-softmax` / `04-dropout` / `05-layer-norm` → `03-matmul` / `06-fused-attention`。）

## 2. 用现有主线后端直接编译官方 `01-vector-add.py`

确认你的 `third_party/coral/` 已包含 2.4–3.1 的代码后，下方 AOT 冒烟以同一计算与访存逻辑生成 LLVM IR 和 ELF。要直接加载上游文件并执行原始 kernel，可直接复用第 4 章的 `Core0RtlTransport`（真实单核 RTL）或第 3 节的官方用例校验脚本。

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


# 使用上游 add_kernel 的计算与访存逻辑，固定 n_elements 为运行时参数。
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


target = GPUTarget("coral", "coral-rv32", 1)
out_dir = Path("/tmp/coral-ch08")
out_dir.mkdir(parents=True, exist_ok=True)

for block_size in (64, 128):
    source = ASTSource(
        add_kernel,
        {"x_ptr": "*fp32", "y_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": block_size},
    )
    compiled = triton.compile(source, target=target)
    llir = compiled.asm["llir"]
    elf = compiled.asm["elf"]
    assert "fadd float" in llir, "expected RV32F fadd float"
    assert elf.startswith(b"\x7fELF"), "expected real RV32 ELF"
    (out_dir / f"add_kernel_b{block_size}.ll").write_text(llir, encoding="utf-8")
    (out_dir / f"add_kernel_b{block_size}.elf").write_bytes(elf)
    print(f"PASS: official FP32 add_kernel (BLOCK_SIZE={block_size}, {len(elf)} bytes)")
```

## 3. 检查 RV32F 指令与保护区 / 精确原地语义

```bash
sdk="${LLVM_SYSPATH:-${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install}"
"$sdk/bin/llvm-objdump" -d /tmp/coral-ch08/add_kernel_b64.elf | grep -E 'flw|fadd\.s|fsw|fence'
```

从 `triton-coral` 根目录运行原始上游 kernel 的 QEMU 测试：

```bash
export CORAL_LLVM_ROOT="$PWD/../coralnpu-compiler/out/llvm-zvt/install"
guide="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to docs/codex/triton-coral/examples}"
report="$(mktemp -d /tmp/coral-fp32-qemu-XXXXXX)/report"
.venv/bin/python "$guide/ch08/core0_gallery.py" --repo "$PWD" --out "$report" \
  --case vector.add.b64 --case vector.add.b128
```

`summary.json` 逐组记录 ELF 路径、SHA256 和 core0 启动次数。通过条件如下。

| 检查项 | 通过条件 |
| --- | --- |
| **TTIR / LLIR** | FP32、`arith.addf`、共享 mask、条件跳转保护的 `load float` / `store float`（无越界读）。 |
| **RV32F 反汇编** | `add_kernel` 标量基线可见 `fadd.s`（RVV 版见 [6.3 节第 4 节](../ch06-vector-rvv/03-rvv-instructions.md#4-第-6-章收官实战用-rvv-跑通官方-01-vector-addpyvfaddvv-端到端闭环) 验证 `vfadd.vv`）。未证明 4 字节对齐时，LLVM 可以用 `lbu/sb` 拼拆 FP32。入口启用 `mstatus.FS`（合并 RVV/Zvt 后为 `0x6600` / `0x60006600`），`kernel_entry` 在写完成前执行 `fence rw,rw`。 |
| **数值与边界** | 正式后端经 `Core0RtlTransport`（单核 RTL）核对 `BLOCK_SIZE=64/128` 的零 Grid、完整块、尾块和输出尾部哨兵。第 4 节再对照全假 mask、双侧哨兵、精确原地和错位重叠诊断。 |

## 4. 独立对照参考脚本（可选）

教程仓的 `examples/ch08/` 还保留了一套早期的隔离验证原型（[upstream_vector.py](../../examples/ch08/upstream_vector.py)、[Fp32VectorAdd.cpp](../../examples/ch08/Fp32VectorAdd.cpp)、[fp32_start.S](../../examples/ch08/fp32_start.S)、[fp32_entry.c](../../examples/ch08/fp32_entry.c)），用于在不修改主线后端的独立临时目录里核对 8 组数值与保护区断言：

```bash
cd "${CORAL_WORKSPACE:-$HOME/work/coral}/triton-coral"
guide="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}"
.venv/bin/python -B "$guide/ch08/upstream_vector.py" --repo "$PWD" \
  --sdk ../coralnpu-compiler/out/llvm-zvt/install --out /tmp/coral-fp32
```

> 正式后端无需把 `Fp32VectorAdd.cpp` 复制进 `TritonCoralToLLVM.cpp`；当第 5–6 章结构化与 RVV 向量化主线收敛后，官方 FP32 `add_kernel` 可增加 RVV 向量访存与加法路径，复用这些输入和断言核对数值及实际生成的指令。

下一节在 FP32 路线接入 Softmax、Dropout 与 LayerNorm：[8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](04-softmax-dropout-layernorm.md)。
