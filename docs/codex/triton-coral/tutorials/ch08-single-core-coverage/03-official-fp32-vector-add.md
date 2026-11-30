# 8.3 节：在 Coral 计算核运行官方 FP32 Vector Add

## 1. 这节课做什么

`S9-03` 把 Triton 官方 `python/tutorials/01-vector-add.py` 的原版 `add_kernel` 直接编译到 Coral 计算核并跑通数值与保护区验收。

> **与第 2–3 章的直接承接（无需重复造轮子）**：
> 在你已经完成的 [2.4 节](../ch02-scalar-single-core/04-full-scalar-and-scf.md)、[2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md)、[3.0 节](../ch03-block-mask/00-abi-v2-program-context.md) 和 [3.1 节](../ch03-block-mask/01-vector-add-loop.md) 中，**正式后端已经原生具备跑通官方 FP32 `add_kernel` 的全部能力**：
> - `2.4` 已支持 `*f32` 全局指针、`AddPtrLowering`、`arith.addf` 与带 `scf.if` 保护的 `Load/StoreLowering`；
> - `2.5` 的 `start.S` 已开启 RV32F 浮点状态（`mstatus.FS = 0x6000` + `fscsr zero`），`entry_codegen.py` 已支持 `*f32` 指针与 `i32` 标量；
> - `3.0` 已接通 `tl.program_id(0)` 与 `with_context=True`；
> - `3.1` 的通用 `BlockLowering.cpp` 已把一维 `tensor<BLOCK x f32>` 自动标量化进 `scf.for` 复用 2.4 降级。
>
> 因此，**本节不需要再往 `TritonCoralToLLVM.cpp` 塞入专用的 `Fp32VectorAdd.cpp`，也不需要新建重复的 `fp32_start.S` 或 `fp32_entry.c`**——直接用现有后端即可把上游官方源码编成 RV32F ELF！

## 2. 用现有主线后端直接编译官方 `01-vector-add.py`

确认你的 `third_party/coral/` 已包含 2.4–3.1 的代码后，直接运行下面脚本加载上游 `python/tutorials/01-vector-add.py` 的原版 `add_kernel`（或使用等价签名）并验证 RV32F 汇编与 ELF：

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


# 与上游 python/tutorials/01-vector-add.py 完全一致的 kernel 定义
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

验收检查项（对齐第 3 章 3.2/3.4 节与第 4 章 4.1 节的契约）：

| 检查项 | 通过条件 |
| --- | --- |
| **TTIR / LLIR** | FP32、`arith.addf`、共享 mask、条件跳转保护的 `load float` / `store float`（无越界读）。 |
| **RV32F 反汇编** | `add_kernel` 可见 `flw`、`fadd.s`、`fsw`，入口 `_start` 可见 `mstatus.FS` 使能，`kernel_entry` 末见 `fence rw,rw`。 |
| **数值与边界** | `BLOCK_SIZE=64` 与 `128` 覆盖空 Grid、全假 mask、尾块、两侧哨兵保护区、精确原地别名（`out == x`）以及运行时拒绝部分错位重叠。 |

## 4. 独立对照参考脚本（可选）

教程仓的 `examples/ch08/` 还保留了一套早期的隔离验证原型（[upstream_vector.py](../../examples/ch08/upstream_vector.py)、[Fp32VectorAdd.cpp](../../examples/ch08/Fp32VectorAdd.cpp)、[fp32_start.S](../../examples/ch08/fp32_start.S)、[fp32_entry.c](../../examples/ch08/fp32_entry.c)），用于在不修改主线后端的独立临时目录里核对 8 组数值与保护区断言：

```bash
cd "${CORAL_WORKSPACE:-$HOME/work/coral}/triton-coral"
guide="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}"
.venv/bin/python -B "$guide/ch08/upstream_vector.py" --repo "$PWD" \
  --sdk ../coralnpu-compiler/out/llvm-zvt/install --out /tmp/coral-fp32
```

> 正式后端无需把 `Fp32VectorAdd.cpp` 复制进 `TritonCoralToLLVM.cpp`；当第 5–6 章结构化与 RVV 向量化主线收敛后，官方 FP32 `add_kernel` 进一步自动从标量 `flw/fadd.s/fsw` 升级为 RVV 向量访存与加法，复用同一组输入与断言即可。

下一节在 FP32 路线接入 Softmax、Dropout 与 LayerNorm：[8.4 节：在 FP32 路线接入 Softmax、Dropout 与 LayerNorm](04-softmax-dropout-layernorm.md)。
