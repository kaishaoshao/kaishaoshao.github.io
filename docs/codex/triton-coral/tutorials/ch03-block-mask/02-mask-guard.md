# 3.2 节：Block 按 Lane 掩码防越界与显式 other 语义

## 1. 这节课做什么

一维 Block 中最容易出硬件/内存安全 Bug 的地方是**尾块掩码**。以 `masked_other` 为例：输入 `X` 只有 `N=3` 个元素，但 `BLOCK=16`，且 `tl.store` **没有 mask**：

```python
@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    # 只有 lane 0..2 允许读 X；lane 3..15 绝不能碰内存 X，直接产出 other=7！
    x = tl.load(X + offs, mask=offs < N, other=7)
    # store 没有 mask：全部 16 个 lane 都会写入 Y，因此 Y = [X[0], X[1], X[2], 7, 7, ..., 7]。
    tl.store(Y + offs, x)
```

### 本节要写哪些文件

| 位置 | 要写的代码 |
| --- | --- |
| `third_party/coral/unittest/L03/test_masked_other.py` | 第 3 节的完整 Triton kernel 编译与 Coral RTL 实跑断言（直接复用 2.5 的 `start.S`/`link.ld` 与 [2.6 的 `run_rtl_elf.py`](../../examples/ch02/run_rtl_elf.py)，不重写任何汇编或 C 驱动）。 |

编译器实现已在前两节完成：[3.1 的 `BlockLowering.cpp`](01-vector-add-loop.md#312-新建-blockloweringcpp) 通过 `mapValue` 传递每个 lane 的 `mask` 与 `other`，[2.4 的 `LoadLowering`](../ch02-scalar-single-core/04-full-scalar-and-scf.md) 在 `mask` 为真时读内存、为假时产出 `other`。本节直接把 `triton.compile()` 生成的静态 RV32 ELF 放到 Coral 单核 RTL 仿真器上实跑，验证部分有效掩码与全假掩码语义。

## 2. 追踪 3.1 + 2.4 如何自动保护被屏蔽的 Lane

在 [3.1 节](01-vector-add-loop.md) 的 `scalarize1DBlocks` 配合 [2.4 节](../ch02-scalar-single-core/04-full-scalar-and-scf.md) 的 `LoadLowering`/`StoreLowering` 下，`masked_other` 会经历两步完全透明的降级：

### 第一步：`scalarize1DBlocks` 把张量转成 `scf.for` 内的标量 `tt.load` / `tt.store`

```mlir
scf.for %lane = %c0 to %c16 step %c1 : i32 {
  %ok = arith.cmpi slt, %lane, %N : i32
  %src = tt.addptr %X, %lane : !tt.ptr<i32>, i32
  // 注意：tt.load 携带了 %ok 和 %c7，而 tt.store 没有 mask！
  %val = tt.load %src, %ok, %c7 : !tt.ptr<i32>
  %dst = tt.addptr %Y, %lane : !tt.ptr<i32>, i32
  tt.store %dst, %val : !tt.ptr<i32>
}
```

### 第二步：2.4 节的 `LoadLowering` 把 `tt.load` 包进 `scf.if`，再由 `SCFToControlFlow` 降为条件跳转

```mlir
%val = scf.if %ok -> (i32) {
  // 只有 %ok == true（lane 0..2）才会真正执行 llvm.load！
  %loaded = llvm.load %src_llvm {alignment = 1 : i64} : !llvm.ptr -> i32
  scf.yield %loaded : i32
} else {
  // lane 3..15 不访问 X，直接产出 7。
  scf.yield %c7 : i32
}
// store 没有 mask，在 if 合流（LLVM phi 节点）后无条件写出全部 16 项。
llvm.store %val, %dst_llvm {alignment = 1 : i64} : i32, !llvm.ptr
```

> **核心安全铁律**：如果错误地把 masked load 降成“先无条件 `llvm.load` 再 `llvm.select %ok, %loaded, 7`”，即使最终结果里 lane `3..15` 看起来也是 `7`，硬件在 lane `3..15` 仍然触发了越界物理读（在受保护内存区或非法地址会直接引发硬件总线异常）！

## 3. 直接用 2.5 ELF 在 Coral RTL 上验收尾块与全假掩码

先通过 3.1 的 `compile_vector_add.py`。将下方完整测试保存为 `third_party/coral/unittest/L03/test_masked_other.py`：它直接取 `compiled.asm["elf"]`（复用 2.5 的 `start.S`、`entry_codegen.py` 与 `link.ld`），通过 [2.6 的 `run_rtl_elf.py`](../../examples/ch02/run_rtl_elf.py) 跑在真实 `coral-rvv-sim` 上：

- **用例 1（部分有效掩码，`N=3, BLOCK=16`）**：输入 `X = [11, -2, 35]`，输出 `Y` 长度 17（第 17 项 `Y[16]` 预填哨兵 `-999`），验证 `Y[0..2] == [11, -2, 35]`、`Y[3..15] == [7] * 13` 且 `Y[16] == -999`；
- **用例 2（全假掩码，`N=0, BLOCK=16`）**：输入指针故意传非法地址 `0xFFFF0000`（不在 Coral 内存图内），若编译器没有把 `llvm.load` 保护在 `scf.if` 内，RTL 会立即触发硬件 `fault=true`；合法实现则安全写出 `Y[0..15] == [7] * 16` 且 `Y[16] == -999`。

```python
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

# 复用 2.6 的 run_rtl_elf.py（支持 CORAL_TUTORIAL_CH02 或同目录拷贝）
tutorial_ch02 = os.environ.get("CORAL_TUTORIAL_CH02")
if tutorial_ch02:
    sys.path.insert(0, tutorial_ch02)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "L02"))

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from run_rtl_elf import IO_BASE_ADDR, run_abi_v2_elf


@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    val = tl.load(X + offs, mask=offs < N, other=7)
    tl.store(Y + offs, val)


source = ASTSource(
    masked_other,
    {"X": "*i32", "Y": "*i32", "N": "i32"},
    constexprs={"BLOCK": 16},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
elf = compiled.asm["elf"]
assert elf.startswith(b"\x7fELF")

# 1. 部分有效掩码：N=3，X=[11, -2, 35]，Y[0..16] 预填 -999（Y[16] 为尾部哨兵）
x_addr = IO_BASE_ADDR
y_addr = IO_BASE_ADDR + 3 * 4
payload1 = struct.pack("<3i17i", 11, -2, 35, *([-999] * 17))
res1 = run_abi_v2_elf(elf, bindings=[x_addr, y_addr], scalars=[3], io_payload=payload1)
y1 = list(res1.read_struct(y_addr, "<17i"))
assert res1.done == 1
assert y1[:16] == [11, -2, 35] + [7] * 13, y1[:16]
assert y1[16] == -999, f"sentinel corrupted: {y1[16]}"
print(f"PASS masked_other(N=3): done=1, insns={res1.retired_instructions}, cycles={res1.core_cycles}")

# 2. 全假掩码：N=0，X 故意传非法高地址 0xFFFF0000（若误读会立刻触发 RTL fault）
payload2 = struct.pack("<17i", *([-999] * 17))
res2 = run_abi_v2_elf(elf, bindings=[0xFFFF0000, IO_BASE_ADDR], scalars=[0], io_payload=payload2)
y2 = list(res2.read_struct(IO_BASE_ADDR, "<17i"))
assert res2.done == 1
assert y2[:16] == [7] * 16, y2[:16]
assert y2[16] == -999, f"sentinel corrupted: {y2[16]}"
print(f"PASS masked_other(N=0, unmapped X safe): done=1, insns={res2.retired_instructions}, cycles={res2.core_cycles}")
```

在 `triton-coral` 根目录运行：

```bash
export CORAL_TUTORIAL_CH02="${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}/ch02"
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/test_masked_other.py
```

预期终端打印两条 `PASS` 以及真实 RTL 指令数与周期数。

接下来在同一个 core0 上顺序执行多个逻辑 program：[3.3 节：顺序执行逻辑 Grid](03-sequential-multi-program.md)。
