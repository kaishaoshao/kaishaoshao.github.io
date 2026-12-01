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

> **核心安全铁律**：如果错误地把 masked load 降成“先无条件 `llvm.load` 再 `llvm.select %ok, %loaded, 7`”，即使最终结果里 lane `3..15` 看起来也是 `7`，硬件在 lane `3..15` 仍然触发了越界物理读（在受保护内存区或只读窗口边界会直接引发总线故障或段错误）！

## 3. 编译并用空指针/边界哨兵实测验证

把下面存为 `/tmp/coral-ch03/test_masked_other.py`，直接用你的真实 C++ Pass 编译 `masked_other` 与 `S2.mask.n0.b16`（`N=0` 全假掩码）：

```python
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit(do_not_specialize=("N",))
def masked_other(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    val = tl.load(X + offs, mask=offs < N, other=7)
    tl.store(Y + offs, val)


source = ASTSource(
    masked_other,
    {"X": "*i32", "Y": "*i32", "N": "i32", "BLOCK": "constexpr"},
    constexprs={"BLOCK": 16},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
llir = compiled.asm["llir"]
Path("/tmp/coral-ch03/masked_other.ll").write_text(llir)
print(llir)

# 确认 LLVM IR 中存在条件跳转 br i1 和接收 load/7 的 phi i32，且 store 在合流块执行。
assert "br i1" in llir and "phi i32" in llir and "store i32" in llir
print("PASS: masked_other lowered with guarded load + phi(other=7) + unmasked store")
```

```bash
sdk="${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu-compiler/out/llvm-zvt/install"
CORAL_LLVM_ROOT="$sdk" TRITON_BACKENDS_IN_TREE=1 TRITON_ALWAYS_COMPILE=1   .venv/bin/python /tmp/coral-ch03/test_masked_other.py

# 同时自检宿主侧访存轨迹校验器（确保越界读/写会被拦截）
"$CORAL_PYTHON" -B -m unittest discover -s "$CORAL_TUTORIAL" -p test_suite.py   -k test_mask_rejects_read_or_write_in_padding -v
```

如果把 `masked_other.ll` 放到 QEMU 中运行、传入 `N = 0` 且 `X = NULL`（空指针），程序不仅不会崩溃，还会把 `Y[0..15]` 全部安全填成 `7`——这就是对“被屏蔽 lane 绝不碰内存”最硬的证明。下一节把单个 program 扩展成一至三维逻辑 Grid：[3.3 让 core0 顺序执行一至三维逻辑 Grid](03-sequential-multi-program.md)。
