# 2.6 节：验收 2.5 的 ABI v2 ELF（Coral RTL 仿真）

## 1. 这节课做什么

直接把 [2.5 节](05-runtime-wrapper-and-elf.md) 用 `triton.compile()` 生成的**完整静态 RV32 ELF** 放到 Coral 真实单核 RTL 仿真器（`coral-rvv-sim`）上跑起来，并从 RTL 导出的 DTCM 内存镜像中读回 `done` 完成字与实际计算结果，完成第 2 章的端到端硬件仿真闭环。

本节的核心原则是**零重复造轮子**：
- **完全复用 2.5 在 `triton-coral` 里已经写好的 `start.S`、`link.ld`、`task_abi.h` 与 `entry_codegen.py`**，不重新写启动汇编，不重新写链接脚本，也不手写 C `main()` 重链 `.ll`；
- **只走真实 Coral 单核 Verilator RTL 仿真**，检查硬件 `status == "PASS"`、`fault == false`、`done == 1`、精确数值结果以及真实硬件 `retired_instructions` / `core_cycles`。

| 回归用例 | 来源小节 | 验证目标 | 预期结果 |
| --- | --- | --- | --- |
| `scalar_copy` | 2.2 | 无掩码 `i32` 读写 | 输入 `-37` → 输出 `-37` |
| `scalar_add(DELTA=7)` | 2.3 | `constexpr` 特化与 32 位回绕 | `11 + 7 = 18`；`2147483645 + 7 = -2147483644` |
| `mask_offset_copy_f32` | 2.4 | `tt.addptr` + `mask/other` 防越界 | `cond=0` 传空地址 `0x0` 绝不触发硬件 fault；`cond=1` 写回 `f_out[2]=3.5` 且哨兵不变 |
| `scalar_sum_positive` | 2.4 | 动态 `scf.for` + `scf.if` | 输入 `[-3, 4, -1, 9, 5]` → 输出 `18` |
| `scalar_hypot_f32` | 2.4 | RV32F 浮点运算与 `fsqrt.s` | 输入 `3.0, 4.0` → 输出 `5.0` |

## 2. 为什么 2.5 的 ELF 只需 2 步就能直接在 RTL 上跑通？

在真实多核芯片上，控制核会先将 2.5 生成的 `kernel.elf` 装进 core0 的 ITCM/DTCM，再通过总线把 `NcKernelArgs` 参数帧写进 `0x00010000`、把测试数据写进 DTCM，然后释放复位。

在独立单核 RTL 仿真器 `coral-rvv-sim` 下没有外部控制核，仿真器会直接加载 ELF 里的全部 `PT_LOAD` 段并从 `_start`（`0x00000000`）启动。因此只需满足两点：

1. **停核指令对齐（1 行确认）**：确认你 2.5 节的 `third_party/coral/backend/runtime/start.S` 在 `call kernel_entry` 之后、进入 `1: wfi; j 1b` 之前已包含 Coral 单核 RTL 停机指令 `.word 0x08000073`（`mpause`）：
   ```asm
     call kernel_entry
     .word 0x08000073   /* Coral core_mini_axi RTL 正常停机指令 mpause */
   1:
     wfi
     j 1b
   ```
2. **往 2.5 ELF 追加测试数据 `PT_LOAD` 段（不改代码与链接脚本）**：2.5 的 `link.ld` 已经把 `[0x00010000, 0x00010100)` 留给 `NcKernelArgs`，并把 `[0x00017000, 0x00018000)` 留给 4 KiB 栈。统一传输层 `backend/rtl_transport.py` 把打包好的 `NcKernelArgs`（`0x00010000`、`done` 在 `0x00010080`）与测试输入/输出缓冲（`0x00012000`）作为两个 `PT_LOAD` 段追加到 `compiled.asm["elf"]` 字节流末尾，原封不动执行 2.5 生成的每一条机器码；若传入 `save_elf="/tmp/run.elf"`，还会落盘自包含 ELF，方便直接运行 `coral-sim /tmp/run.elf` 或 `coral-rtl-sim /tmp/run.elf --trace`！

```text
triton.compile(ASTSource(fn, sig)) -> 2.5 原始 ELF（ITCM 0x0 + DATA 0x10100，零修改）
  │
  ▼  rtl_transport.py 追加 DTCM 测试数据段（0x10000 NcKernelArgs/done + 0x12000 I/O）
  │
  ▼  coral-rvv-sim kernel_rtl.elf --cycles=200000 --dump_memory=memory.bin
  │
  ▼  校验 CORAL_SIM_RESULT (status=PASS, halted=true, fault=false)
     + 从 memory.bin 读回 DTCM[0x10080] (done==1) 与 DTCM[0x12000..] 输出值
```

## 3. 一次性构建 Coral 单核 RTL 仿真器

在 `coralnpu` 仓库（`feat/coralnpu-sim` 分支）中只需构建一次 Verilator RTL 仿真器：

```bash
# Ubuntu / WSL 首次构建 Verilator FST 运行库需要系统头文件 lz4.h 与 zlib.h
sudo apt-get update && sudo apt-get install -y liblz4-dev zlib1g-dev

cd "${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu"
bash ./build-sim.sh --target rtl
```

构建完成后会在 `coralnpu/out/coral-sim/bin/` 生成 `coral-rvv-sim`（约 35 MB 的真实 Verilator/SystemC 单核 RTL 可执行文件）。

## 4. 放入统一 RTL 传输层并运行 2.6 回归脚本

把教程提供的唯一单核 RTL 传输模块 [examples/ch04/rtl_transport.py](../../examples/ch04/rtl_transport.py) 复制到 `third_party/coral/backend/rtl_transport.py`（全书第 2.6、3.2、4.1–4.4、5.6、8.3 全部复用这一份文件，零重复脚本）：

```bash
cp "${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}/ch04/rtl_transport.py" \
   third_party/coral/backend/rtl_transport.py
```

然后在你的 `triton-coral` 仓库中新增 `third_party/coral/unittest/L02/2-6.py`，直接编译 2.2–2.4 的 5 个标量 kernel 并逐个在 `coral-rvv-sim` 上实跑：

```python
import os
import struct

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource

target = GPUTarget("coral", "coral-rv32", 1)


@triton.jit
def scalar_copy(X, Y):
    tl.store(Y, tl.load(X))


@triton.jit
def scalar_add(X, Y, DELTA: tl.constexpr):
    tl.store(Y, tl.load(X) + DELTA)


@triton.jit
def mask_offset_copy_f32(X, Y, idx, cond):
    val = tl.load(X + idx, mask=cond, other=0.0)
    tl.store(Y + idx, val, mask=cond)


@triton.jit
def scalar_sum_positive(X, Y, N):
    acc = 0
    for i in range(0, N):
        v = tl.load(X + i)
        if v > 0:
            acc += v
    tl.store(Y, acc)


@triton.jit
def scalar_hypot_f32(X, Y, Out):
    a = tl.load(X)
    b = tl.load(Y)
    tl.store(Out, tl.sqrt(a * a + b * b))


def compile_elf(fn, signature, constexprs=None) -> bytes:
    src = ASTSource(fn, signature, constexprs=constexprs or {})
    return triton.compile(src, target=target).asm["elf"]


# 1. scalar_copy: -37 -> -37
elf_copy = compile_elf(scalar_copy, {"X": "*i32", "Y": "*i32"})
res = run_abi_v2_elf(
    elf_copy,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4],
    io_payload=struct.pack("<ii", -37, 1),
    save_elf="/tmp/coral-ch02/scalar_copy_runnable.elf",  # 可直接用 coral-sim 或 coral-rtl-sim 手动复现
)
(y,) = res.read_struct(IO_BASE_ADDR + 4, "<i")
assert res.done == 1 and y == -37, (res.done, y)
print(f"PASS scalar_copy: y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 2. scalar_add(DELTA=7): 11 + 7 = 18 & 32-bit wrap-around 2147483645 + 7 = -2147483644
elf_add7 = compile_elf(scalar_add, {"X": "*i32", "Y": "*i32"}, {"DELTA": 7})
for x_in, expected in ((11, 18), (2147483645, -2147483644)):
    res = run_abi_v2_elf(
        elf_add7,
        bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4],
        io_payload=struct.pack("<ii", x_in, -999),
    )
    (y,) = res.read_struct(IO_BASE_ADDR + 4, "<i")
    assert res.done == 1 and y == expected, (x_in, res.done, y)
    print(f"PASS scalar_add7({x_in}): y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 3. mask_offset_copy_f32: cond=0 传空地址 0x0 绝不 fault；cond=1 精准写回 f_out[2]
elf_mask = compile_elf(
    mask_offset_copy_f32, {"X": "*fp32", "Y": "*fp32", "idx": "i32", "cond": "i1"}
)
res0 = run_abi_v2_elf(elf_mask, bindings=[0, 0], scalars=[100, 0])
assert res0.done == 1
print(f"PASS mask_offset_copy_f32(cond=0, NULL safe): done={res0.done}, insns={res0.retired_instructions}, cycles={res0.core_cycles}")

res1 = run_abi_v2_elf(
    elf_mask,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 12],
    scalars=[2, 1],
    io_payload=struct.pack("<3f3f", 1.5, 2.5, 3.5, -1.0, -1.0, -1.0),
)
out_f = res1.read_struct(IO_BASE_ADDR + 12, "<3f")
assert res1.done == 1 and out_f == (-1.0, -1.0, 3.5), (res1.done, out_f)
print(f"PASS mask_offset_copy_f32(cond=1): out={out_f}, done={res1.done}, insns={res1.retired_instructions}, cycles={res1.core_cycles}")

# 4. scalar_sum_positive: [-3, 4, -1, 9, 5] -> 18
elf_sum = compile_elf(scalar_sum_positive, {"X": "*i32", "Y": "*i32", "N": "i32"})
res = run_abi_v2_elf(
    elf_sum,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 20],
    scalars=[5],
    io_payload=struct.pack("<5ii", -3, 4, -1, 9, 5, -999),
)
(y,) = res.read_struct(IO_BASE_ADDR + 20, "<i")
assert res.done == 1 and y == 18, (res.done, y)
print(f"PASS scalar_sum_positive: y={y}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")

# 5. scalar_hypot_f32: sqrt(3^2 + 4^2) = 5.0 (真实 RTL RV32F fsqrt.s)
elf_hypot = compile_elf(scalar_hypot_f32, {"X": "*fp32", "Y": "*fp32", "Out": "*fp32"})
res = run_abi_v2_elf(
    elf_hypot,
    bindings=[IO_BASE_ADDR, IO_BASE_ADDR + 4, IO_BASE_ADDR + 8],
    io_payload=struct.pack("<3f", 3.0, 4.0, 0.0),
)
(h,) = res.read_struct(IO_BASE_ADDR + 8, "<f")
assert res.done == 1 and abs(h - 5.0) < 1e-6, (res.done, h)
print(f"PASS scalar_hypot_f32 (fsqrt.s): h={h}, done={res.done}, insns={res.retired_instructions}, cycles={res.core_cycles}")
```

### 运行验收脚本

在 `triton-coral` 根目录执行：

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L02/2-6.py
```

预期终端依次打印全部 6 条 `PASS`，例如：

```text
PASS scalar_copy: y=-37, done=1, insns=..., cycles=...
PASS scalar_add7(11): y=18, done=1, insns=..., cycles=...
PASS scalar_add7(2147483645): y=-2147483644, done=1, insns=..., cycles=...
PASS mask_offset_copy_f32(cond=0, NULL safe): done=1, insns=..., cycles=...
PASS mask_offset_copy_f32(cond=1): out=(-1.0, -1.0, 3.5), done=1, insns=..., cycles=...
PASS scalar_sum_positive: y=18, done=1, insns=..., cycles=...
PASS scalar_hypot_f32 (fsqrt.s): h=5.0, done=1, insns=..., cycles=...
```

> **为什么 `cond=0` 传 `bindings=[0, 0], scalars=[100, 0]` 能验证 2.4 的掩码安全性？**
> 在 Coral RTL 上，地址 `0x00000000` 位于只读的 ITCM（而不是可写 DTCM），如果 2.4 节的 `StoreLowering` 没有把 `llvm.store` 包进 `scf.if` 分支里，硬件写 `0x0 + 400` 会直接触发非法访存异常（`fault=true`），`run_abi_v2_elf()` 会立刻报错中止。

## 5. 本章收口与后续章节衔接

至此，你已经用纯粹的编译器主线打通了**完整的标量 Triton 语法 → RV32 LLVM IR → 2.5 静态 RV32 ABI v2 ELF → 真实 Coral 单核 RTL 仿真执行与 DTCM 读回**闭环，全程没有引入任何重复的启动代码或链接脚本。

关于原本分散在底层集成中的两部分内容，已按职责归位到更合适的章节：
- **ELF32 `PT_LOAD` 段解析与 `.bss` 清零加载器**：放在 [第 4 章 4.1 节](../ch04-jit-runtime/01-driver-dispatch.md)（`runtime_elf.py`），随 `CoralUtils.load_binary()` 一起实现。
- **多级存储 DMA 与多核队列联调**：放在 [第 9 章](../ch09-single-core-memory/README.md) 与 [第 10 章](../ch10-multicore-rt/README.md)；已有宿主 AOT 打包与整机核验脚本仍保留在 [examples/ch02/check_pack.py](../../examples/ch02/check_pack.py) 与 [examples/ch02/check.py](../../examples/ch02/check.py) 供查阅。（`elf`/`pack`/`core0` 是 2.5 之后的检查点；骨架阶段会因 `make_elf()` 返回占位字节而失败，属预期。）

下一步进入 [第 3 章：ABI v2、Block、Mask 与 core0 逻辑 Grid](../ch03-block-mask/00-abi-v2-program-context.md)，把单标量扩展到一维规则张量 Block 与三维逻辑 Grid。
