# 3.0 节：在 core0 接通运行时参数与逻辑坐标

## 1. 这节课做什么

`S2-00` 将 [2.4 的固定二指针入口](../ch02-scalar-single-core/04-runtime-wrapper.md) 扩展到 `block_add(X, Y, N, DELTA, BLOCK)`。先把运行时的 `X/Y/N` 按顺序传给设备函数，再多传一个指向 v2 帧的内部参数，供 `tl.program_id` 和 `tl.num_programs` lowering 使用。三指针 `vector_add` 和单输出指针的网格样例使用同一个生成器。

| 改动位置 | 这一课的交付 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 放宽 `FuncLowering` 的双指针限制。转换 public void 函数后追加 context 参数，按轴从帧读取逻辑坐标。 |
| `third_party/coral/backend/compiler.py` | 在 `make_llir()` 记录转换前的运行时参数类型与顺序，在 `make_elf()` 生成对应入口。 |
| `third_party/coral/backend/runtime/` | 复用 `start.S`、`task_abi.h` 和 `link.ld`。本节在隔离目录验证生成的 C 入口。控制核的连续启动见 [3.3](03-sequential-multi-program.md)。 |

开始本章前，先确认 2.2 的标量 store、2.4 的入口包装和 2.5 的静态 ELF 已经通过各自的测试。建议先用一个标量 kernel 打通坐标读取，再加 3.1 的 tensor block。下文分别检查真实 Triton 编译、独立生成的 ABI 入口和参考 IR。

## 2. 生成和 LLVM 签名一致的入口

`constexpr` 在生成 TTIR 时已特化。取实际 `tt.func` 的参数类型，或在 AOT 驱动构造 `ASTSource` 时按 kernel 的形参索引保留参数类型，去掉 `constexpr`，并与 TTIR 的函数签名核对。参数类型序列要和 kernel 符号一起传给 `make_elf()`。实际绑定按序消费两套槽位，不能先调用所有指针，再调用所有标量。

在 `backend/compiler.py` 的 `make_llir()` 中，把下面几行放在 `pm.run()` 之前。`get_function_signature()` 是当前 Triton Python 绑定提供的接口。可用它替换 ch02 中用于取入口名的文本正则。指针地址空间仍由 C++ 转换检查。

```python
    name = src.get_entry_func_name()
    if not name:
      raise ValueError("no public Coral kernel in TTIR")
    # 此时模块仍是 TTIR，签名中只保留运行时参数。
    metadata["name"] = name
    metadata["v2_arg_kinds"] = src.get_function_signature(src.get_function(name))
```

在 `make_elf()` 的临时目录中，将 2.5 编译的固定 `entry.c` 换成生成文件。保留原有 SDK 和链接脚本，入口已经直接引用实际符号，可以移除 `--defsym=coral_kernel=...`。将生成器放在 `compiler.py`。如果移除旧的固定 `entry.c`，也在 `_RUNTIME_FILES` 中移除该条目。保留对 `start.S`、`task_abi.h` 和 `link.ld` 的缓存依赖。

```python
      entry_c = work / "entry.c"
      entry_c.write_text(emit_v2_entry(name, metadata["v2_arg_kinds"]), encoding="utf-8")
      run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
          "-I", str(_RUNTIME), "-c", str(entry_c), "-o", str(entry))
```

先按 [第一次运行](../../README.md#第一次运行) 设置环境。在同一个 shell 准备后续三节复用的目录。

```bash
export TRITON_BACKENDS_IN_TREE=1 TRITON_DEFAULT_BACKEND=coral
s2="$CORAL_TEST_OUT/ch03"
mkdir -p "$s2"
```

把下面的 Python 源码存为 `"$s2/v2_entry.py"`。接到正式后端时，可以在 `make_elf()` 的临时目录写生成的 `entry.c`，沿用 2.5 的编译与静态链接命令。

```python
import re


def emit_v2_entry(symbol, kinds):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("invalid Coral kernel symbol")
    types = []
    operands = []
    binding = scalar = 0
    # 按函数形参顺序组装实参，设备帧的两类槽位分别计数。
    for kind in kinds:
        if kind == "*i32" and binding < 3:
            types.append("int32_t *")
            operands.append(f"(int32_t *)(uintptr_t)args->bindings[{binding}]")
            binding += 1
        elif kind == "i32" and scalar < 4:
            types.append("uint32_t")
            operands.append(f"args->scalars[{scalar}]")
            scalar += 1
        else:
            raise ValueError("unsupported v2 argument type or too many slots")
    # 隐藏参数指向整份 ABI 帧，坐标直接从其中读取。
    types.append("const NcKernelArgs *")
    operands.append("args")

    return f'''#include <stddef.h>
#include <stdint.h>
#include "task_abi.h"

_Static_assert(sizeof(uintptr_t) == 4, "expected RV32");
_Static_assert(sizeof(NcKernelArgs) == 68, "expected v2 frame");
_Static_assert(offsetof(NcKernelArgs, program_id) == 8, "unexpected program_id");
_Static_assert(offsetof(NcKernelArgs, grid) == 20, "unexpected grid");

extern void {symbol}({", ".join(types)});

void kernel_entry(const NcKernelArgs *args) {{
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args))
    return;
  {symbol}({", ".join(operands)});
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1u;
}}
'''
```

`uint32_t` 形参把 v2 槽中的 32 位原样送进 LLVM `i32`；比较按 TTIR 的谓词决定有符号或无符号。`args` 是设备本地帧指针，由 `_start` 传给 `kernel_entry()`，不占 `bindings[]` 或 `scalars[]`。对于 `vector_add`，调用顺序是 `X, Y, Z, N, args`。若形参是 `X, i32, Y`，生成器会按 `bindings[0], scalars[0], bindings[1]` 交错传参。编译缓存要随 ABI、入口生成逻辑和影响代码的特化信息变化。

## 3. 在 pass 中接逻辑坐标

在 `FuncLowering::matchAndRewrite()` 中，替换 2.4 的固定二指针检查，沿用 2.2 的 `isGlobalI32Pointer()`。原有的 public、非外部定义和 void 返回检查继续保留。

```cpp
    unsigned bindings = 0;
    unsigned scalars = 0;
    for (Type input : op.getFunctionType().getInputs()) {
      if (isGlobalI32Pointer(input))
        ++bindings;
      else if (input.isInteger(32))
        ++scalars;
      else
        return rewriter.notifyMatchFailure(op, "expected v2 *i32 or i32 argument");
    }
    if (bindings > 3 || scalars > 4)
      return rewriter.notifyMatchFailure(op, "v2 argument slots exceeded");
```

调用 2.1 的 `convertFuncOpToLLVMFuncOp()` 后、擦除原函数前，追加隐藏的 LLVM 指针参数。`insertArgument()` 同步修改函数类型和入口块，后续坐标 pattern 可读取入口块的最后一个参数。

```cpp
    // 追加在最后，保留生成的 C wrapper 所用的参数顺序。
    auto contextType = LLVM::LLVMPointerType::get(rewriter.getContext());
    if (failed(function->insertArgument(function->getNumArguments(),
                                        contextType, DictionaryAttr{}, op.getLoc())))
      return failure();
```

把 `tt.get_program_id axis` 映射到 `program_id[axis]`，把 `tt.get_num_programs axis` 映射到 `grid[axis]`。在同一个匿名命名空间中，紧接 `FuncLowering` 后加入以下 pattern。`GetProgramIdOp` 使用 `firstWord=2`，`GetNumProgramsOp` 使用 `firstWord=5`。先转换父函数以提供隐藏参数，找不到已转换父函数时报告匹配失败。

```cpp
template <typename Op, int firstWord>
struct ContextFieldLowering : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  using typename OpConversionPattern<Op>::OpAdaptor;

  LogicalResult matchAndRewrite(Op op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto function = op->template getParentOfType<LLVM::LLVMFuncOp>();
    if (!function || function.getNumArguments() == 0)
      return rewriter.notifyMatchFailure(op, "expected an LLVM function with ABI context");

    const auto axis = static_cast<int>(op.getAxis());
    if (axis < 0 || axis > 2)
      return rewriter.notifyMatchFailure(op, "expected a program axis from x to z");
    Value context = function.getArgument(function.getNumArguments() - 1);
    auto ptr = dyn_cast<LLVM::LLVMPointerType>(context.getType());
    if (!ptr)
      return rewriter.notifyMatchFailure(op, "expected an ABI context pointer");

    // 帧按 i32 字索引，GEP 会将该索引乘以 4。
    auto i32 = rewriter.getI32Type();
    auto addr = LLVM::GEPOp::create(rewriter, op.getLoc(), ptr, i32, context,
                                   ArrayRef<LLVM::GEPArg>{firstWord + axis});
    rewriter.replaceOp(op, LLVM::LoadOp::create(rewriter, op.getLoc(), i32,
                                               addr.getResult(), /*alignment=*/4));
    return success();
  }
};
```

在 `runOnOperation()` 的 `patterns.add` 后追加注册。

```cpp
    patterns.add<ContextFieldLowering<tt::GetProgramIdOp, 2>,
                 ContextFieldLowering<tt::GetNumProgramsOp, 5>>(converter, &context);
```

下例是 `tl.program_id(0)` 的预期 IR，`2` 是字偏移，乘 4 后对应第 8 字节。`tl.num_programs(0)` 的字偏移为 `5`。 [v2 字段表](../ch01-skeleton/02-abi-contract.md#3-顺着一次启动读代码)

```mlir
%pid_ptr = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i32
%pid = llvm.load %pid_ptr {alignment = 4 : i64} : !llvm.ptr -> i32
```

## 4. 先用真实 Triton kernel 验证坐标降级

把下面存成 `"$s2/pid_only.py"`。它使用 ch02 已实现的标量 store。加完本课的 C++ 与 Python 修改后，在 Triton 根目录增量编译，然后运行这段程序。

```python
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def pid_only(Y):
    tl.store(Y, tl.program_id(0))


# 设备函数实际接收 Y 与编译器追加的 ABI context。
source = ASTSource(pid_only, {"Y": "*i32"})
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
print(compiled.asm["llir"])
assert compiled.asm["elf"].startswith(b"\x7fELF")
```

沿用 [1.1 的增量脚本](../ch01-skeleton/01-toolchain-discovery.md) 构建并更新 venv 导入的扩展。其他安装可用 `CORAL_BUILD_DIR` 指定已有 CMake build 目录。本例应在同一个 `pid_only` 函数内看到从 context 的第 2 个字偏移读取坐标，再向 `Y` 执行 `store i32`。

```sh
cd "$CORAL_REPO"
export CORAL_LLVM_ROOT="$CORAL_REPO/../coralnpu-compiler/out/llvm-zvt/install"
./scripts/build-coral.sh
TRITON_ALWAYS_COMPILE=1 "$CORAL_PYTHON" "$s2/pid_only.py"
```

## 5. 检查帧、符号与源码 TTIR

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.abi-grid-tail --case S2.vector-add --output "$s2/front"
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" \
  --stage S2 --case S2.abi-grid-tail --emit-only --output "$s2/request"

chip="$CORAL_REPO/../coralnpu"
PYTHONPATH="$s2:$CORAL_TUTORIAL" "$CORAL_PYTHON" - "$s2" <<'PY'
import struct
import sys
from pathlib import Path

from abi import pack_frame
from v2_entry import emit_v2_entry

out = Path(sys.argv[1])
(out / "vector-entry.c").write_text(emit_v2_entry("vector_add", ["*i32"] * 3 + ["i32"]))
(out / "other-entry.c").write_text(emit_v2_entry("masked_other", ["*i32", "*i32", "i32"]))
for pid in (0, 1):
    # 只改变逻辑 pid；同一个 core0 复用 binding、N 和完成地址。
    frame = pack_frame(2, [0x20000000, 0x20000404], [17],
                       program_id=[pid, 0, 0], grid=[2, 1, 1], core_id=0, done=0x20000c00)
    assert struct.unpack("<17I", frame) == (
        2, 68, pid, 0, 0, 2, 1, 1, 0, 0x20000000, 0x20000404, 0, 17, 0, 0, 0, 0x20000c00)
    (out / f"tail-frame-{pid}.bin").write_bytes(frame)
PY

"$CORAL_LLVM_BUILD/bin/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -ffreestanding -O2 -I"$chip/experiments/multicore/device" \
  -c "$s2/vector-entry.c" -o "$s2/vector-entry.o"
"$CORAL_LLVM_BUILD/bin/llvm-objdump" -dr "$s2/vector-entry.o"
```

查看 `S2.abi-grid-tail.0.ttir`，确认 `N` 在函数签名中，`BLOCK=16` 和 `DELTA=1` 是常量。两个帧仅改变 x 轴逻辑坐标，物理核都是 core0。ch02 的 kernel 若也加了隐藏参数，仍用该生成器给它加上 context 实参，避免按旧签名调用。反汇编中应看到从帧偏移 `36/40/44` 载入三个 binding，偏移 `48` 载入 `N`，再调用 `vector_add`。这一步验证 TTIR、ABI 帧字节和 RV32 入口对象。继续 [3.1 block lowering](01-vector-add-loop.md) 后再接成完整 ELF。
