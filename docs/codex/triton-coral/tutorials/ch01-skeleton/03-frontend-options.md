# 1.3 节：让正式 Coral 前端生成整数加法 TTIR

## 1. 这节课做什么

1.1 已经能用 `tl.load` 和 `tl.store` 编译标量拷贝。现在把读出的 `i32` 加上一个编译期常量，再写回。现有的 `scalar_add` 就是这个用例。本节要打通的是 **Triton 源程序到 TTIR**，并让编译入口只接受当前约定的 Coral 目标。[标量 kernel 源码](../../examples/kernels/s1_scalar.py)

骨架提交 `4f045a9d77` 上有两个可重现的问题。

| 检查 | 修改前 | 修改后要看到什么 |
| --- | --- | --- |
| 用正式 `CoralOptions` 编译 `scalar_add` | `CoralOptions` 缺少 `sanitize_overflow`，在前端报 `AttributeError`。 | TTIR 含 `arith.constant 7 : i32` 和 `arith.addi`。 |
| 传入合法 Coral 目标 | 只按 `target.backend` 选择编译器。 | `coral-rv32` 和现有 driver 的 `rv32imf_zve32x` 在 `warp_size=1` 时都被接受。 |
| 传入 `coral-invalid` 或 `warp_size=32` | 也会选中 Coral。 | 在编译器选择阶段报 `0 compatible backends`。 |

## 2. 代码到底在哪一步生效

```text
triton.compile(ASTSource(...), target=...)
  → make_backend(target)
      调用 supports_target()，选出唯一匹配的后端
  → CoralBackend.parse_options(...)
      构建 CoralOptions，并交给前端 builder
  → ASTSource.make_ir(...)
      处理 tl.load、整数 + 和 tl.store，生成 TTIR
  → CoralBackend.make_ttir(...)
      跑骨架已有 inliner，记录 kernel 名等元数据
```

修改一在前端处理 `+` 时生效。`python/triton/language/semantic.py` 的 `binary_op_sanitize_overflow_impl()` 读取 `self.builder.options.sanitize_overflow`。字段缺失会在生成 TTIR 前报错。填 `False` 表示这条编译路径关闭额外的整数溢出插桩，前端仍然生成普通的 `arith.addi`。实际设备上的回绕结果在第 2 章检查。

修改二在更早的目标选择阶段生效。`GPUTarget` 描述编译目标，`warp_size` 是该目标的一部分。`CoralOptions.num_warps` 是编译选项，两者各有自己的位置。这里检查的是目标是否归这个编译器处理，实际能生成哪些 RV32 指令由后续 lowering 和代码生成决定。

## 3. 修改文件

只改 `third_party/coral/backend/compiler.py` 两处。

### Step 1 在 CoralOptions 增加一个字段

放在原来的 `debug` 下面。`parse_options()` 已按 dataclass 字段构造实例，因此字段会在现有调用链中生效。

```python
  sanitize_overflow: bool = False
```

### Step 2 替换 supports_target

在 `CoralBackend` 类中替换原方法。

```python
  @staticmethod
  def supports_target(target: GPUTarget) -> bool:
    return (
      target.backend == "coral"
      and target.arch in ("coral-rv32", "rv32imf_zve32x")
      and target.warp_size == 1
    )
```

## 4. 跑测试并读产物

这一步只涉及 Python，使用已有的 `libtriton.so`。在文档仓库顶层目录执行（或先设置 `CORAL_DOCS` 指向文档仓库根目录、`CORAL_WORKSPACE` 指向代码工作区）。

```bash
set -e
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
docs="${CORAL_DOCS:-$PWD}"
cd "$workspace/triton-coral"
export TRITON_BACKENDS_IN_TREE=1 TRITON_DEFAULT_BACKEND=coral
export PYTHONDONTWRITEBYTECODE=1 TRITON_STORE_BINARY_ONLY=0
examples="$docs/docs/codex/triton-coral/examples"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
out=$(mktemp -d /tmp/coral-s0-XXXXXX)
export TRITON_CACHE_DIR="$out/cache"

.venv/bin/python "$examples/dump_ttir.py" --stage S1 --cumulative \
  --case S0.frontend --case S1.empty.frontend --case S1.copy --case S1.add \
  --backend-options --output "$out/frontend"

"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=SCALAR \
  --input-file="$out/frontend/S1.add.0.ttir"

PYTHONPATH="$examples${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python - "$out" <<'PY'
import sys
from pathlib import Path

import triton
from kernels.s1_scalar import scalar_add
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend

out = Path(sys.argv[1])
for arch in ("coral-rv32", "rv32imf_zve32x"):
    target = GPUTarget("coral", arch, 1)
    backend = make_backend(target)
    assert backend.target == target
    assert backend.parse_options({}).sanitize_overflow is False

for target in (GPUTarget("coral", "coral-invalid", 1),
               GPUTarget("coral", "coral-rv32", 32)):
    try:
        make_backend(target)
    except RuntimeError as error:
        assert "0 compatible backends" in str(error), error
    else:
        raise AssertionError(f"unexpectedly accepted {target}")

print("PASS: accepted two Coral targets and rejected both invalid targets")

source = ASTSource(
    scalar_add,
    {"X": "*i32", "Y": "*i32", "DELTA": "constexpr"},
    constexprs={"DELTA": 7},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
assert compiled.name == "scalar_add"
ttir = compiled.asm["ttir"]
assert "arith.constant 7 : i32" in ttir
assert "arith.addi" in ttir
assert compiled.asm["llir"] == ttir
(out / "scalar_add.compile.ttir").write_text(ttir, encoding="utf-8")
print("PASS: triton.compile generated scalar_add TTIR with DELTA=7")
PY
printf 'Artifacts: %s\n' "$out"
```

### 看这三个信号

1. `dump_ttir.py` 打印 `5 TTIR specializations verified`。`--backend-options` 让脚本用实际后端选项。这个脚本直接调用前端，所以目标拒绝用 `make_backend()` 单独验证。
2. 打开 `scalar_add.compile.ttir`。`DELTA=7` 成为 `arith.constant 7 : i32`，函数参数只有 `X`、`Y`。`arith.addi` 的结果传给 `tt.store`。这份文件来自标准 `triton.compile()` 的 `ttir` 阶段。
3. 在这个阶段，`make_llir()` 仍透传文本，缓存中 `llir` 和 `ttir` 相同。这条断言用于明确本节完成的是前端。改成真实 LLVM IR 是 [2.1 的任务](../ch02-scalar-single-core/01-empty-kernel-pass.md)。

2026-11-20 在 WSL 的实际工作树复跑通过。两处修改均已写入 `compiler.py`。

## 5. 排错

| 现象 | 检查位置 |
| --- | --- |
| 默认方式能出 TTIR，`--backend-options` 报缺字段 | 默认脚本有教程用的临时选项。检查实际 `CoralOptions` 和当前 Python 加载的 checkout。 |
| 非法架构或 `warp_size=32` 还能通过 | 检查 `supports_target()` 是否还只有后端名判断。 |
| `scalar_add` 有 `arith.addi`，但 `llir` 还是 `tt.func` | 这是 1.3 的预期结果。下一节从空 kernel 开始接通真正的 LLVM 转换。 |

下一步进入第 2 章：[2.1 节：空 Kernel 的 LLVM 降级 Pass 与流水线接入](../ch02-scalar-single-core/01-empty-kernel-pass.md)。

### 宿主快速自检

运行 [test_ch01_contract.py](../../examples/ch01/test_ch01_contract.py) 校验 `CoralOptions` 核心字段与 `GPUTarget("coral", "coral-rv32", 1)` 契约：

```bash
python3 -B docs/codex/triton-coral/examples/ch01/test_ch01_contract.py
```
