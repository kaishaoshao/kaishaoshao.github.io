# 2.3 节：标量算术、constexpr 常量与整数加法

## 1. 这节课做什么

接着 2.2 的访存，实现 `tl.store(Y, tl.load(X) + DELTA)`。`DELTA: tl.constexpr` 在生成 TTIR 时已经确定，LLVM 函数仍然只有 `X` 和 `Y` 两个指针参数。这节对应 `S1-01c`，完成后用 LLVM verifier 检查真实源码生成的 IR。

## 2. 改两处原生转换代码

### A. 在 `third_party/coral/lib/TritonCoralToLLVM/CMakeLists.txt` 链接标准转换库

在现有 `LINK_LIBS` 的 `MLIRFuncToLLVM` 前增加一行。

```cmake
    MLIRArithToLLVM
```

### B. 在 `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` 接入 pattern

加入两个头文件。

```cpp
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
```

在 `runOnOperation()` 取得 `module` 后、构造 `LowerToLLVMOptions` 前插入下面的范围检查。标准转换库还认识减法、浮点和额外类型，本节只开放标量 i32 常量和无溢出承诺的加法。

```cpp
    WalkResult arithmetic = module.walk([](Operation *op) {
      if (op->getName().getDialectNamespace() !=
          arith::ArithDialect::getDialectNamespace())
        return WalkResult::advance();
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        if (constant.getType().isInteger(32))
          return WalkResult::advance();
      }
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (add.getType().isInteger(32) &&
            add.getOverflowFlags() == arith::IntegerOverflowFlags::none)
          return WalkResult::advance();
      }
      op->emitOpError("Coral scalar arithmetic supports i32 constant and unflagged addi");
      return WalkResult::interrupt();
    });
    if (arithmetic.wasInterrupted()) {
      signalPassFailure();
      return;
    }
```

在 `LLVMConversionTarget` 的目标配置中把 Arith 标为非法源方言。在 `patterns.add<...>()` 后、`applyFullConversion()` 前注册现成的转换。

```cpp
    target.addIllegalDialect<arith::ArithDialect>();
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
```

把第一行放在 `target.addIllegalDialect<tt::TritonDialect>()` 后，第二行放在自有 pattern 注册后。i32 操作按 32 位模运算处理，所以 `2147483647 + 1` 的结果位模式为 `0x80000000`。在 LLVM IR 中应看到普通的 `add i32`，有 `nsw` 或 `nuw` 会给溢出引入额外语义。

### 顺着 DELTA 看两次特化

在 Python 里，`signature["DELTA"] = "constexpr"` 声明参数性质，`constexprs["DELTA"] = delta` 赋予本次编译的实际值。因此 `add7.ttir` 和 `add_neg5.ttir` 的可调用形参相同，计算里的常量不同。之后 `populateArithToLLVMConversionPatterns()` 只负责把这些已存在的 Arith op 改写成 LLVM op。

两步校验各负责一件事。`module.walk()` 约束本课接受的 Arith 子集，`applyFullConversion()` 检查剩余操作都完成了降级。减法负例能发现把标准库的所有 pattern 误当成教程开放范围的情况。验证回绕时，LLVM verifier 只能证明 IR 形式正确，最终的 `0x80000000` 需要在设备上读回。

## 3. 从 Triton 源码编译并保存产物

工作目录为 WSL 中的 Triton 仓库。后续各节复用 `$out` 下的 AOT 编译脚本，也可在重新打开的终端里设置 `out` 为上次打印的路径。验证使用独立的临时缓存目录，`TRITON_ALWAYS_COMPILE=1` 让本次调用重新编译。

```bash
set -e
cd /home/kaikai/work/coral/triton-coral
sdk="$PWD/../coralnpu-compiler/out/llvm-zvt/install"
examples=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral/examples
out=$(mktemp -d /tmp/coral-ch02-XXXXXX)
export TRITON_BACKENDS_IN_TREE=1 TRITON_DEFAULT_BACKEND=coral
export TRITON_CACHE_DIR="$out/cache" TRITON_STORE_BINARY_ONLY=0 TRITON_ALWAYS_COMPILE=1
export PYTHONPATH="$examples${PYTHONPATH:+:$PYTHONPATH}"
./scripts/build-coral.sh
```

这个脚本的输入是三个已有的标准 Triton kernel。`ASTSource` 按正式编译路径构造 TTIR。2.3 用默认模式写出 IR，2.5 完成后加 `--elf` 同时写出真实二进制。

```bash
cat > "$out/compile_scalar.py" <<'PY'
import argparse
import json
import os
from pathlib import Path
import subprocess

import triton
from kernels.s1_scalar import empty_kernel, scalar_add, scalar_copy
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--elf", action="store_true")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

target = GPUTarget("coral", "coral-rv32", 1)
for stem, kernel, delta in (
    ("empty", empty_kernel, None), ("copy", scalar_copy, None),
    ("add7", scalar_add, 7), ("add_neg5", scalar_add, -5),
    ("add1", scalar_add, 1),
):
    signature = {"X": "*i32", "Y": "*i32"}
    constexprs = {}
    if delta is not None:
        signature["DELTA"] = "constexpr"
        constexprs["DELTA"] = delta
    compiled = triton.compile(ASTSource(kernel, signature, constexprs),
                              target=target)
    assert compiled.metadata.name == kernel.__name__
    (args.out / f"{stem}.ttir").write_text(compiled.asm["ttir"])
    (args.out / f"{stem}.ll").write_text(compiled.asm["llir"])
    if args.elf:
        elf = compiled.asm["elf"]
        assert elf.startswith(b"\x7fELF"), stem
        (args.out / f"{stem}.elf").write_bytes(elf)

if args.elf:
    sdk_bin = Path(os.environ["CORAL_LLVM_ROOT"]).resolve() / "bin"
    versions = {}
    for name in ("clang", "ld.lld"):
        version = subprocess.check_output([sdk_bin / name, "--version"], text=True)
        versions[name] = version.splitlines()[0]
    versions["opt_level"] = int(os.environ.get("CORAL_AOT_OPT", "2"))
    (args.out / "compiler.json").write_text(json.dumps(versions, indent=2) + "\n")
PY
.venv/bin/python "$out/compile_scalar.py" "$out/compiled"
for stem in empty copy add7 add_neg5 add1; do
  "$sdk/bin/opt" -passes=verify -disable-output "$out/compiled/$stem.ll"
done
"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=SCALAR \
  --input-file="$out/compiled/add7.ttir"
"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=FINALLLVM \
  --input-file="$out/compiled/add7.ll"
grep -E 'add i32 .*, 7$' "$out/compiled/add7.ll"
grep -E 'add i32 .*, -5$' "$out/compiled/add_neg5.ll"
grep -E 'add i32 .*, 1$' "$out/compiled/add1.ll"
printf 'CH02 artifacts %s\n' "$out"
```

另存一个减法负例，验证通用 Arith pattern 的引入不会悄悄扩大当前开放范围。

```bash
cat > "$out/check_subtract.py" <<'PY'
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

@triton.jit
def scalar_sub(X, Y):
    tl.store(Y, tl.load(X) - tl.load(Y))

try:
    source = ASTSource(scalar_sub, {"X": "*i32", "Y": "*i32"})
    triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
except RuntimeError as error:
    assert "PassManager::run failed" in str(error), error
else:
    raise AssertionError("scalar_sub compiled before subtract support")
PY
.venv/bin/python "$out/check_subtract.py" 2>"$out/subtract.log"
grep -F 'Coral scalar arithmetic supports i32 constant and unflagged addi' \
  "$out/subtract.log"
```

## 4. 通过标准

- `empty.ll` 和 `copy.ll` 仍能通过 verifier。三个加法变体分别含有常量 `7`、`-5` 和 `1`，且使用未标记 `nsw` 或 `nuw` 的 `add i32`。
- `scalar_add` 的 LLVM 签名只有两个指针。传递给设备的是编译后镜像，参数帧不需要为 `DELTA` 添加运行时 slot。
- 减法负例包含 `arith.subi` 的诊断。加法的数值、回绕和实际取指在 [2.8](08-scalar-report.md) 一起验收。

下一节 [2.4 运行时入口](04-runtime-wrapper.md) 将两个指针接入 ABI v2。
