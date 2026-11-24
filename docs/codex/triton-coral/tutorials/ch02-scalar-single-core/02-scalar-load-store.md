# 2.2 节：标量访存，把 i32 拷贝降低到 LLVM

## 1. 这节课做什么

**S1-01b**。让 `scalar_copy(X, Y)` 通过 `triton.compile()`，在原来的 Coral pass 中将无 mask 的标量 `tt.load`、`tt.store` 降成 `llvm.load`、`llvm.store`，再导出 RV32 LLVM IR。开始前先完成 [2.1 节](01-empty-kernel-pass.md)，确认 `empty_kernel` 已能生成 LLVM IR，而 `scalar_copy` 仍在 `tt.load` 失败。

现有正例在 [examples/kernels/s1_scalar.py](../../examples/kernels/s1_scalar.py)，`ASTSource` 将 `X` 和 `Y` 声明成 `*i32`。

```python
@triton.jit
def scalar_copy(X, Y):
    value = tl.load(X)
    tl.store(Y, value)
```

## 2. 只改转换实现文件

改 `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp`。沿用 2.1 的 CMake、binding 和 `make_llir()`。三个插入位置按下面顺序操作。

### Step 1 抽出全局 i32 指针的判断

在匿名命名空间内、`FuncLowering` 之前加入下面的函数。函数签名转换与访存转换用同一规则。

```cpp
bool isGlobalI32Pointer(Type type) {
  auto pointer = dyn_cast<tt::PointerType>(type);
  return pointer && pointer.getAddressSpace() == tt::PtrAddrSpace::Global &&
         pointer.getPointeeType().isInteger(32);
}
```

### Step 2 加入 load 和 store 两条 pattern

把下面完整代码插到 `ReturnLowering` 和 `ConvertTritonCoralToLLVM` 之间。

```cpp
struct LoadLowering : OpConversionPattern<tt::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getMask() || op.getOther() || op.getCachePolicy() ||
        op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar load options");

    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        op, op.getResult().getType(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};

struct StoreLowering : OpConversionPattern<tt::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalI32Pointer(op.getPtr().getType()))
      return rewriter.notifyMatchFailure(op, "expected a global scalar i32 pointer");
    if (op.getMask() || op.getCachePolicy() || op.getIgnoreCta())
      return rewriter.notifyMatchFailure(op, "unsupported Coral scalar store options");

    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
        op, adaptor.getValue(), adaptor.getPtr(), /*alignment=*/1);
    return success();
  }
};
```

### Step 3 在现有 pass 注册

在 `runOnOperation()` 中替换 `converter.addConversion(...)` 的整个代码块。

```cpp
    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalI32Pointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });
```

把原有的 `patterns.add<FuncLowering, ReturnLowering>(...)` 替换为下面两行。继续使用已有的 `applyFullConversion()`。

```cpp
    patterns.add<FuncLowering, ReturnLowering, LoadLowering, StoreLowering>(
        converter, &context);
```

## 3. 看清三个转换细节

- 用 `op.getPtr()` 看 TTIR 原始类型和地址空间，用 `adaptor.getPtr()` 建立 LLVM 访存。签名转换后，`adaptor` 中的是已重映射的 `!llvm.ptr`。store 同样通过 `adaptor.getValue()` 接到转换后的 load 结果。[MLIR Conversion Patterns](https://mlir.llvm.org/docs/DialectConversion/#conversion-patterns)
- 两条访存显式写 `align 1`。类型为 `i32` 只能说明访问宽度是四字节。这里还没有来源证明指针至少四字节对齐。未来由 ABI 或地址分析提供证据后，可以提高到 `align 4`。RV32 工具链在保守对齐下可能拆成字节指令。[LLVM load](https://llvm.org/docs/LangRef.html#load-instruction) · [LLVM store](https://llvm.org/docs/LangRef.html#store-instruction)
- mask 会改变访问是否发生，volatile 和访存策略也有自己的语义。此阶段只接受没有这些选项的标量全局访存。超出该范围时保留原操作的失败位置，`applyFullConversion()` 会报告未合法化的 op。

以 `scalar_copy(X,Y)` 为例，按 `X → load → i32 SSA 值 → store → Y` 追踪两个 pattern。`replaceOpWithNewOp` 在重写 load 时用新结果替换原 SSA 的所有使用，store pattern 收到的 `adaptor.getValue()` 因而连接到该 i32。LLVM IR 的关键两行如下。具体的 SSA 名字由导出器决定。

```llvm
%value = load i32, ptr %x, align 1
store i32 %value, ptr %y, align 1
```

这两行先证明 lowering 保留了数据流。`align 1` 是对允许地址的约定，指令数由最终目标决定。负例要分开检查。带 mask 的标量指针和张量指针分别在 `unsupported Coral scalar load options` 与 `expected a global scalar i32 pointer` 的检查点被挡住；外层异常可能统一表现为 pass 失败。

## 4. 增量编译与验证

WSL 用下面的构建命令。在 compiler-1 运行时，先按 [2.1 的构建配置](01-empty-kernel-pass.md#4-测试与验证代码) 设置 `CORAL_DOCS`、`CORAL_BUILD`、`CORAL_MODULE_DIR` 和宿主编译器路径。

```bash
set -e
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
docs="${CORAL_DOCS:-/home/kaikai/private/kaishaoshao.github.io}"
cd "$workspace/triton-coral"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
build="${CORAL_BUILD:-$PWD/build/coral-llvm24}"
module_dir="${CORAL_MODULE_DIR:-$build/python-module}"
examples="$docs/docs/codex/triton-coral/examples"
out=$(mktemp -d /tmp/coral-scalar-copy-XXXXXX)
export PATH="$sdk/bin:$PATH"
export TRITON_BACKENDS_IN_TREE=1 TRITON_DEFAULT_BACKEND=coral
export TRITON_CACHE_DIR="$out/cache" TRITON_STORE_BINARY_ONLY=0

if [[ -x ./scripts/build-coral.sh && "$build" == "$PWD/build/coral-llvm24" &&
      "$module_dir" == "$build/python-module" ]]; then
  ./scripts/build-coral.sh
else
  make BUILD_DIR="$build" PYTHON="$PWD/.venv/bin/python"
  install -m 755 "$module_dir/libtriton.so" python/triton/_C/libtriton.so.new
  mv -T python/triton/_C/libtriton.so.new python/triton/_C/libtriton.so
fi
```

继续在同一个 shell 中执行。正例用现有的 `scalar_copy`，前一节的 `empty_kernel` 也重跑。两个负例只在临时脚本中定义，用运行时 `i1` mask 验证 load 和 store 各自会失败。

```bash
cat > "$out/check_scalar_copy.py" <<'PY'
from pathlib import Path
import sys

import triton
import triton.language as tl
from kernels.s1_scalar import empty_kernel, scalar_copy
from triton._C.libtriton import coral, ir
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource


@triton.jit
def masked_load(X, Y, ENABLED):
    value = tl.load(X, mask=ENABLED)
    tl.store(Y, value)


@triton.jit
def masked_store(X, Y, ENABLED):
    value = tl.load(X)
    tl.store(Y, value, mask=ENABLED)


out = Path(sys.argv[1])
target = GPUTarget("coral", "coral-rv32", 1)
signature = {"X": "*i32", "Y": "*i32"}

empty = triton.compile(ASTSource(empty_kernel, signature), target=target)
(out / "empty.ll").write_text(empty.asm["llir"], encoding="utf-8")

copy = triton.compile(ASTSource(scalar_copy, signature), target=target)
assert copy.metadata.name == "scalar_copy"
ttir = out / "scalar_copy.ttir"
ttir.write_text(copy.asm["ttir"], encoding="utf-8")
(out / "scalar_copy.ll").write_text(copy.asm["llir"], encoding="utf-8")

context = ir.context()
ir.load_dialects(context)
module = ir.parse_mlir_module(str(ttir), context)
pm = ir.pass_manager(context)
coral.passes.add_to_llvmir(pm)
pm.run(module, "check_coral_scalar_memory")
assert module.verify()
(out / "scalar_copy.llvm.mlir").write_text(str(module), encoding="utf-8")

mask_signature = {**signature, "ENABLED": "i1"}
for kernel in (masked_load, masked_store):
    try:
        triton.compile(ASTSource(kernel, mask_signature), target=target)
    except RuntimeError as error:
        assert "PassManager::run failed" in str(error), error
    else:
        raise AssertionError(f"unexpected success for {kernel.__name__}")
PY

if ! PYTHONPATH="$examples${PYTHONPATH:+:$PYTHONPATH}" \
  .venv/bin/python "$out/check_scalar_copy.py" "$out" 2>"$out/diagnostics.log"; then
  cat "$out/diagnostics.log" >&2
  exit 1
fi

"$build/bin/triton-opt" "$out/scalar_copy.llvm.mlir" -o /dev/null
"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=COPYLLVM \
  --input-file="$out/scalar_copy.llvm.mlir"
"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=COPYLLIR \
  --input-file="$out/scalar_copy.ll"
"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=EMPTYLLIR \
  --input-file="$out/empty.ll"
"$sdk/bin/FileCheck" "$examples/ir_checks.txt" --check-prefix=MASKEDSCALAR \
  --input-file="$out/diagnostics.log"
"$sdk/bin/opt" -passes=verify -disable-output "$out/scalar_copy.ll"

"$sdk/bin/llc" -filetype=obj -mattr=+m,+f -target-abi=ilp32 \
  "$out/scalar_copy.ll" -o "$out/scalar_copy.o"
"$sdk/bin/llvm-readelf" -h "$out/scalar_copy.o"
"$sdk/bin/llvm-objdump" -d "$out/scalar_copy.o"
printf 'Artifacts: %s\n' "$out"
```

### 通过标准

- `scalar_copy.llvm.mlir` 中，`llvm.load` 从第一个参数读取，`llvm.store` 把同一个 SSA 值写到第二个参数。
- `scalar_copy.ll` 中能看到下面这条数据依赖，且通过 LLVM verifier。SSA 编号可能因构建变化。

```llvm
define void @scalar_copy(ptr %0, ptr %1) {
  %3 = load i32, ptr %0, align 1
  store i32 %3, ptr %1, align 1
  ret void
}
```

- 本节完成时，动态 mask 负例分别在 `tt.load`、`tt.store` 报未合法化，`empty_kernel` 的上节回归通过。请在增加 2.4 的二指针入口约束前跑完这项负例，否则带第三个参数的测试会先在 `tt.func` 报签名不符合要求。
- `scalar_copy.o` 是 SDK `llc` 生成的 ELF32 RISC-V 可重定位对象。静态链接和 core0 写回验收见 2.5–2.8。

2026-11-20 在 WSL 隔离构建中验证了以上检查。当前 SDK 对 `align 1` 生成四条 `lbu`、四条 `sb` 和 `ret`。

如果 `scalar_copy` 仍报 `tt.load` 未合法化，先检查两个 pattern 是否都注册，再确认 Python 导入的是刚同步的 `libtriton.so`。验证通过后带着 `scalar_copy.ll` 和 `diagnostics.log` 进入 [2.3 标量算术](03-scalar-arithmetic.md)。
