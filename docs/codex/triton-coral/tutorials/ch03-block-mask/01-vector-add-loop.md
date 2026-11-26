# 3.1 节：将规则 block、算术与选择降低成有界循环

## 1. 这节课做什么

`S2-01` 将一个 Triton program 的规则一维 block 表示成 `scf.for`。用 [标准 Triton vector_add](../../examples/kernels/s2_block.py) 的 `N=37, BLOCK=16` 特化练习，三个 program 在 core0 顺序执行。先实现一个 program，外层 Grid 在 [3.3](03-sequential-multi-program.md) 接入。

| 改动位置 | 实现内容 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 在已有转换组件里识别 supported block 的形状、逐元素依赖和访存。按依赖生成 SCF、Arith、LLVM 指针和访存操作。 |
| 同目录 `CMakeLists.txt`、pass 声明与 `backend/compiler.py` | 注册新阶段用到的 SCF/Arith/CF 方言和标准转换；先生成结构化控制流，最后才要求完整的 LLVM 方言。Python 继续沿用同一 `make_llir()`。 |

## 2. 从真实 TTIR 读出逐 lane 表达

用 [3.0](00-abi-v2-program-context.md) 保存的 `"$s2/front/S2.vector-add.0.ttir"`。在 pass 中先检查 block 形状和操作都属于当前子集，再形成循环。下面的对应关系都从 SSA 值和属性读出。

| TTIR 操作 | 本节的 lowering |
| --- | --- |
| `tt.get_program_id`、`tt.make_range` | 读 ABI 坐标。常量 range `[0,BLOCK)` 变成循环上下界。 |
| `tt.splat`、张量 `arith.addi` / `arith.muli` | lane 不变的值直接复用。逐元素算术在循环内使用标量 i32，保留同样的位宽和溢出语义。 |
| `tt.addptr` | 对基指针按元素索引做 `llvm.getelementptr`，i32 元素每个 4 字节。 |
| `arith.cmpi slt`、`tt.load/store` | 按源 TTIR 比较谓词计算 mask。访存只在对应谓词为真时执行。 |
| `arith.select` | 对已经计算出的标量值做相同的逐 lane 选择。`if POSITIVE` 在前端按 constexpr 特化，`tl.where` 的动态谓词仍在。 |

### 在现有转换组件构造 lane 循环

在 `TritonCoralToLLVM.cpp` 加入 `mlir/Dialect/Arith/IR/Arith.h`、`mlir/Dialect/SCF/IR/SCF.h`，在 `Passes.td` 现有 `dependentDialects` 中登记 Arith 和 SCF 方言。`CMakeLists.txt` 的链接库追加 `MLIRArithDialect`、`MLIRSCFDialect`。下面放在匿名命名空间中，供 block lowering 在完成匹配后调用。

```cpp
static void emitLaneLoop(OpBuilder &builder, Location loc, int32_t block,
                         llvm::function_ref<void(Value)> emitLane) {
  auto i32 = builder.getI32Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i32, 0);
  Value limit = arith::ConstantIntOp::create(builder, loc, i32, block);
  Value one = arith::ConstantIntOp::create(builder, loc, i32, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, limit, one);

  // 循环体代表任意一个 lane，构造 IR 时只调用一次。
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  emitLane(loop.getInductionVar());
}

static Value elementAddress(OpBuilder &builder, Location loc, Value base, Value index) {
  // 使用元素索引，i32 GEP 在 RV32 上按每元素 4 字节计算地址。
  return LLVM::GEPOp::create(builder, loc, base.getType(), builder.getI32Type(),
                             base, ValueRange{index});
}
```

第一轮支持 `vector_add` 展示的算子图。以唯一一个 `tt.store` 为根，沿 SSA 操作数检查下面几项。检查成功后，在整组 tensor 操作的位置调用 `emitLaneLoop()`。匹配失败时保留原 IR，由转换报告缺少支持。

1. store 的值来自 tensor `arith.addi`，左右都来自 `tt.load`。确认两次 load 和 store 的 mask 是同一个 SSA 值。
2. 三个 `tt.addptr` 的索引来自同一个 `splat(pid * BLOCK) + make_range(0, BLOCK)`。每个基址从对应 `tt.splat` 拿出标量指针。比较必须是同一个索引对运行时 `N` 做有符号小于。
3. 在循环体用 `lane` 生成 `idx` 和谓词，在 `scf.if` 内依次调用 `elementAddress()`、生成两次 load、一次加法和一次 store。`scf.if` 构造方式见 [3.2](02-mask-guard.md#3-把-mask-变成构造器代码)。生成后从 store 反向清理已匹配且无用户的 TTIR 操作。标量的 `pid * BLOCK` 和隐藏参数仍由标量转换处理。

以上 helper 负责生成循环和地址。匹配、清理及 pass 接入是本节练习，单独复制 helper 不会让 `triton.compile()` 接受 block kernel。若想先完整跑通一维 block 与 JIT 链路，可在第 4 章运行独立参考编译器 [examples/ch04/lower.py](../../examples/ch04/lower.py) 对照产物；正式后端会在第 5 章把一维与二维访存统一收敛到 TTS/Linalg 结构化主线。

下面把 `BLOCK=16` 的 `vector_add` 手工翻译成中间 IR，保存为 `"$s2/vector-add.mlir"`。这是编译器要生成的参考形状，可独立验证 lowering 和链接。实际 pass 从 op 的数据流提取基址、mask 和算术，按支持范围匹配，避免依赖 kernel 名字或 TTIR 的打印文本。

```mlir
func.func @vector_add(%x: !llvm.ptr, %y: !llvm.ptr, %z: !llvm.ptr,
                      %n: i32, %ctx: !llvm.ptr) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %block = arith.constant 16 : i32
  %pid_addr = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i32
  %pid = llvm.load %pid_addr {alignment = 4 : i64} : !llvm.ptr -> i32
  // pid 选择当前逻辑块。这里的 i32 偏移均按元素计算。
  %base = arith.muli %pid, %block : i32
  scf.for %lane = %zero to %block step %one : i32 {
    // 最后一个 program 的 idx 可超过 N，访存统一在 guard 内。
    %idx = arith.addi %base, %lane : i32
    %valid = arith.cmpi slt, %idx, %n : i32
    scf.if %valid {
      %px = llvm.getelementptr %x[%idx] : (!llvm.ptr, i32) -> !llvm.ptr, i32
      %py = llvm.getelementptr %y[%idx] : (!llvm.ptr, i32) -> !llvm.ptr, i32
      %pz = llvm.getelementptr %z[%idx] : (!llvm.ptr, i32) -> !llvm.ptr, i32
      %a = llvm.load %px {alignment = 4 : i64} : !llvm.ptr -> i32
      %b = llvm.load %py {alignment = 4 : i64} : !llvm.ptr -> i32
      %sum = arith.addi %a, %b : i32
      llvm.store %sum, %pz {alignment = 4 : i64} : i32, !llvm.ptr
    }
  }
  return
}
```

## 3. 为什么这条融合循环成立

两个 load 和一个 store 使用同一个 mask。无效 lane 的 load 结果没有其他可观察用途，所以可以把三次访存放在同一 `scf.if` 中。`N=37` 时，第三次调用的 `pid=2`、`base=32`，只有 lane `0..4` 读写。这段 lowering 要求设备绑定满足四字节对齐，而且输入和输出不相交，或经证明只是同地址、同索引的原地更新。

TTIR 的张量 load 先产生整块结果，之后才执行张量 store。若输出从输入后一个元素开始，逐 lane 交错执行会先改写后续 lane 要加载的值。遇到不能证明安全的依赖，保留分阶段循环和临时存储，或在当前受限路径启动前诊断。用 3.4 的原地和部分重叠示例检查这个差别。

接入正式实现时，先在已有转换组件形成可验证的 SCF IR，再用标准转换将 `scf.for/if → cf → LLVM`。第一步完成 TTIR 转换时让合法的 SCF 与 Arith 中间操作保留下来。把 ch02 中限制到标量加法的全局 `module.walk()` 拆到支持子集的匹配和验证里，避免它拒绝本章循环所需的比较与乘法。进入最终 LLVM 转换后才要求 SCF、CF 和 Arith 全部消除。ch02 的纯标量输入仍走同一编译入口。把动态循环保留下来，并检查 LLVM 最终生成的 `.text` 及 ITCM 预算。 [MLIR SCF](https://mlir.llvm.org/docs/Dialects/SCFDialect/) · [导出 LLVM IR](https://mlir.llvm.org/docs/TargetLLVMIR/)

## 4. 降到 LLVM IR 并链接本节的参考 ELF

延用 3.0 的 `s2`、`chip` 和生成的 C 入口。在同一个 shell 执行下面的命令，3.2 会复用临时目录的脚本与 `link_block` 函数。

```bash
cat > "$s2/lower-block.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
tools=$1
stem=$2
# 先把结构化循环拆成基本块，再把剩余操作转换到 LLVM 方言。
"$tools/mlir-opt" "$stem.mlir" --convert-scf-to-cf --convert-arith-to-llvm \
  --convert-func-to-llvm='index-bitwidth=32' --convert-cf-to-llvm \
  --reconcile-unrealized-casts -o "$stem.llvm.mlir"
"$tools/mlir-translate" --mlir-to-llvmir "$stem.llvm.mlir" -o "$stem.ll"
"$tools/opt" -passes=verify -disable-output "$stem.ll"
SH

tools="$CORAL_LLVM_BUILD/bin"
bash "$s2/lower-block.sh" "$tools" "$s2/vector-add"
"$tools/FileCheck" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=VECADD \
  --input-file="$s2/front/S2.vector-add.0.ttir"

rt="$CORAL_REPO/third_party/coral/backend/runtime"
"$tools/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
  -mno-relax -c "$rt/start.S" -o "$s2/start.o"

link_block() {
  local stem="$s2/$1"
  local entry="$s2/$2"
  "$tools/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
    -mno-relax -Wno-override-module -O2 -c "$stem.ll" -o "$stem.o" || return
  "$tools/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 \
    -mno-relax -ffreestanding -O2 -I"$chip/experiments/multicore/device" \
    -c "$entry.c" -o "$entry.o" || return
  "$tools/ld.lld" -m elf32lriscv -static --no-relax --no-undefined -T "$rt/link.ld" \
    "$s2/start.o" "$entry.o" "$stem.o" -o "$stem.elf" || return
  "$tools/llvm-readelf" -h -l "$stem.elf"
}

link_block vector-add vector-entry
```

`VECADD` 检查真实源码 TTIR 的两个 load 和一个 store。参考 `.ll` 里应看到 `icmp slt` 与条件分支，load/store 位于条件允许的路径。最后一次链接要求 [2.4](../ch02-scalar-single-core/04-runtime-wrapper.md) 的 `start.S` 与 [2.5](../ch02-scalar-single-core/05-static-elf.md) 的 `link.ld`。该 ELF 用来核对新入口和相同加载契约。编译器接入后，把下面存为 `"$s2/vector_add_compile.py"`。它复用教程仓库的 Triton kernel，走和 3.0 相同的真实编译入口。

```python
import triton
from kernels.s2_block import vector_add
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

# N 留在运行时签名中，BLOCK 从本次特化进入 TTIR。
source = ASTSource(vector_add, {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32",
                               "BLOCK": "constexpr"}, constexprs={"BLOCK": 16})
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
print(compiled.asm["llir"])
```

```sh
PYTHONPATH="$CORAL_TUTORIAL" TRITON_ALWAYS_COMPILE=1 "$CORAL_PYTHON" "$s2/vector_add_compile.py"
```

在实际 `llir` 中核对 `vector_add` 的三个指针、`N` 和 context，接着看参考 IR 中同样的条件分支及访存顺序。随 3.4 运行 `S2.vector-add`、`S2.constexpr.0` 与 `S2.constexpr.1`。
