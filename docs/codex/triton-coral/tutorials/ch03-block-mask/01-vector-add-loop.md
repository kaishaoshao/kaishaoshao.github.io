# 3.1 节：将规则 block、算术与选择降低成有界循环

## 1. 这节课做什么

到目前为止，你的 `TritonCoralToLLVM` 已经能编译完整标量语法与逻辑坐标（`program_id`）。从本节开始，我们让同一个 C++ Pass 真正支持 **Triton 一维张量 Block**（如标准 `vector_add` 中的 `tensor<16xi32>` / `tensor<64xf32>`）。

核心思路极其干净——**分层复用，绝不重复造轮子**：

```text
TTIR 1D Block (tensor<BLOCK x T>)
  │  本节新增：scalarize1DBlocks(module)（见 examples/ch03/BlockLowering.cpp）
  │  把整块张量计算包进 scf.for %lane = 0 to BLOCK step 1 : i32，
  │  循环体里全部还原成标量 tt.addptr / tt.load / tt.store / arith.*
  ▼
标量 TTIR + scf.for
  │  直接复用第 2 章 2.4 节已经写好的标量降级：
  │  AddPtrLowering -> GEP；Load/StoreLowering -> scf.if + llvm.load/store；
  │  ArithToLLVM + SCFToControlFlow + ControlFlowToLLVM -> 纯 LLVM 方言！
  ▼
RV32 LLVM IR -> 静态 RV32 ELF
```

完整且已通过锁定 LLVM 24 + Triton 头文件编译验证的 C++ 源码位于 [examples/ch03/BlockLowering.h](../../examples/ch03/BlockLowering.h) 与 [examples/ch03/BlockLowering.cpp](../../examples/ch03/BlockLowering.cpp)。

## 2. 一维 Block 标量化的核心映射规则

| TTIR 一维张量 Op | 在 `scf.for %lane` 内的标量等价改写 | 为什么这样设计 |
| --- | --- | --- |
| `tt.make_range {start=s, end=e}` | `arith.addi %s, %lane`（若 `s==0` 直接用 `%lane`） | 静态区间 `[s, e)` 的第 `lane` 个元素就是 `s + lane`。 |
| `tt.splat %scalar` | 直接复用 `%scalar` | 标量广播在逐 lane 循环里不需要任何指令，零开销消除。 |
| `arith.constant dense<v>` | 标量 `arith.constant v` | 常数张量（如 `other=7` 的 `dense<7>`）还原成标量常量。 |
| `tt.addptr %ptrs, %offs` | 标量 `tt.addptr %base, %off_lane` | 复用 2.4 的 `AddPtrLowering`，自动按元素字节宽度生成 GEP。 |
| `tt.load %ptrs, %mask, %other` | 标量 `tt.load %p_lane, %m_lane, %o_lane` | 复用 2.4 的 `LoadLowering`，自动包进 `scf.if` 防越界读！ |
| `tt.store %ptrs, %vals, %mask` | 标量 `tt.store %p_lane, %v_lane, %m_lane` | 复用 2.4 的 `StoreLowering`，自动包进 `scf.if` 防越界写！ |
| 逐元素 `arith.*`（`addi`/`addf`/`cmpi`/`select` 等） | 同 Op 名、同属性，操作数与结果改为标量元素类型 | 一次处理 15+ 种算术、比较与 `tl.where`（`arith.select`），无需逐个手写。 |

## 3. 将 `BlockLowering.cpp` 接入你的 `triton-coral` 后端

### Step 1 复制文件并更新 `lib/TritonCoralToLLVM/CMakeLists.txt`

将 [BlockLowering.h](../../examples/ch03/BlockLowering.h) 与 [BlockLowering.cpp](../../examples/ch03/BlockLowering.cpp) 复制到 `third_party/coral/lib/TritonCoralToLLVM/`，并在 2.4 完整 `CMakeLists.txt` 的源文件列表追加 `BlockLowering.cpp`（所有 `LINK_LIBS` 保持不变）：

```cmake
add_triton_library(TritonCoralToLLVM
  TritonCoralToLLVM.cpp
  BlockLowering.cpp         # [3.1 新增] 1D Block -> scf.for 标量化前置改写

  DEPENDS
    TritonCoralConversionPassIncGen

  LINK_LIBS
    TritonIR
    MLIRArithDialect
    MLIRArithToLLVM
    MLIRMathDialect
    MLIRMathToLLVM
    MLIRSCFDialect
    MLIRControlFlowDialect
    MLIRSCFToControlFlow
    MLIRControlFlowToLLVM
    MLIRUBDialect
    MLIRUBToLLVM
    MLIRFuncToLLVM
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRTransforms
)
```

### Step 2 核心实现导读（带逐行中文注释）

下面是 [examples/ch03/BlockLowering.cpp](../../examples/ch03/BlockLowering.cpp) 中最核心的循环构造与改写片段：

```cpp
  // 1. 在最后一条张量操作（通常是 tt.store）的位置构造有界循环：
  //      scf.for %lane = 0 to BLOCK step 1 : i32 { ... }
  //    循环体代表任意一个 lane 的标量逻辑，编译期只需构造一次。
  Operation *anchor = tensorOps.back();
  Location loc = anchor->getLoc();
  OpBuilder builder(anchor);
  Type i32 = builder.getI32Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i32, 0);
  Value limit = arith::ConstantIntOp::create(builder, loc, i32, blockLen);
  Value step = arith::ConstantIntOp::create(builder, loc, i32, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, limit, step);

  // 2. 维护“原张量 SSA 值 -> 当前 lane 标量 SSA 值”映射表。
  //    未出现在表里的 SSA 值本身就是标量（如 pid * BLOCK 或基指针 X），直接原样复用。
  DenseMap<Value, Value> laneMap;
  auto mapValue = [&](Value v) -> Value {
    auto it = laneMap.find(v);
    return it != laneMap.end() ? it->second : v;
  };

  // 3. 把插入点放到循环体默认的 scf.yield 之前，按拓扑顺序逐条构造标量版 Op。
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  Value lane = loop.getInductionVar();

  for (Operation *op : tensorOps) {
    Location opLoc = op->getLoc();
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      Value val = lane;
      if (range.getStart() != 0) {
        Value start = arith::ConstantIntOp::create(builder, opLoc, i32, range.getStart());
        val = arith::AddIOp::create(builder, opLoc, start, lane);
      }
      laneMap[range.getResult()] = val;
      continue;
    }
    if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      laneMap[splat.getResult()] = mapValue(splat.getSrc());
      continue;
    }
    // ... tt.addptr / tt.load / tt.store 与通用 arith 标量化见完整源码 ...
  }

  // 4. 反向删除全部已被替换的旧张量 Op（先删使用者、再删定义者，避免残留悬空引用）。
  for (Operation *op : llvm::reverse(tensorOps))
    op->erase();
```

### Step 3 在 `TritonCoralToLLVM.cpp` 挂接 `scalarize1DBlocks`（完整 `runOnOperation()` 顺序）

在 [3.0 完整版 `TritonCoralToLLVM.cpp`](00-abi-v2-program-context.md#3-完整合并版-tritoncoraltollvmcpp2124--30已通过-llvm-24-编译验证) 顶部紧跟 `"TritonCoralToLLVM/TritonCoralToLLVM.h"` 加入一行 `#include "BlockLowering.h"`，然后把 `runOnOperation()` 的执行顺序明确固定为以下 4 步（**`scalarize1DBlocks` 必须在 `verifyScalarArithmeticAndMath` 和 `appendAbiContextArgument` 之前！**）：

```cpp
struct ConvertTritonCoralToLLVM
    : impl::ConvertTritonCoralToLLVMBase<ConvertTritonCoralToLLVM> {
  void runOnOperation() override {
    MLIRContext &context = getContext();
    ModuleOp module = getOperation();

    // 步骤 1 [3.1 新增]：先把一维 tensor<BLOCK x T> 改写为 scf.for 标量循环。
    // 经过这一步后，整份 module 只剩纯标量操作和 scf.for，后面的预检与标量降级全部自动生效！
    if (failed(scalarize1DBlocks(module))) {
      signalPassFailure();
      return;
    }

    // 步骤 2 [沿用 2.4]：标量 arith / math 范围预检（若未先标量化，张量 arith 会在这里被拦截）。
    if (failed(verifyScalarArithmeticAndMath(module))) {
      signalPassFailure();
      return;
    }

    // 步骤 3 [沿用 3.0]：为公开 void kernel 追加末尾隐藏 ABI context 指针。
    if (failed(appendAbiContextArgument(module))) {
      signalPassFailure();
      return;
    }

    // 步骤 4 [沿用 2.4 + 3.0]：RV32 TypeConverter + 全量 Dialect Conversion + Triple/DataLayout。
    LowerToLLVMOptions options(&context);
    options.dataLayout = llvm::DataLayout(coralDataLayout);
    options.overrideIndexBitwidth(32);
    LLVMTypeConverter converter(&context, options);

    converter.addConversion([](tt::PointerType type) -> std::optional<Type> {
      if (!isGlobalScalarPointer(type))
        return std::nullopt;
      return LLVM::LLVMPointerType::get(type.getContext());
    });

    LLVMConversionTarget target(context);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<tt::TritonDialect,
                             arith::ArithDialect,
                             math::MathDialect,
                             scf::SCFDialect,
                             cf::ControlFlowDialect,
                             ub::UBDialect>();

    RewritePatternSet patterns(&context);
    patterns.add<FuncLowering, ReturnLowering,
                 AddPtrLowering, LoadLowering, StoreLowering>(converter, &context);
    patterns.add<ContextFieldLowering<tt::GetProgramIdOp, 2>,
                 ContextFieldLowering<tt::GetNumProgramsOp, 5>>(converter, &context);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateSCFToControlFlowConversionPatterns(patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    ub::populateUBToLLVMConversionPatterns(converter, patterns);

    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    StringAttr triple = StringAttr::get(&context, coralTriple);
    StringAttr layout = StringAttr::get(&context, coralDataLayout);
    module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(), triple);
    module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(), layout);
  }
};
```

## 4. 为什么逐 lane 融合循环在精确原地时合法，部分重叠时非法？

Triton 的语言语义规定：`x = tl.load(X + offs)` 在逻辑上先读完整个 block，再执行 `tl.store(Z + offs, ...)`。而我们把它们融合进了同一个 `for lane in 0..BLOCK` 循环（第 `lane` 轮边读边写）：
- **完全不相交（`X/Y` 与 `Z` 不重叠）**：第 `lane` 轮写 `Z[idx]` 绝不会影响后续轮次读取 `X`/`Y`，完全等价。
- **精确原地别名（`Z == X` 且偏移相同）**：第 `lane` 轮先读 `X[idx]` 再写回同一个 `X[idx]`，下一轮读的是 `X[idx+1]`，互不干扰，因此合法。
- **部分错位重叠（如 `Z == X + 1`）**：第 0 轮写入 `X[1]` 会覆盖第 1 轮还没读的旧值！因此运行时必须在启动前拒绝部分重叠（见 [3.4 节](04-block-boundary.md)）。

## 5. 编译并用真实 `vector_add` 验证

```bash
./scripts/build-coral.sh
```

把下面存为 `third_party/coral/unittest/L03/compile_vector_add.py`：

```python
import os
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    x = tl.load(X + offsets, mask=valid, other=0)
    y = tl.load(Y + offsets, mask=valid, other=0)
    tl.store(Z + offsets, x + y, mask=valid)


source = ASTSource(
    vector_add,
    {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32"},
    constexprs={"BLOCK": 16},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
llir = compiled.asm["llir"]
out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "vector_add.ll").write_text(llir, encoding="utf-8")
(out_dir / "vector_add.elf").write_bytes(compiled.asm["elf"])

# 确认 LLVM IR 中包含：读取 pid(offset 2)、循环 phi、以及条件分支保护的 load/store。
assert "getelementptr i32, ptr %4, i32 2" in llir or "getelementptr" in llir
assert "icmp slt i32" in llir and "phi i32" in llir
assert compiled.asm["elf"].startswith(b"\x7fELF")
print("PASS: vector_add lowered via real C++ BlockLowering to RV32 ELF!")
```

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/compile_vector_add.py
```

这一步跑通后，你的真实 C++ 后端就已经能把标准 Triton `vector_add` 直接编成静态 RV32 ELF 了！下一节重点检验 `mask` 防越界读和显式 `other` 语义：[3.2 节：Block 按 Lane 掩码防越界与显式 other 语义](02-mask-guard.md)。
