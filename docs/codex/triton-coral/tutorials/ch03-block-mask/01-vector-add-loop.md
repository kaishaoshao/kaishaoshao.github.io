# 3.1 节：将规则 block、算术与选择降低成有界循环

## 1. 这节课做什么

到目前为止，你的 `TritonCoralToLLVM` 已经能编译完整标量语法与逻辑坐标（`program_id`）。从本节开始，我们让同一个 C++ Pass 真正支持 **Triton 一维张量 Block**（如标准 `vector_add` 中的 `tensor<16xi32>` / `tensor<64xf32>`）。

核心思路极其干净——**分层复用，绝不重复造轮子**：

```text
TTIR 1D Block (tensor<BLOCK x T>)
  │  本节新增：scalarize1DBlocks(module)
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

先完成 3.0 的 `pid_only.py`。本节用两个新增文件实现张量到标量的改写，再把它接进现有 pass。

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

## 3. 写入源码并接入现有 pass

| 在 `triton-coral` 中的位置 | 本节操作 |
| --- | --- |
| `third_party/coral/lib/TritonCoralToLLVM/BlockLowering.h` | 新建，声明标量化入口。 |
| `third_party/coral/lib/TritonCoralToLLVM/BlockLowering.cpp` | 新建，遍历规则一维张量并构造逐 lane 循环。 |
| `third_party/coral/lib/TritonCoralToLLVM/CMakeLists.txt` | 将 `BlockLowering.cpp` 加入 `TritonCoralToLLVM` 的源文件列表。 |
| `third_party/coral/lib/TritonCoralToLLVM/TritonCoralToLLVM.cpp` | 包含新头文件，在标量预检之前调用标量化。 |
| `third_party/coral/unittest/L03/compile_vector_add.py` | 新建，第 5 节先检查 LLVM IR/ELF，再直接在真实 Coral RTL（`coral-rvv-sim`）上跑通单块与跨块 `vector_add` 并回读结果。 |

### 3.1.1 新建 `BlockLowering.h`

```cpp
#ifndef TRITON_CORAL_BLOCK_LOWERING_H
#define TRITON_CORAL_BLOCK_LOWERING_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::triton::coral {

// 将 tt.func 内的一维规则张量运算（tensor<BLOCK x T>）改写为以 lane 为循环变量的
// 有界 scf.for 标量循环，复用第 2 章（2.4 节）已实现的全部标量 TTIR→LLVM 降级规则。
// 若函数不含张量运算，则直接返回 success() 且不做修改。
LogicalResult scalarize1DBlocks(ModuleOp module);

} // namespace mlir::triton::coral

#endif // TRITON_CORAL_BLOCK_LOWERING_H
```

### 3.1.2 新建 `BlockLowering.cpp`

第一遍扫描确认操作种类和 BLOCK 长度。第二遍在 `scf.for` 内按原顺序生成逐 lane 的标量操作。`laneMap` 将每个旧张量 SSA 值映射到当前 lane 的标量 SSA 值。访存保留 mask 和 other，交给 2.4 的标量转换处理。

```cpp
#include "BlockLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::coral {

namespace tt = mlir::triton;

namespace {

// 检查张量类型是否为支持的一维静态形状 tensor<BLOCK x Elem>：
// 必须满足 1 <= BLOCK <= 1024 且为 2 的幂；超限或高维张量在编译期直接拒绝。
constexpr int64_t kMaxCoral1DBlock = 1024;

static std::optional<int64_t> get1DStaticLen(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || tensor.getRank() != 1 || !tensor.hasStaticShape() ||
      tensor.getEncoding())
    return std::nullopt;
  int64_t len = tensor.getDimSize(0);
  if (len <= 0 || len > kMaxCoral1DBlock || (len & (len - 1)) != 0)
    return std::nullopt;
  return len;
}

// 检查单个 Op 是否属于本节支持的一维规则张量操作，并统一所有张量长度 == blockLen。
static bool isSupported1DTensorOp(Operation *op, int64_t &blockLen) {
  bool hasTensor = false;
  auto checkType = [&](Type ty) -> bool {
    if (!isa<RankedTensorType>(ty))
      return true;
    hasTensor = true;
    auto len = get1DStaticLen(ty);
    if (!len)
      return false;
    if (blockLen < 0)
      blockLen = *len;
    return *len == blockLen;
  };
  if (!llvm::all_of(op->getOperandTypes(), checkType) ||
      !llvm::all_of(op->getResultTypes(), checkType))
    return false;
  if (!hasTensor)
    return false;

  // 允许的一维张量算子白名单：
  // - 构造/广播：tt.make_range、tt.splat、arith.constant (dense splat)
  // - 指针与访存：tt.addptr、tt.load（含 mask/other）、tt.store（含 mask）
  // - 逐元素算术/比较/选择：arith 常见标量兼容操作
  if (isa<tt::MakeRangeOp, tt::SplatOp, tt::AddPtrOp, tt::LoadOp, tt::StoreOp>(op))
    return true;
  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.isSplat();
  }
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op);
}

// 在一个 tt.func 内部执行一维张量到有界 scf.for 标量循环的改写。
// 前置假设：单基本块内的直通一维块计算（所有张量共享同一个 BLOCK 长度）。
static LogicalResult scalarizeFunc(tt::FuncOp func) {
  if (!llvm::hasSingleElement(func.getBody()))
    return success(); // 含多基本块的标量控制流直接交给第 2 章标量路径

  Block &entry = func.getBody().front();
  int64_t blockLen = -1;
  SmallVector<Operation *> tensorOps;

  // 第一遍扫描：收集全部张量 Op 并确认它们共享同一静态 BLOCK 长度。
  for (Operation &op : entry) {
    bool touchesTensor =
        llvm::any_of(op.getOperandTypes(), [](Type t) { return isa<RankedTensorType>(t); }) ||
        llvm::any_of(op.getResultTypes(), [](Type t) { return isa<RankedTensorType>(t); });
    if (!touchesTensor)
      continue;
    if (!isSupported1DTensorOp(&op, blockLen))
      return op.emitOpError("unsupported tensor op in Chapter 3 1D block lowering"),
             failure();
    tensorOps.push_back(&op);
  }

  // 如果函数完全没有张量操作（纯标量 kernel），原样保留。
  if (tensorOps.empty())
    return success();

  // 在最后一条张量操作（通常是 tt.store）的位置构造有界循环：
  //   scf.for %lane = 0 to BLOCK step 1 : i32 { ... }
  // 循环体代表任意一个 lane 的标量执行逻辑，编译期只需构造一次。
  Operation *anchor = tensorOps.back();
  Location loc = anchor->getLoc();
  OpBuilder builder(anchor);
  Type i32 = builder.getI32Type();
  Value zero = arith::ConstantIntOp::create(builder, loc, i32, 0);
  Value limit = arith::ConstantIntOp::create(builder, loc, i32, blockLen);
  Value step = arith::ConstantIntOp::create(builder, loc, i32, 1);
  auto loop = scf::ForOp::create(builder, loc, zero, limit, step);

  // 保存“原张量 SSA 值 → 当前 lane 对应的标量 SSA 值”映射表。
  DenseMap<Value, Value> laneMap;
  auto mapValue = [&](Value v) -> Value {
    auto it = laneMap.find(v);
    return it != laneMap.end() ? it->second : v; // 标量值（如 pid * BLOCK 或基指针）直接复用
  };

  // 进入循环体（插在默认 scf.yield 之前），按原拓扑顺序逐条构造标量版 Op。
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  Value lane = loop.getInductionVar();

  for (Operation *op : tensorOps) {
    Location opLoc = op->getLoc();

    // 1. tt.make_range {start, end} -> start + lane（标量 i32）
    if (auto range = dyn_cast<tt::MakeRangeOp>(op)) {
      Value val = lane;
      if (range.getStart() != 0) {
        Value start = arith::ConstantIntOp::create(builder, opLoc, i32, range.getStart());
        val = arith::AddIOp::create(builder, opLoc, start, lane);
      }
      laneMap[range.getResult()] = val;
      continue;
    }

    // 2. tt.splat %scalar -> 直接映射到原标量值，零开销消除广播
    if (auto splat = dyn_cast<tt::SplatOp>(op)) {
      laneMap[splat.getResult()] = mapValue(splat.getSrc());
      continue;
    }

    // 3. arith.constant dense<v> -> 标量 arith.constant v
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = cast<DenseElementsAttr>(cst.getValue());
      auto scalarAttr = dense.getSplatValue<TypedAttr>();
      auto scalarCst = arith::ConstantOp::create(builder, opLoc, scalarAttr);
      laneMap[cst.getResult()] = scalarCst.getResult();
      continue;
    }

    // 4. tt.addptr %ptrs, %offs -> 标量 tt.addptr %base, %off
    //    随后会被第 2 章 2.4 节的 AddPtrLowering 自动转为 llvm.getelementptr！
    if (auto addptr = dyn_cast<tt::AddPtrOp>(op)) {
      Value ptr = mapValue(addptr.getPtr());
      Value off = mapValue(addptr.getOffset());
      auto scalarAddPtr = tt::AddPtrOp::create(builder, opLoc, ptr.getType(), ptr, off);
      laneMap[addptr.getResult()] = scalarAddPtr.getResult();
      continue;
    }

    // 5. tt.load %ptrs [, %mask [, %other]] -> 标量 tt.load
    //    随后会被第 2 章 2.4 节的 LoadLowering 自动包进 scf.if，绝不越界读！
    if (auto load = dyn_cast<tt::LoadOp>(op)) {
      Value ptr = mapValue(load.getPtr());
      Value mask = load.getMask() ? mapValue(load.getMask()) : Value();
      Value other = load.getOther() ? mapValue(load.getOther()) : Value();
      auto scalarLoad = tt::LoadOp::create(
          builder, opLoc, ptr, mask, other,
          load.getCachePolicy().value_or(Attribute()), load.getIsVolatile());
      laneMap[load.getResult()] = scalarLoad.getResult();
      continue;
    }

    // 6. tt.store %ptrs, %vals [, %mask] -> 标量 tt.store
    //    随后会被第 2 章 2.4 节的 StoreLowering 自动包进 scf.if 保护写回！
    if (auto store = dyn_cast<tt::StoreOp>(op)) {
      Value ptr = mapValue(store.getPtr());
      Value val = mapValue(store.getValue());
      Value mask = store.getMask() ? mapValue(store.getMask()) : Value();
      tt::StoreOp::create(builder, opLoc, ptr, val, mask,
                          store.getCachePolicy().value_or(Attribute()),
                          store.getIgnoreCta());
      continue;
    }

    // 7. 其余逐元素 arith（addi/subi/muli/addf/cmpi/cmpf/select 等）：
    //    通过 OperationState 按相同 Op 名与属性，把张量操作数/结果类型替换成标量元素类型。
    OperationState state(opLoc, op->getName());
    for (Value operand : op->getOperands())
      state.addOperands(mapValue(operand));
    for (Type resTy : op->getResultTypes()) {
      auto tensorTy = dyn_cast<RankedTensorType>(resTy);
      state.addTypes(tensorTy ? tensorTy.getElementType() : resTy);
    }
    state.addAttributes(op->getAttrs());
    Operation *scalarOp = builder.create(state);
    for (auto [oldRes, newRes] : llvm::zip(op->getResults(), scalarOp->getResults()))
      laneMap[oldRes] = newRes;
  }

  // 反向删除所有已被标量化替换的旧张量 Op（反向遍历保证先删使用者、再删定义者）。
  for (Operation *op : llvm::reverse(tensorOps))
    op->erase();

  return success();
}

} // namespace

LogicalResult scalarize1DBlocks(ModuleOp module) {
  for (tt::FuncOp func : module.getOps<tt::FuncOp>()) {
    if (failed(scalarizeFunc(func)))
      return failure();
  }
  return success();
}

} // namespace mlir::triton::coral
```

### 3.1.3 更新 `CMakeLists.txt`

在现有目标的源文件列表加入 `BlockLowering.cpp`。下方给出该目标的完整内容。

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

### 3.1.4 挂接 `TritonCoralToLLVM.cpp`

在文件顶部的 `#include "TritonCoralToLLVM/TritonCoralToLLVM.h"` 下方添加：

```cpp
#include "BlockLowering.h"
```

进入 `ConvertTritonCoralToLLVM::runOnOperation()`，在 `ModuleOp module = getOperation();` 后紧接着插入：

```cpp
    // 先将张量运算展开，再沿用 2.4 的标量转换。
    if (failed(scalarize1DBlocks(module))) {
      signalPassFailure();
      return;
    }
```

这段代码之后依次运行 `verifyScalarArithmeticAndMath(module)`、`appendAbiContextArgument(module)` 和 `applyFullConversion`。标量预检只接受标量类型，因此张量展开必须先执行。

## 4. 为什么逐 lane 融合循环在精确原地时合法，部分重叠时非法？

Triton 的语言语义规定：`x = tl.load(X + offs)` 在逻辑上先读完整个 block，再执行 `tl.store(Z + offs, ...)`。而我们把它们融合进了同一个 `for lane in 0..BLOCK` 循环（第 `lane` 轮边读边写）：
- **完全不相交（`X/Y` 与 `Z` 不重叠）**：第 `lane` 轮写 `Z[idx]` 绝不会影响后续轮次读取 `X`/`Y`，完全等价。
- **精确原地别名（`Z == X` 且偏移相同）**：第 `lane` 轮先读 `X[idx]` 再写回同一个 `X[idx]`，下一轮读的是 `X[idx+1]`，互不干扰，因此合法。
- **部分错位重叠（如 `Z == X + 1`）**：第 0 轮写入 `X[1]` 会覆盖第 1 轮还没读的旧值！因此运行时必须在启动前拒绝部分重叠（见 [3.2 节](02-mask-grid-and-boundary.md)）。

## 5. 编译并在真实 Coral RTL 上跑通 `vector_add`

```bash
cmake --build build/coral-llvm24 --target triton --parallel 4
```

不要只看中间 IR——本节直接复用 2.6 已打通的 `rtl_transport.py`，把你刚写好的 `BlockLowering.cpp` 编译出的 `vector_add.elf` 送进真实 **`coral-rvv-sim` Verilator RTL** 实跑两轮：
1. **单块满载（`N = 16, BLOCK = 16, grid = (1, 1, 1)`）**：验证 16 个元素的有界循环完整算对；
2. **跨块 + 尾块哨兵保护（`N = 20, BLOCK = 16, grid = (2, 1, 1)`）**：用同一份 ELF 依次以 `pid = 0`、`pid = 1` 在 core0 上顺序执行，验证第 2 块只写 `Z[16..19]`、绝不踩坏后面的 4 个哨兵 `-9999`！

在仓库根目录执行 `mkdir -p third_party/coral/unittest/L03`，将下面的完整测试保存为 `third_party/coral/unittest/L03/compile_vector_add.py`：

```python
import os
import struct
from pathlib import Path

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")
os.environ.setdefault("TRITON_DEFAULT_BACKEND", "coral")

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.backends.coral.rtl_transport import DTCM_IO_BASE as IO_BASE_ADDR, run_abi_v2_elf
from triton.compiler import ASTSource


@triton.jit(do_not_specialize=("N",))
def vector_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    x = tl.load(X + offsets, mask=valid, other=0)
    y = tl.load(Y + offsets, mask=valid, other=0)
    tl.store(Z + offsets, x + y, mask=valid)


# 1. 编译为静态 RV32 ELF 并核对 LLVM IR 关键结构
source = ASTSource(
    vector_add,
    {"X": "*i32", "Y": "*i32", "Z": "*i32", "N": "i32"},
    constexprs={"BLOCK": 16},
)
compiled = triton.compile(source, target=GPUTarget("coral", "coral-rv32", 1))
llir = compiled.asm["llir"]
elf = compiled.asm["elf"]

out_dir = Path("/tmp/coral-ch03")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "vector_add.ll").write_text(llir, encoding="utf-8")
(out_dir / "vector_add.elf").write_bytes(elf)

# 确认 LLVM IR 中包含：读取 pid(offset 2)、循环 phi、以及条件分支保护的 load/store。
assert "getelementptr i32, ptr %4, i32 2" in llir
assert "icmp slt i32" in llir and "phi i32" in llir
assert elf.startswith(b"\x7fELF")

# 2. 单块真 RTL 实跑（N = 16, BLOCK = 16, grid = (1, 1, 1)）
xs_16 = [i * 3 - 10 for i in range(16)]
ys_16 = [100 + i for i in range(16)]
zs_init_16 = [-1] * 16
x_addr = IO_BASE_ADDR
y_addr = x_addr + 16 * 4
z_addr = y_addr + 16 * 4

res1 = run_abi_v2_elf(
    elf,
    bindings=[x_addr, y_addr, z_addr],
    scalars=[16],
    io_payload=struct.pack("<16i16i16i", *xs_16, *ys_16, *zs_init_16),
    program_id=(0, 0, 0),
    num_programs=(1, 1, 1),
    save_elf=out_dir / "vector_add_16_runnable.elf",
)
z_got_16 = list(res1.read_struct(z_addr, "<16i"))
z_exp_16 = [a + b for a, b in zip(xs_16, ys_16)]
assert res1.done == 1 and z_got_16 == z_exp_16, (res1.done, z_got_16, z_exp_16)
print(
    f"PASS vector_add(N=16, 1 program): Z[0..3]={z_got_16[:4]}, Z[12..15]={z_got_16[12:]}, "
    f"insns={res1.retired_instructions}, cycles={res1.core_cycles}"
)

# 3. 跨块 + 尾块哨兵真 RTL 实跑（N = 20, BLOCK = 16, grid = (2, 1, 1)）
n_tail = 20
guard = 4
xs_20 = [i + 1 for i in range(n_tail)]
ys_20 = [i * 10 for i in range(n_tail)]
zs_buf = [-9999] * (n_tail + guard)  # 末尾 4 个哨兵绝不能被越界写破坏！

x2_addr = IO_BASE_ADDR
y2_addr = x2_addr + n_tail * 4
z2_addr = y2_addr + n_tail * 4
dtcm_state = struct.pack(f"<{n_tail}i{n_tail}i{n_tail + guard}i", *xs_20, *ys_20, *zs_buf)

for pid_x in range(2):
    res = run_abi_v2_elf(
        elf,
        bindings=[x2_addr, y2_addr, z2_addr],
        scalars=[n_tail],
        io_payload=dtcm_state,
        program_id=(pid_x, 0, 0),
        num_programs=(2, 1, 1),
    )
    assert res.done == 1
    # 将本轮 core0 写回后的 DTCM 状态接力给下一个逻辑 program
    dtcm_state = res.read_bytes(IO_BASE_ADDR, len(dtcm_state))
    print(f"  program ({pid_x},0,0) finished: insns={res.retired_instructions}, cycles={res.core_cycles}")

z_got_20 = list(struct.unpack_from(f"<{n_tail + guard}i", dtcm_state, z2_addr - IO_BASE_ADDR))
z_exp_20 = [a + b for a, b in zip(xs_20, ys_20)] + [-9999] * guard
assert z_got_20 == z_exp_20, (z_got_20, z_exp_20)
print(f"PASS vector_add(N=20, 2 programs + 4 guards): Z[16..23]={z_got_20[16:]}")
```

```bash
TRITON_ALWAYS_COMPILE=1 .venv/bin/python third_party/coral/unittest/L03/compile_vector_add.py
```

预期输出（指令数与周期数随优化等级略有浮动）：

```text
PASS vector_add(N=16, 1 program): Z[0..3]=[90, 94, 98, 102], Z[12..15]=[138, 142, 146, 150], insns=..., cycles=...
  program (0,0,0) finished: insns=..., cycles=...
  program (1,0,0) finished: insns=..., cycles=...
PASS vector_add(N=20, 2 programs + 4 guards): Z[16..23]=[177, 188, 199, 210, -9999, -9999, -9999, -9999]
```

这一步跑通后，你的真实 C++ 后端就已经把标准 Triton `vector_add` **完整在真实 Coral 单核硬件 RTL 上跑通了**！下一节补齐启动期边界校验（`block_launch.py`）并验收 `other` 填充、非法空指针 `mask=0` 与 3D 75-program Grid：[3.2 节：Mask 防越界、逻辑 Grid 边界与 Coral RTL 验收](02-mask-grid-and-boundary.md)。

### 宿主逻辑自检（无仿真器依赖）

运行 [test_ch03_block_mask_host.py](../../examples/ch03/test_ch03_block_mask_host.py) 验证 1D 尾块、`N=0` 守卫、`other=7` 填充、3D `pid/grid` 打包与启动越界/部分别名拦截：

```bash
python3 -B docs/codex/triton-coral/examples/ch03/test_ch03_block_mask_host.py
```
