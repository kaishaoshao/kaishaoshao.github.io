# 6.1 节：按目标 VLEN 和动态 VL 分段向量化

## 1. 这节课做什么
- **功能目标**：按目标 VLEN 和动态 VL 分段向量化。
- **支持语法**：`跨 VLEN 逻辑块向量化切分`
- **涉及方言**：vector 方言 / RVV 目标配置
- **所属章节**：第 6 章（CLI 门禁参数：`--stage S5`）
- **实现注意**：物理 VLEN 来自当前配置。尾块必须使用动态 VL 或有效 mask，不得越界读取物理字节。

## 2. 把每轮长度和逐 lane 掩码分开

| 量 | 含义 |
| --- | --- |
| `BLOCK` | Triton program 内的逻辑元素数。 |
| `VLEN` | 目标的物理向量寄存器宽度，单位是 bit。 |
| `VLMAX` | 当前 SEW/LMUL 配置最多能容纳的元素数，按 `LMUL × VLEN / SEW` 计算。 |
| `vl` | 本轮执行的元素数。将剩余合法元素数作为 AVL 请求，写回索引使用硬件返回的实际 `vl`。 |
| lane mask | 在有效长度内逐 lane 决定是否读写，可以在中间留下空洞。 |

在 `N=37, BLOCK=64` 的例子中，尾部只允许访问索引 `0..36`。当有效 lane 是一个连续前缀时，可在 RVV lowering 中用 `vl` 表达前缀。如果只访问其中的偶数索引，继续保留逐 lane mask。表达 load 的 `other` 时使用明确的 passthrough，表达 store 时屏蔽相应的写入。若后续计算会读取 inactive lane 的 `other`，降低时还要显式保留该值。 [MLIR Vector](https://mlir.llvm.org/docs/Dialects/Vector/) · [LLVM RVV lowering](https://llvm.org/docs/RISCV/RISCVVectorExtension.html)

## 3. 观察标准 Vector IR 如何保留掩码

将下面的片段保存为 `"$CORAL_TEST_OUT/masked-copy.mlir"`。调用者传入满足 `0 <= remaining <= 8` 的剩余元素数，以及逻辑谓词 `selected`。例如 `base=32`、`remaining=5`、`selected` 取偶数 lane 时，仅有设备元素 `32`、`34`、`36` 被读写。

```mlir
func.func @masked_copy(%x: memref<?xi32>, %y: memref<?xi32>,
                       %base: index, %remaining: index,
                       %selected: vector<8xi1>) {
  %prefix = vector.create_mask %remaining : vector<8xi1>
  %active = arith.andi %prefix, %selected : vector<8xi1>
  %other = arith.constant dense<7> : vector<8xi32>
  %values = vector.maskedload %x[%base], %active, %other
      : memref<?xi32>, vector<8xi1>, vector<8xi32> into vector<8xi32>
  vector.maskedstore %y[%base], %active, %values
      : memref<?xi32>, vector<8xi1>, vector<8xi32>
  return
}
```

## 3.5 接入 Coral 后端：`start.S`、`compiler.py` 与 `StandardPipeline` 升级

为了把 RVV 向量指令真正无缝接到第 2–5 章已经建好的后端工程里，需要同步做三处最小增量升级（后续第 7、8 章的矩阵与数学叶函数都直接复用这里的钩子）：

### 1) 升级 `third_party/coral/backend/runtime/start.S`（开启 `mstatus.VS`）

[2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 的 `start.S` 只开启了浮点单元状态 `mstatus.FS`（bit[14:13] = `0x6000`）。在裸机上执行任何 RVV 指令（如 `vsetvli` / `vle32.v`）之前，**必须同步开启向量扩展状态 `mstatus.VS`（bit[10:9] = `0x0600`）**，否则硬件会直接触发非法指令异常：

```asm
  /* [6.1 升级 2.5] 同时开启 mstatus.FS (0x6000) 与 mstatus.VS (0x0600)，
   * 对应 bit[14:13]=11 与 bit[10:9]=11。第 7 章开启 Zvt 时再补充矩阵状态位。 */
  li t0, 0x6600
  csrs mstatus, t0
  csrw 0x003, zero
```

### 2) 升级 `third_party/coral/backend/compiler.py`（RVV 编译参数与叶函数静态链接钩子）

1. 将 2.5 的 `_CORAL_FLAGS` 升级为启用 RVV 嵌入式整数向量子集（`zve32x` + `zvl128b`）：
   ```python
   # [6.1 升级 2.5] 追加 _zve32x_zvl128b；若需同时保留纯标量配置，可按 CoralOptions 切换。
   _CORAL_FLAGS = ("-march=rv32imf_zicsr_zve32x_zvl128b", "-mabi=ilp32", "-mno-relax")
   ```
2. 在 `compiler.py` 增加以下设备叶函数列表。第 6 章使用 `collectives.c`，后续可加入 `matmul.c`、`PortableWorkloadLeaves.c` 和 `HalfMatmul.c`。设备专用编译的 `zvt.o` 由第 7.3 节单独提供。
   ```python
   # [6.1 新增] 第 6–8 章按需追加的设备端静态叶函数（位于 backend/runtime/ 下）。
   _RUNTIME_EXTRA_SRCS: tuple[str, ...] = (
       # "collectives.c",  # 6.2 节放入 runtime/ 后取消注释
   )

   _RUNTIME_EXTRA_HEADERS: tuple[str, ...] = ()
   _RUNTIME_EXTRA_OBJECTS: tuple[str, ...] = ()

   # 在 CoralBackend.hash() 已有的 _RUNTIME_FILES 循环后追加。
   for name in (*_RUNTIME_EXTRA_SRCS, *_RUNTIME_EXTRA_HEADERS, *_RUNTIME_EXTRA_OBJECTS):
     digest.update(name.encode("utf-8"))
     digest.update(hashlib.sha256((_RUNTIME / name).read_bytes()).digest())

   # 在 make_elf() 编译完 start.o / entry.o / kernel.o 之后追加。
   extra_objs = []
   for src_name in _RUNTIME_EXTRA_SRCS:
     obj = work / f"{Path(src_name).stem}.o"
     run(clang, *target, "-O2", "-ffreestanding", "-fno-stack-protector",
         "-I", str(_RUNTIME), "-c", str(_RUNTIME / src_name), "-o", str(obj))
     extra_objs.append(str(obj))

   extra_objs.extend(str(_RUNTIME / name) for name in _RUNTIME_EXTRA_OBJECTS)
   link_flags = ("-m", "elf32lriscv", "-static", "--no-relax", "--no-undefined")
   objects = (str(entry_o), str(kernel_o), *extra_objs)
   run(linker, *link_flags, "-T", str(_RUNTIME / "link.ld"),
       str(start_o), *objects, "-o", str(elf))
   ```

两个链接命令分别保留在各自的分支。将叶函数用到的项目头文件名登记进 `_RUNTIME_EXTRA_HEADERS`，预编译对象登记进 `_RUNTIME_EXTRA_OBJECTS`，让对应输入变化时缓存能失效。

### 3) 主线 MLIR 向量化管线：`Linalg → MLIR Vector → RVV LLVM IR`

仅仅加一行 `createConvertVectorToLLVMPass()` 还不够——你必须把第 5 章 Bufferization 之后的 `linalg.generic` / `linalg.reduce` 真正向量化到 MLIR `vector` 方言，并在降到 LLVM IR 时锁死 **RV32 32-bit 索引**与**严格 IEEE-754 浮点归约顺序**。

完整可编译实现已保存在 [examples/ch06/RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)（已通过锁定 LLVM 24 `clang++ -std=c++20 -Wall -Wextra -Werror` 编译验证），核心 Pass 顺序如下：

```text
Bufferized Linalg (第 5 章产出)
  │
  ▼ 1. CoralLinalgVectorizePass      按 VLEN / elemBits 调用 linalg::vectorize()
  │                                  （支持定长 vector<4xi32> 与可伸缩 vector<[4]xi32>）
  ▼ 2. LowerVectorMultiReductionPass 把多维归约拆成 vector.reduction（InnerReduction）
  ▼ 3. LowerVectorMaskPass           消解高阶 vector.mask 区域，保留 maskedload/store
  ▼ 4. ConvertVectorToSCFPass        把带步长的 transfer_read/write 降为 SCF + masked 访存
  ▼ 5. ConvertLinalgToLoopsPass      未向量化的复杂 Linalg Op 自动标量循环兜底（零回退风险）
  ▼ 6. ConvertMathToLibm + SCF/MemRef + ConvertVectorToLLVM(force32BitVectorIndices=true)
  │
  ▼ LLVM RVV 后端 (llc/clang -march=rv32imf_zicsr_zve32x_zvl128b) -> vsetvli / vle32.v / vredsum.vs
```

完整可编译 C++ 管线代码（[RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp)，已通过锁定 LLVM 24 `-std=c++20 -Wall -Wextra -Werror` 校验）：

```cpp
// Coral Ch06: Linalg -> MLIR Vector -> RV32 RVV LLVM IR 向量化与归约降级管线。
// 直接衔接第 5 章 examples/ch05/StandardPipeline.cpp（在 Bufferization 之后、
// ConvertLinalgToLoops 之前执行向量化，保留严格 IEEE-754 归约与 RV32 32-bit 索引）。

#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

// 计算目标 VLEN（默认 128 bit）在单个向量寄存器组（LMUL=1）下的基准 lane 数。
// 例如 VLEN=128, e32 -> 4 lanes；开启 scalable 后对应 RVV 可伸缩向量 vector<[4]xi32>。
static int64_t computeVectorLanes(unsigned vlenBits, Type elemType) {
  unsigned elemBits = elemType.isIntOrFloat() ? elemType.getIntOrFloatBitWidth() : 32;
  if (elemBits == 0 || elemBits > vlenBits)
    return 1;
  return static_cast<int64_t>(vlenBits / elemBits);
}

// 对第 5 章 Bufferization 之后的一维/二维 Linalg 运算（generic / reduce / copy 等）
// 尝试按目标 VLEN 执行 MLIR linalg::vectorize；无法向量化的复杂 Op 保留给后续
// ConvertLinalgToLoopsPass 标量兜底，保证零回退风险。
struct CoralLinalgVectorizePass
    : public PassWrapper<CoralLinalgVectorizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLinalgVectorizePass)

  unsigned vlenBits = 128;
  bool useScalable = false;

  CoralLinalgVectorizePass() = default;
  CoralLinalgVectorizePass(unsigned vlen, bool scalable)
      : vlenBits(vlen), useScalable(scalable) {}

  StringRef getArgument() const final { return "coral-linalg-vectorize"; }
  StringRef getDescription() const final {
    return "Vectorize Linalg elementwise and reduction ops to MLIR Vector for RVV";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(func.getContext());

    SmallVector<linalg::LinalgOp> candidates;
    func.walk([&](linalg::LinalgOp op) {
      // 只对已带至少 1 个并行或归约循环且无嵌套控制流的规则 LinalgOp 向量化。
      if (op.getNumLoops() >= 1 && op.getNumDpsInits() >= 1)
        candidates.push_back(op);
    });

    for (linalg::LinalgOp op : candidates) {
      if (!op || !op->getBlock())
        continue;
      auto initType = dyn_cast<ShapedType>(op.getDpsInits()[0].getType());
      if (!initType)
        continue;

      SmallVector<int64_t> vectorSizes;
      SmallVector<bool> scalableDims;
      int64_t lanes = computeVectorLanes(vlenBits, initType.getElementType());
      for (unsigned i = 0; i < op.getNumLoops(); ++i) {
        bool isInnermost = (i + 1 == op.getNumLoops());
        vectorSizes.push_back(isInnermost ? lanes : 1);
        scalableDims.push_back(isInnermost && useScalable);
      }

      rewriter.setInsertionPoint(op);
      // 静态超界或不支持的 LinalgOp 返回 failure 时静默保留，由后续 LinalgToLoops 兜底。
      (void)linalg::vectorize(rewriter, op.getOperation(), vectorSizes, scalableDims);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLinalgVectorizePass(unsigned vlenBits = 128,
                                                     bool useScalable = false) {
  return std::make_unique<CoralLinalgVectorizePass>(vlenBits, useScalable);
}

// 第 6 章完整结构化向量化降级管线（替换第 5 章的 addCoralStandardLLVM）：
// Linalg -> Vector -> (MultiReduction + Mask 降级) -> VectorToSCF -> RV32 LLVM IR。
void addCoralVectorToRVVLLVM(PassManager &pm,
                             unsigned vlenBits = 128,
                             bool useScalable = false) {
  // 1. 优先将规则 Linalg 运算与归约向量化到 MLIR Vector 方言（保留 vector.mask）。
  pm.addNestedPass<func::FuncOp>(
      createCoralLinalgVectorizePass(vlenBits, useScalable));
  pm.addPass(createCanonicalizerPass());

  // 2. 降级高维归约（vector.multi_reduction -> vector.reduction）与显式 vector.mask。
  pm.addNestedPass<func::FuncOp>(vector::createLowerVectorMultiReductionPass(
      vector::VectorMultiReductionLowering::InnerReduction));
  pm.addNestedPass<func::FuncOp>(vector::createLowerVectorMaskPass());

  // 3. 将带步长/掩码的 vector.transfer_{read,write} 拆成 SCF 循环或 maskedload/store。
  pm.addNestedPass<func::FuncOp>(createConvertVectorToSCFPass());

  // 4. 未被向量化的剩余 Linalg Op（如复杂二维变长操作）回退到循环降级。
  pm.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());

  // 5. 沿用第 5 章的标准收口顺序：超越数学函数先收口到 C99 libm，再降 SCF/MemRef/Vector。
  pm.addPass(createConvertMathToLibmPass());
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createLowerAffinePass());

  // 6. Vector -> LLVM：禁用浮点重结合以严格遵守 IEEE-754，强制 32-bit 向量索引适配 RV32。
  ConvertVectorToLLVMPassOptions vectorOptions;
  vectorOptions.reassociateFPReductions = false;
  vectorOptions.force32BitVectorIndices = true;
  pm.addPass(createConvertVectorToLLVMPass(vectorOptions));

  FinalizeMemRefToLLVMConversionPassOptions memrefOptions;
  ArithToLLVMConversionPassOptions arithOptions;
  ConvertFuncToLLVMPassOptions funcOptions;
  ConvertControlFlowToLLVMPassOptions cfOptions;
  memrefOptions.indexBitwidth = arithOptions.indexBitwidth = 32;
  funcOptions.indexBitwidth = cfOptions.indexBitwidth = 32;
  pm.addPass(createFinalizeMemRefToLLVMConversionPass(memrefOptions));
  pm.addPass(createArithToLLVMConversionPass(arithOptions));
  pm.addPass(createConvertMathToLLVMPass());
  pm.addPass(createConvertFuncToLLVMPass(funcOptions));
  pm.addPass(createConvertControlFlowToLLVMPass(cfOptions));
  pm.addPass(createUBToLLVMConversionPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
}

} // namespace mlir::coral
```

> **为什么把 `reassociateFPReductions` 设为 `false`？** 浮点加法不满足结合律；开启重结合会改变 `tl.sum` 的舍入误差，破坏第 8 章严格的 IEEE-754 数值对齐。CMake 中需补充链接 `MLIRVectorTransforms`、`MLIRVectorToSCF`、`MLIRVectorToLLVM`。

## 4. 核对 lowering 与设备证据

[collectives.c](../../examples/ch06/collectives.c) 给出了实际 RV32 RVV 分段实现。用 [6.3 的脚本](03-rvv-instructions.md#2-编译运行并检查指令) 在两种 VLEN 下比较结果。第 6.1 节的 MLIR 例子仍用于观察任意 mask 怎样变成 LLVM masked intrinsic。

按 [第一次运行](../../README.md#第一次运行) 设置环境。

```bash
"$CORAL_LLVM_BUILD/bin/mlir-opt" "$CORAL_TEST_OUT/masked-copy.mlir" \
  --convert-vector-to-llvm -o "$CORAL_TEST_OUT/masked-copy-llvm.mlir"
rg 'llvm\.intr\.masked\.(load|store)' "$CORAL_TEST_OUT/masked-copy-llvm.mlir"

"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" --stage S5 \
  --case S5.reduce_sum.n37 --case S5.scan --output "$CORAL_TEST_OUT/s5-vector"
```

第一组命令应看到 LLVM masked load 和 store。若后续 lowering 需要同时传递 mask 和有效向量长度，可查看 LLVM `llvm.vp.*` 对应操作。手写的 `vector<8xi32>` 只用于观察语义，后端根据 VLEN 和实际 `vl` 生成分段代码。第二组命令生成现有 37 元素用例的 TTIR。调试后端时可另做非连续 mask 对照。在输出的未选 lane 和尾部预填哨兵值，检查只有选中的位置被写回；同时检查访存轨迹或边界保护，防止被屏蔽的地址实际发生读取。设备指令证据的核对步骤见 [6.3](03-rvv-instructions.md)。

## 可选进阶优化：面向 RVV 单位步长的循环交换（Pass 6）

在进入 `CoralLinalgVectorizePass` 之前，若 2D `linalg.generic` 沿列遍历行主序张量，RVV 后端只能发射低效跨步加载 `vlse32.v`。挂接 [CoralLoopInterchangePass.cpp](../../examples/ch08/passes/CoralLoopInterchangePass.cpp) 按 stride-1 打分并调用 `linalg::interchangeGenericOp()` 后，实测 `32×32×i32` 列主序加法 **`vlse32.v` 从 `2 → 0`（−100%）、转为连续 `vle32.v`（`0 → 2`）**，RV32V 指令数从 `70 → 60`（**−14.3%**），详见 [8.6 节第 7 节](../ch08-single-core-coverage/06-single-core-optimizations.md#7-优化六面向-rvv-单位步长的循环交换coralloopinterchangepasscpp)。

---

## 导航

- 上一节：[5.6 节：接通结构化编译与 core0 验收](../ch05-structured-tts/06-converge-structured.md)
- 下一节：[6.2 节：实现 sum/max、并列 argmax 与整数扫描](02-reduce-scan.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
