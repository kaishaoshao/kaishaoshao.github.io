# 8.5b 节：Layout/Packing 外提、软件流水与 RVV 循环交换（Pass 4–6）

> 返回总览：[8.5 节：单核编译器进阶优化总览](05-single-core-optimizations.md) · 一键校验：`python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py --sdk "$SDK"`

## 5. 优化四：Layout 优化——Transpose 折叠与 Zvt `linalg.pack` 外提（`CoralZvtPackingPass.cpp`）

### 4A. 零拷贝 Transpose 吸收进 `indexing_maps`
在 `transpose_add(A, B)`（`32×32xf32`）中，运行 `--linalg-generalize-named-ops --linalg-fuse-elementwise-ops` 后，显式的 `linalg.transpose` 彻底消失，转置直接变成了下游 `linalg.generic` 输入操作数的仿射映射 `#map = affine_map<(d0, d1) -> (d1, d0)>`：

```mlir
#map = affine_map<(d0, d1) -> (d1, d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
func.func @transpose_add(%arg0: memref<32x32xf32, strided<[?, ?], offset: ?>>,
                         %arg1: memref<32x32xf32, strided<[?, ?], offset: ?>>) -> memref<32x32xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<32x32xf32>
  linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = ["parallel", "parallel"]}
    ins(%arg0, %arg1 : ...) outs(%alloc : memref<32x32xf32>) {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %0 = arith.addf %in, %in_0 : f32
    linalg.yield %0 : f32
  }
  return %alloc : memref<32x32xf32>
}
```

实测收益：中间 `memref.alloc` 从 **2 → 1**（DTCM `8,192 B → 4,096 B`，**−50.0%**），`llc` 生成的 RV32 指令从 **103 条 → 80 条（−22.3%）**。

### 4B. 显式 Zvt `linalg.pack` + LICM 外提权重打包
[CoralZvtPackingPass.cpp](../../examples/ch08/passes/CoralZvtPackingPass.cpp) 调用 LLVM 24 的 `linalg::pack(rewriter, matmul, {16, 16, 4})` 把 Zvt INT8 微内核所需的 K-major `16×4` / `4×16` 打包显式暴露到 IR 层，紧接着运行标准 `createLoopInvariantCodeMotionPass()`。

当 `64×64×64` Matmul 沿 `M` 维分 4 块迭代时，不依赖循环变量 `%m` 的权重打包 `%pack = linalg.pack %B` 会被自动外提到 `scf.for` 之外，而依赖 `%m` 的左矩阵切片 `%pack_0 = linalg.pack %a_slice` 留在循环内（实测 LLVM 24 输出）：

```mlir
%0 = tensor.empty() : tensor<16x4x4x16xi8>
// LICM 自动外提到循环外：权重 B 仅打包 1 次，而非在循环内重复打包 4 次（−75%）！
%pack = linalg.pack %arg1 inner_dims_pos = [0, 1] inner_tiles = [4, 16] into %0
    : tensor<64x64xi8> -> tensor<16x4x4x16xi8>
%1 = tensor.empty() : tensor<1x16x16x4xi8>
%2 = scf.for %arg3 = %c0 to %c64 step %c16 iter_args(%arg4 = %arg2) -> (tensor<64x64xi32>) {
  %a_slice = tensor.extract_slice %arg0[%arg3, 0] [16, 64] [1, 1] : tensor<64x64xi8> to tensor<16x64xi8>
  %pack_0 = linalg.pack %a_slice inner_dims_pos = [0, 1] inner_tiles = [16, 4] into %1
      : tensor<16x64xi8> -> tensor<1x16x16x4xi8>
  %c_slice = tensor.extract_slice %arg4[%arg3, 0] [16, 64] [1, 1] : tensor<64x64xi32> to tensor<16x64xi32>
  %3 = func.call @coral_zvt_matmul_packed(%pack_0, %pack, %c_slice)
      : (tensor<1x16x16x4xi8>, tensor<16x4x4x16xi8>, tensor<16x64xi32>) -> tensor<16x64xi32>
  %next = tensor.insert_slice %3 into %arg4[%arg3, 0] [16, 64] [1, 1]
      : tensor<16x64xi32> into tensor<64x64xi32>
  scf.yield %next : tensor<64x64xi32>
}
```

### 完整 C++ 源码：[CoralZvtPackingPass.cpp](../../examples/ch08/passes/CoralZvtPackingPass.cpp)

```cpp
// Coral Ch08.6 优化 Pass 4：面向 Zvt 硬件的显式 Layout Packing 与外提（linalg.pack + LICM）
// 挂接位置：第 7.2 节 Bufferization 之前（Tensor 级 Linalg）。
// 核心原理：
//   Coral Zvt INT8 微内核（16x16x4）要求输入 A/B 按 K-major 分块连续排列。
//   若把打包藏在 C 微内核里，每遍历一行 M-tile 都会重复打包权重 B。
//   本 Pass 在 Linalg 层显式发射 linalg.pack / linalg.unpack，将行主序 tensor<MxKxi8>
//   与 tensor<KxNxi8> 重排为 Zvt 友好分块布局（如 16x4 内块），随后配合标准
//   LoopInvariantCodeMotion (LICM) 自动将循环不变的权重 B 打包外提到外层循环之外！

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <cstdint>
#include <memory>

namespace mlir::coral {
namespace {

struct CoralZvtPackingPass
    : public PassWrapper<CoralZvtPackingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralZvtPackingPass)

  // Zvt 硬件微内核内块维度：M=16, N=16, K=4（单条 vtmms.tvv 步进 K=4）
  int64_t innerM = 16;
  int64_t innerN = 16;
  int64_t innerK = 4;

  CoralZvtPackingPass() = default;
  CoralZvtPackingPass(int64_t m, int64_t n, int64_t k)
      : innerM(m), innerN(n), innerK(k) {}

  StringRef getArgument() const final { return "coral-zvt-packing"; }
  StringRef getDescription() const final {
    return "Pack INT8 linalg.matmul operands into Zvt 16x16x4 hardware tile layout";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<linalg::MatmulOp> candidates;
    func.walk([&](linalg::MatmulOp op) {
      if (!op.hasPureTensorSemantics())
        return;
      auto aTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
      auto bTy = dyn_cast<RankedTensorType>(op.getDpsInputs()[1].getType());
      auto cTy = dyn_cast<RankedTensorType>(op.getDpsInits()[0].getType());
      if (!aTy || !bTy || !cTy)
        return;
      // 匹配 Coral Zvt 有符号 INT8 x INT8 -> INT32 矩阵乘
      bool isZvtI8 = aTy.getElementType().isSignlessInteger(8) &&
                     bTy.getElementType().isSignlessInteger(8) &&
                     cTy.getElementType().isSignlessInteger(32);
      if (isZvtI8)
        candidates.push_back(op);
    });

    for (linalg::MatmulOp matmul : candidates) {
      // linalg::pack 按循环维度顺序 [M, N, K] 接收内块尺寸：
      // - 输入 A (M, K) -> tensor<(M/16) x (K/4) x 16 x 4 x i8>
      // - 输入 B (K, N) -> tensor<(K/4) x (N/16) x 4 x 16 x i8>
      // - 输出 C (M, N) -> tensor<(M/16) x (N/16) x 16 x 16 x i32>（末端再接 linalg.unpack）
      SmallVector<OpFoldResult> packedSizes = {
          rewriter.getIndexAttr(innerM),
          rewriter.getIndexAttr(innerN),
          rewriter.getIndexAttr(innerK),
      };
      rewriter.setInsertionPoint(matmul);
      FailureOr<linalg::PackResult> packed =
          linalg::pack(rewriter, cast<linalg::LinalgOp>(matmul.getOperation()), packedSizes);
      if (failed(packed))
        continue;
      // packed->packedLinalgOp 已在原位替换 matmul，且自动生成首尾的 linalg.pack / linalg.unpack。
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralZvtPackingPass(int64_t innerM = 16,
                                                int64_t innerN = 16,
                                                int64_t innerK = 4) {
  return std::make_unique<CoralZvtPackingPass>(innerM, innerN, innerK);
}

// 完整 Zvt Packing + 权重打包外提流水线：
// 先生成显式 linalg.pack，再运行 LICM 把不依赖 M 循环变量的权重 B 打包提到外层！
void addCoralZvtPackingPipeline(PassManager &pm,
                                int64_t innerM = 16,
                                int64_t innerN = 16,
                                int64_t innerK = 4) {
  pm.addNestedPass<func::FuncOp>(createCoralZvtPackingPass(innerM, innerN, innerK));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createLoopInvariantCodeMotionPass());
}

} // namespace mlir::coral
```

---

## 6. 优化五：2 级循环软件流水（`CoralSoftwarePipeliningPass.cpp`）

### 为什么需要做？
在顺序执行的 `scf.for` 中，每次迭代必须先完成 `load / dma_in(i)` 才能执行 `compute(i)`，访存延迟与计算单元完全串行。利用 LLVM 24 MLIR 内置的 **`scf::pipelineForLoop()`**（见 [CoralSoftwarePipeliningPass.cpp](../../examples/ch08/passes/CoralSoftwarePipeliningPass.cpp)），编译器可自动把循环体按 Stage 0（地址计算与预取/加载）与 Stage 1（计算与写回）拆成 **Prologue → Pipelined Steady-State Kernel → Epilogue** 三段：

```cpp
scf::PipeliningOption options;
options.getScheduleFn = buildCoral2StageSchedule; // Stage 0: load/prefetch, Stage 1: compute/store
options.peelEpilogue = true;                      // 剥离尾段，稳态循环体零额外条件分支
(void)scf::pipelineForLoop(rewriter, forOp, options);
```

### 优化前 / 后 RV32 实测汇编对照（`64×f32` 访存计算循环）

- **优化前（串行循环）**：`flw fa5, 0(a1)` 与 `fmul.s fa5, fa0, fa5` 紧挨在一起，Load-to-Use 间隔为 **0 指令**，在顺序发射微架构上直接吃满访存停顿：
  ```asm
  .LBB0_1:
    flw    fa5, 0(a1)          # 刚发出加载
    fmul.s fa5, fa0, fa5       # 下一拍立刻消费 fa5 -> 完整暴露 Load-to-Use 停顿！
    fadd.s fa5, fa0, fa5
    fsw    fa5, 0(a6)
    bne    a6, a0, .LBB0_1
  ```
- **优化后（2 级软件流水，LLVM 24 实测输出）**：Prologue 预取第 0 拍，稳态循环体先消费上一拍就绪的 `fa5`，并在 `fsw` 与分支回跳前提前发出下一拍的 `flw`：
  ```asm
    flw    fa5, 0(a1)          # Prologue: 预取第 0 拍
  .LBB0_1:
    fmul.s fa5, fa0, fa5       # 直接消费上一拍已就绪数据（零 Load-to-Use 停顿）
    fadd.s fa4, fa0, fa5
    flw    fa5, 0(a1)          # 提前预取下一拍，与 fsw / 分支回跳重叠执行
    fsw    fa4, 0(a2)
    bne    a2, a0, .LBB0_1
    fmul.s fa5, fa0, fa5       # Epilogue: 排空最后一拍
    fadd.s fa5, fa0, fa5
    fsw    fa5, 252(a6)
  ```

> **ITCM 体积权衡**：软件流水剥离 Prologue/Epilogue 会多占约 6 条指令（24 B），对高延迟 DMA / 外存访存循环收益极大；当复杂内核逼近 8 KiB ITCM 红线时，可通过编译选项仅对最热外存循环启用。

### 完整 C++ 源码：[CoralSoftwarePipeliningPass.cpp](../../examples/ch08/passes/CoralSoftwarePipeliningPass.cpp)

```cpp
// Coral Ch08.6 优化 Pass 5：面向单通道 DMA/访存的 2 级循环软件流水（Software Pipelining）
// 挂接位置：Bufferization + LinalgToLoops（生成 scf.for）之后、SCFToControlFlow 之前。
// 核心原理：
//   在串行循环中，每次迭代执行 load/copy(i) -> compute(i) -> store(i)，访存延迟完全暴露。
//   本 Pass 利用 LLVM 24 MLIR 内置的 scf::pipelineForLoop()，将循环体自动拆分为 2 个阶段：
//     - Stage 0（预取）：地址计算与源数据读取（memref.load / 异步 DMA 搬入）；
//     - Stage 1（计算与写回）：算术/向量计算与结果存储（memref.store）。
//   自动生成 Prologue（预取第 0 拍）-> Steady-State Kernel（边算第 i 拍、边预取第 i+1 拍）
//   -> Epilogue（收尾第 N-1 拍），把访存/DMA 延迟与计算流水线重叠。

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <memory>
#include <utility>
#include <vector>

namespace mlir::coral {
namespace {

// 判断单条 Op 是否属于 Stage 0（数据预取/地址计算）：
// - 显式读取内存的 memref.load（或带 coral.dma_prefetch 属性的异步搬运 Op）；
// - 只被 Stage 0 消费的纯地址/索引计算（如 arith.addi/muli/index_cast）。
static bool isStage0PrefetchOp(Operation *op) {
  if (isa<memref::LoadOp>(op))
    return true;
  if (op->hasAttr("coral.dma_prefetch"))
    return true;
  if (isPure(op) && op->getNumResults() > 0) {
    bool feedsLoad = false;
    bool feedsCompute = false;
    for (Operation *user : op->getUsers()) {
      if (isa<memref::LoadOp>(user) || user->hasAttr("coral.dma_prefetch"))
        feedsLoad = true;
      else
        feedsCompute = true;
    }
    return feedsLoad && !feedsCompute;
  }
  return false;
}

// 为 scf::pipelineForLoop 构造 2 级调度表：Stage 0 先行预取，Stage 1 消费上一拍预取值并写回。
static void buildCoral2StageSchedule(
    scf::ForOp forOp,
    std::vector<std::pair<Operation *, unsigned>> &schedule) {
  bool hasStage0 = false;
  bool hasStage1 = false;
  std::vector<std::pair<Operation *, unsigned>> stage0Ops;
  std::vector<std::pair<Operation *, unsigned>> stage1Ops;

  for (Operation &op : forOp.getBody()->without_terminator()) {
    if (isStage0PrefetchOp(&op)) {
      hasStage0 = true;
      stage0Ops.emplace_back(&op, 0u);
    } else {
      hasStage1 = true;
      stage1Ops.emplace_back(&op, 1u);
    }
  }
  // 只有同时存在“预取阶段”与“计算阶段”的循环才值得做软件流水，否则保持空 schedule 跳过。
  if (!hasStage0 || !hasStage1)
    return;

  // Steady-State 顺序：先发射下一拍的 Stage 0 预取，再执行当前拍的 Stage 1 计算，
  // 最大化访存/DMA 与计算单元的重叠窗口。
  schedule.insert(schedule.end(), stage0Ops.begin(), stage0Ops.end());
  schedule.insert(schedule.end(), stage1Ops.begin(), stage1Ops.end());
}

struct CoralSoftwarePipeliningPass
    : public PassWrapper<CoralSoftwarePipeliningPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralSoftwarePipeliningPass)

  StringRef getArgument() const final { return "coral-software-pipelining"; }
  StringRef getDescription() const final {
    return "Apply 2-stage load/DMA-compute software pipelining to innermost scf.for loops";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<scf::ForOp> innermostLoops;
    func.walk([&](scf::ForOp forOp) {
      // 只对最内层且不含嵌套控制流（scf.for / scf.if）的规则循环做 2 级软件流水。
      bool hasNestedControl = false;
      for (Operation &op : forOp.getBody()->without_terminator()) {
        if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(&op)) {
          hasNestedControl = true;
          break;
        }
      }
      if (!hasNestedControl)
        innermostLoops.push_back(forOp);
    });

    scf::PipeliningOption options;
    options.getScheduleFn = buildCoral2StageSchedule;
    options.peelEpilogue = true; // 显式剥离 Epilogue，避免循环体内插入条件判断分支。

    for (scf::ForOp forOp : innermostLoops) {
      rewriter.setInsertionPoint(forOp);
      // 某些带跨迭代内存依赖或 trip count 过小的循环返回 failure 时静默保留原循环。
      (void)scf::pipelineForLoop(rewriter, forOp, options);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralSoftwarePipeliningPass() {
  return std::make_unique<CoralSoftwarePipeliningPass>();
}

} // namespace mlir::coral
```

---

## 7. 优化六：面向 RVV 单位步长的循环交换（`CoralLoopInterchangePass.cpp`）

### 为什么对 RVV 至关重要？
如果一个 2D `linalg.generic` 按列遍历行主序数组（`affine_map<(d0, d1) -> (d1, d0)>`），最内层相邻迭代的地址跨步为整行字节数（如 `32 × 4 = 128 B`）。LLVM RVV 后端只能发射高代价的跨步向量加载 **`vlse32.v`**（甚至放弃向量化）。

[CoralLoopInterchangePass.cpp](../../examples/ch08/passes/CoralLoopInterchangePass.cpp) 给每个并行循环维度按“命中输出/输入最内维（stride=1）”打分（输出权重 +2、输入权重 +1），再调用 `linalg::interchangeGenericOp(rewriter, generic, perm)` 把最高分连续维度换到最内层。

### 优化前 / 后 RV32V 实测对照（`32×32×i32` 列主序加法，`-mattr=+m,+f,+zve32f,+zvl128b`）

| 指标 | 优化前（列主序跨步遍历） | 优化后（`interchange [1, 0]` 单位步长） | 实测收益 |
| --- | :---: | :---: | :---: |
| 跨步向量加载 `vlse32.v` | **2 条** | **0 条** | **−100%** |
| 连续单位步长加载 `vle32.v` | 0 条 | **2 条** | 全面切换为高效连续访存 |
| RV32V 总机器指令数 | 70 条 | **60 条** | **−14.3%** |

### 完整 C++ 源码：[CoralLoopInterchangePass.cpp](../../examples/ch08/passes/CoralLoopInterchangePass.cpp)

```cpp
// Coral Ch08.6 优化 Pass 6：面向 RVV 单位步长访存的循环交换（Loop Interchange）
// 挂接位置：Linalg 阶段（第 6.1 节 RVVVectorizePipeline 之前）。
// 核心原理：
//   当 2D linalg.generic 的最内层循环沿“列”遍历行主序张量（如 affine_map<(d0, d1) -> (d1, d0)>）时，
//   相邻迭代访问地址间隔 stride = row_bytes（跨步访存），RVV 后端只能生成低效的 vlse32.v
//   甚至退化为标量循环。本 Pass 对每个并行维度按“成为 stride-1 连续访存的权重”打分，
//   自动调用 linalg::interchangeGenericOp() 把连续维度交换到最内层，打通高效 vle32.v/vse32.v！

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include <memory>
#include <numeric>

namespace mlir::coral {
namespace {

// 计算将循环维度 dim 放到最内层时的“单位步长收益分”：
// - 输出张量最内维正好是 dim -> +2 分（连续写回避免写合并惩罚与 RMW 冲突）；
// - 输入张量最内维正好是 dim -> +1 分（触发连续向量加载 vle32.v）。
static int scoreUnitStrideDimension(linalg::GenericOp op, unsigned dim) {
  int score = 0;
  unsigned numInputs = op.getNumDpsInputs();
  SmallVector<AffineMap> maps = op.getIndexingMapsArray();
  for (unsigned idx = 0; idx < maps.size(); ++idx) {
    AffineMap map = maps[idx];
    if (map.getNumResults() == 0)
      continue;
    auto innermostExpr = dyn_cast<AffineDimExpr>(map.getResults().back());
    if (innermostExpr && innermostExpr.getPosition() == dim) {
      bool isOutput = (idx >= numInputs);
      score += isOutput ? 2 : 1;
    }
  }
  return score;
}

struct CoralLoopInterchangePass
    : public PassWrapper<CoralLoopInterchangePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoralLoopInterchangePass)

  StringRef getArgument() const final { return "coral-loop-interchange"; }
  StringRef getDescription() const final {
    return "Interchange Linalg parallel loops to make innermost accesses unit-stride for RVV";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(&getContext());

    SmallVector<linalg::GenericOp> candidates;
    func.walk([&](linalg::GenericOp op) {
      if (op.getNumLoops() >= 2 && op.getNumReductionLoops() == 0)
        candidates.push_back(op);
    });

    for (linalg::GenericOp generic : candidates) {
      unsigned numLoops = generic.getNumLoops();
      unsigned bestDim = numLoops - 1;
      int bestScore = scoreUnitStrideDimension(generic, bestDim);

      for (unsigned d = 0; d + 1 < numLoops; ++d) {
        int s = scoreUnitStrideDimension(generic, d);
        if (s > bestScore) {
          bestScore = s;
          bestDim = d;
        }
      }
      // 最内层已经是最佳连续维度，无需交换。
      if (bestDim == numLoops - 1)
        continue;

      // 构造置换向量：将 bestDim 移到最后（最内层），其余维度保持相对顺序不变。
      SmallVector<unsigned> perm;
      perm.reserve(numLoops);
      for (unsigned d = 0; d < numLoops; ++d) {
        if (d != bestDim)
          perm.push_back(d);
      }
      perm.push_back(bestDim);

      rewriter.setInsertionPoint(generic);
      (void)linalg::interchangeGenericOp(rewriter, generic, perm);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createCoralLoopInterchangePass() {
  return std::make_unique<CoralLoopInterchangePass>();
}

} // namespace mlir::coral
```

---

---

## 导航

- 上一节：[8.5a 节：算子融合、DTCM 自动 Tiling 与静态内存复用（Pass 1–3）](05a-opt-fusion-tiling-memory.md)
- 下一节：[8.5c 节：零 `entry.c` IR 级入口包装与 INT8 QDQ 融合（Pass 7–8）](05c-opt-entry-and-qdq.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
