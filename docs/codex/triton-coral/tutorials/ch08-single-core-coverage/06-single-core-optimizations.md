# 8.6 节：单核编译器进阶优化总览与 IR 级入口内联

## 1. 这节课做什么

在第 1–8.5 节完整跑通单核 Triton 语法、RVV 向量、Zvt 矩阵与 ABI v2/v3/v4 之后、进入最后 3 章（第 10–12 章片外 DMA 与物理多核）之前，本节作为**单核编译器优化总收口**，把拆散挂接在第 5、6、7 章以及本节的 针对 CoralNPU 边缘硬件最痛的四道红线（**32 KiB DTCM 容量、8 KiB ITCM 体积、128-bit RVV 访存效率、Zvt `16×16×4` K-major 布局**），落地 **8 个完整可编译的 LLVM 24 MLIR C++ Pass**（含 INT8 QDQ 量化融合）（覆盖图融合、DTCM Tiling、静态内存复用、Zvt Layout Packing、循环软件流水、RVV 单位步长循环交换、IR 级入口内联，均位于 `examples/ch08/passes/`，全部通过锁定 LLVM 24 `clang++ -std=c++20 -Wall -Wextra -Werror` 编译校验），并给出 `mlir-opt` + `llc` 实测的优化前/后 IR、DTCM 字节数与 RV32 机器指令数对照。

```text
第 5 章结构化 Linalg (Tensor 级)
  ├─ 1. CoralElementwiseFusion.cpp      算子融合（逐元素融合 + Matmul Epilogue Tile-and-Fuse + Transpose 折叠）
  ├─ 2. CoralDTCMTilingPass.cpp         面向 32 KiB DTCM 约束的自动 Tiling（对齐 Zvt 16x16x32 / RVV VLMAX）
  ├─ 4. CoralZvtPackingPass.cpp         Zvt 显式 linalg.pack / unpack 重排 + LICM 外提权重打包
  ├─ 6. CoralLoopInterchangePass.cpp    访存驱动循环交换（消除跨步 vlse32.v，打通 RVV 单位步长 vle32.v）
  ▼
OneShotBufferize (第 5.5 节)
  ├─ 3. CoralStaticMemoryPlanner.cpp    基于存活区间的 First-Fit 静态 DTCM Arena 内存复用（消除 malloc）
  ├─ 5. CoralSoftwarePipeliningPass.cpp 2 级循环软件流水（Prologue / Steady-State / Epilogue 隐藏访存延迟）
  ▼
第 6/7 章 Vector/RVV + Zvt -> LLVM Dialect
  ├─ 7. CoralKernelEntryPass.cpp        零 entry.c 的 IR 级入口包装与内联（消灭 call 栈帧，压缩 8 KiB ITCM）
  ▼
静态 RV32 ELF
```

### 八项优化实测收益总览（锁定 LLVM 24 SDK + RV32IMF_Zve32x 实测）

| 优化模块 | C++ Pass 文件 | 典型测试算子 | 优化前 | 优化后 | 实测收益 |
| --- | --- | --- | --- | --- | --- |
| **1. 算子融合** | [CoralElementwiseFusion.cpp](../../examples/ch08/passes/CoralElementwiseFusion.cpp) | Softmax 核心链（`sub→exp→mul`，256×f32） | 3 个 `alloc`（3,072 B）、3 个 `generic`、87 条 RV32 指令 | 1 个 `alloc`（1,024 B）、1 个 `generic`、66 条 RV32 指令 | **DTCM −66.7%**，**指令数 −24.1%** |
| **2. DTCM 自动 Tiling** | [CoralDTCMTilingPass.cpp](../../examples/ch08/passes/CoralDTCMTilingPass.cpp) | INT8 Matmul（`128×128×64`） | 单块工作集 81,920 B（远超 27.7 KiB DTCM） | 自动切为 `16×16×32` Zvt 块，工作集 2,048 B（3 层 `scf.for`） | **工作集 −97.5%**（从溢出变为轻松装入） |
| **3. 静态内存复用** | [CoralStaticMemoryPlanner.cpp](../../examples/ch08/passes/CoralStaticMemoryPlanner.cpp) | 4 阶段中间缓冲（各 4 KiB，流水存活） | 4 次 `malloc`、保守线性叠加 16,384 B、90 条 RV32 指令 | **0 次 `malloc`**、单一静态 Arena 8,192 B、63 条 RV32 指令 | **DTCM 峰值 −50.0%**，**指令数 −30.0%**，彻底去堆分配 |
| **4A. Transpose 折叠** | [CoralElementwiseFusion.cpp](../../examples/ch08/passes/CoralElementwiseFusion.cpp) | `transpose + add`（`32×32×f32`） | 2 个 `alloc`（8,192 B）、103 条 RV32 指令 | 1 个 `alloc`（4,096 B）、80 条 RV32 指令 | **DTCM −50.0%**，**指令数 −22.3%** |
| **4B. Zvt Packing + LICM** | [CoralZvtPackingPass.cpp](../../examples/ch08/passes/CoralZvtPackingPass.cpp) | `64×64×64` INT8 Matmul（M 维 4 步） | 权重 `B` 在 `scf.for` 内重复打包 **4 次** | `linalg.pack %B` 自动外提到 `scf.for` 外，仅打包 **1 次** | **权重重排次数 −75.0%** |
| **5. 循环软件流水** | [CoralSoftwarePipeliningPass.cpp](../../examples/ch08/passes/CoralSoftwarePipeliningPass.cpp) | 64×f32 访存-计算循环（`flw→fmul→fadd→fsw`） | 稳态循环内 `flw` 紧贴 `fmul.s`（0 指令间隔，暴露全延迟） | 拆为 Prologue/Kernel/Epilogue，稳态先算上一拍再发射下拍 `flw` | **彻底解开 Load-to-Use RAW 停顿**（代码 +6 条，受 ITCM 权衡控制） |
| **6. RVV 循环交换** | [CoralLoopInterchangePass.cpp](../../examples/ch08/passes/CoralLoopInterchangePass.cpp) | 列主序遍历 `32×32×i32`（stride=128B） | **2 条跨步 `vlse32.v`**、0 条 `vle32.v`、70 条 RV32V 指令 | **0 条 `vlse32.v`**、**2 条连续 `vle32.v`**、60 条 RV32V 指令 | **100% 消除跨步向量访存**，**指令数 −14.3%** |
| **7. IR 级入口内联** | [CoralKernelEntryPass.cpp](../../examples/ch08/passes/CoralKernelEntryPass.cpp) | `vec_add` 裸机入口（`entry.o + kernel.o` vs 单模块） | `144 B` `.text`、37 条指令、1 次 `call`、多 1 次 `clang` 进程 | **`100 B` `.text`**、**26 条指令**、**0 次 `call`**、零 `entry.c` | **原始 `.text` −30.6%**，**指令数 −29.7%**，零外部 `entry.c` |
| **8. INT8 QDQ 量化融合** | [CoralQdqFusionPass.cpp](../../examples/ch08/passes/CoralQdqFusionPass.cpp) | 量化 Linear（`dequant(i8)→FP32 matmul`） | 输入膨胀为 FP32（4,096 B/tile），无法命中 Zvt 硬件 | 重写为原生 INT8→INT32 `matmul`（1,024 B/tile）+ 合并缩放 Epilogue | **输入 DTCM −75.0%**，直接解锁 Zvt INT8 硬件加速 |

> **如何一键复现上表全部数据**：见本节 [第 11 节验证脚本](#12-一键编译验证与前后数据复现)。

---

## 2. 优化一：算子融合（`CoralElementwiseFusion.cpp`）

### 为什么需要做？
即使 Triton 源码已经把 Softmax 的 `sub → exp → mul` 写在一个 `@triton.jit` 里，第 5 章降到 `Linalg` 后它们仍是三条独立的 `linalg.generic`。如果不先融合再进 `OneShotBufferize`，中间两条 `linalg.generic` 各自都会分配一块 `memref<256xf32>`，徒增 2 倍 DTCM 占用和 2 轮读写循环。

### 核心 Pass 设计（节选自 [CoralElementwiseFusion.cpp](../../examples/ch08/passes/CoralElementwiseFusion.cpp)）

1. **受控逐元素融合**：注册 `linalg::populateElementwiseOpsFusionPatterns`，通过 `shouldFuseElementwiseOnCoral()` 限制**仅融合单消费者（`hasOneUse()`）且总输入数 `< 6`** 的算子，防止在 32 个通用寄存器的 RV32 核上过度融合引发寄存器溢出或撑大 8 KiB ITCM。
2. **Matmul + Epilogue Tile-and-Fuse**：匹配 `linalg.matmul` 的逐元素消费者（如 `bias + relu`），调用 `scf::tileConsumerAndFuseProducersUsingSCF` 按输出 `16×16` tile 融进同一个 `scf.for`：

```cpp
scf::SCFTileAndFuseOptions opts;
opts.setTilingOptions(scf::SCFTilingOptions().setTileSizes({
    rewriter.getIndexAttr(epilogueTileM), // 16
    rewriter.getIndexAttr(epilogueTileN), // 16
}));
FailureOr<scf::SCFTileAndFuseResult> fused =
    scf::tileConsumerAndFuseProducersUsingSCF(rewriter, tilingIface, opts);
if (succeeded(fused)) {
  for (auto &[oldVal, newVal] : fused->replacements)
    rewriter.replaceAllUsesWith(oldVal, newVal);
}
```

### 优化前 / 后 IR 实测对照（`softmax_core`）

- **优化前**（未融合直接 Bufferize）：产出 **3 次 `memref.alloc() : memref<256xf32>`**（总计 `3,072 B`）与 3 个独立的 `linalg.generic`，`llc` 生成 **87 条** RV32 机器指令。
- **优化后**（`--linalg-fuse-elementwise-ops --canonicalize --cse` 后 Bufferize，锁定 LLVM 24 实测输出）：

```mlir
#map = affine_map<(d0) -> (d0)>
module {
  func.func @softmax_core(%arg0: memref<256xf32, strided<[?], offset: ?>>,
                          %arg1: f32, %arg2: f32) -> memref<256xf32> {
    %alloc = memref.alloc() alignment = 64 : memref<256xf32>
    linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%arg0 : memref<256xf32, strided<[?], offset: ?>>)
      outs(%alloc : memref<256xf32>) {
    ^bb0(%in: f32, %out: f32):
      %0 = arith.subf %in, %arg1 : f32
      %1 = math.exp %0 : f32
      %2 = arith.mulf %1, %arg2 : f32
      linalg.yield %2 : f32
    }
    return %alloc : memref<256xf32>
  }
}
```

三条循环合并为一条，`memref.alloc` 从 **3 → 1**（`3,072 B → 1,024 B`），`llc` 生成的 RV32 汇编指令从 **87 条 → 66 条（−24.1%）**。

---

## 3. 优化二：面向 32 KiB DTCM 约束的自动 Tiling（`CoralDTCMTilingPass.cpp`）

### 硬件预算建模
Coral 单核 DTCM 总容量 `32 KiB`，扣除 `256 B` ABI 参数帧与顶部 `4 KiB` 栈区后，可用数据缓冲约 `27.7 KiB`（取 `24 KiB` 安全上限；双缓冲模式下再折半为 `12 KiB`）。对于 INT8→INT32 矩阵乘 `M×N×K`：

$$
T_M \cdot T_K \cdot 1 + T_K \cdot T_N \cdot 1 + T_M \cdot T_N \cdot 4 \le B_{	ext{DTCM}}
$$

且 $(T_M, T_N, T_K)$ 必须对齐第 7.1 节的硬件最小粒度（INT8 Zvt 为 `16×16×32`，FP16 为 `16×16×16`）。

### 核心 Pass 设计（节选自 [CoralDTCMTilingPass.cpp](../../examples/ch08/passes/CoralDTCMTilingPass.cpp)）

- `chooseMatmulTileSizes()` 从 `(min(M,64), min(N,64), min(K,64))` 出发，按 2 的幂逐维折半缩减，直到工作集落入 `effectiveBudget` 且不低于硬件最小粒度；
- 调用 `scf::tileUsingSCF(rewriter, tilingIface, options)` 并固定 `[M, N, K]` 循环顺序（`setInterchange({0, 1, 2})`），让输出累加器 tile `C[16×16]` 在最内层 `K` 循环期间常驻本地，减少回写次数。

### 优化前 / 后 IR 实测对照（`matmul_i8_128`: `128×128×64`）

- **优化前**：单个 `linalg.matmul` 工作集 `128×64×1 + 64×128×1 + 128×128×4 = 81,920 B`，直接触发 `NC_DTCM_CAPACITY` 无法放进 32 KiB DTCM。
- **优化后**（自动切分为 Zvt `16×16×32` 块，工作集降至 `16×32×1 + 32×16×1 + 16×16×4 = 2,048 B`，**−97.5%**）：

```mlir
%0 = scf.for %arg3 = %c0 to %c128 step %c16 iter_args(%arg4 = %arg2) -> (tensor<128x128xi32>) {
  %1 = scf.for %arg5 = %c0 to %c128 step %c16 iter_args(%arg6 = %arg4) -> (tensor<128x128xi32>) {
    %2 = scf.for %arg7 = %c0 to %c64 step %c32 iter_args(%arg8 = %arg6) -> (tensor<128x128xi32>) {
      %a = tensor.extract_slice %arg0[%arg3, %arg7] [16, 32] [1, 1] : tensor<128x64xi8> to tensor<16x32xi8>
      %b = tensor.extract_slice %arg1[%arg7, %arg5] [32, 16] [1, 1] : tensor<64x128xi8> to tensor<32x16xi8>
      %c = tensor.extract_slice %arg8[%arg3, %arg5] [16, 16] [1, 1] : tensor<128x128xi32> to tensor<16x16xi32>
      %3 = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
                         outs(%c : tensor<16x16xi32>) -> tensor<16x16xi32>
      %next = tensor.insert_slice %3 into %arg8[%arg3, %arg5] [16, 16] [1, 1]
          : tensor<16x16xi32> into tensor<128x128xi32>
      scf.yield %next : tensor<128x128xi32>
    }
    scf.yield %2 : tensor<128x128xi32>
  }
  scf.yield %1 : tensor<128x128xi32>
}
```

内层 `linalg.matmul` 恰好严丝合缝命中第 7.2 节 `LowerCoralTile.cpp` 的 `16×16×32` Zvt 匹配规则。

---

## 4. 优化三：基于存活区间的静态 DTCM 内存复用（`CoralStaticMemoryPlanner.cpp`）

### 为什么比第 5 章 `scratch.py` 强得多？
第 5 章 [examples/ch05/scratch.py](../../examples/ch05/scratch.py) 按“所有中间缓冲同时存活”做线性累加；并且 `OneShotBufferize` 生成的 `memref.alloc` 降到 LLVM 后会产生裸机根本不存在的 `call malloc` / `call free`！

[CoralStaticMemoryPlanner.cpp](../../examples/ch08/passes/CoralStaticMemoryPlanner.cpp) 在 `OneShotBufferize` 之后做四件事：
1. **顶层指令时间轴 + 嵌套区域保守延伸**：给顶层函数 Block 每条指令编序号，向上追溯嵌套在 `scf.for`/`scf.if` 中的使用，算出每个局部 `memref.alloc` 的安全存活区间 `[startIdx, endIdx]`；
2. **大块优先 First-Fit 区间偏移分配**：按字节数降序排布，对每个缓冲避开所有时间重叠段，按 16 字节对齐（满足 RVV 128-bit 与 DMA 4 字节对齐）复用已释放区间；
3. **编译期硬预算门禁**：若规划后的峰值仍超 `dtcmBudgetBytes`，直接报错 `NC_DTCM_CAPACITY`；
4. **重写为单一静态 Arena + `memref.view`**：在函数头创建一个 `memref.alloca() : memref<peak x i8>`，把所有 `memref.alloc` 替换为零开销的 `memref.view %arena[%offset][]`，彻底删掉 `memref.dealloc` 与运行时 `malloc`。

### 优化前 / 后实测对照（4 阶段各 4 KiB 流水缓冲）

| 缓冲 | 大小 | 存活阶段 `[start, end]` | 优化前（线性叠加） | 优化后（Arena 复用偏移） |
| --- | :---: | :---: | :---: | :---: |
| `buf_sub` | 4,096 B | `[0, 1]` | `[0, 4096)` | **`[0, 4096)`** |
| `buf_exp` | 4,096 B | `[1, 2]` | `[4096, 8192)` | **`[4096, 8192)`** |
| `buf_norm` | 4,096 B | `[2, 3]` | `[8192, 12288)` | **`[0, 4096)`**（复用 `buf_sub`） |
| `buf_scale` | 4,096 B | `[3, 4]` | `[12288, 16384)` | **`[4096, 8192)`**（复用 `buf_exp`） |
| **汇总** | — | — | **16,384 B / 4 次 `malloc` / 90 条 RV32 指令** | **8,192 B（−50.0%）/ 0 次 `malloc` / 63 条 RV32 指令（−30.0%）** |

---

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

---

## 7. 优化六：面向 RVV 单位步长的循环交换（`CoralLoopInterchangePass.cpp`）

### 为什么对 RVV 至关重要？
如果一个 2D `linalg.generic` 按列遍历行主序数组（`affine_map<(d0, d1) -> (d1, d0)>`），最内层相邻迭代的地址跨步为整行字节数（如 `32 × 4 = 128 B`）。LLVM RVV 后端只能发射高代价的跨步向量加载 **`vlse32.v`**（甚至放弃向量化）。

[CoralLoopInterchangePass.cpp](../../examples/ch08/passes/CoralLoopInterchangePass.cpp) 给每个并行循环维度按“命中输出/输入最内维（stride=1）”打分（输出权重 +2、输入权重 +1），再调用 `linalg::interchangeGenericOp(rewriter, generic, perm)` 把最高分连续维度换到最内层。

### 优化前 / 后 RV32V 实测对照（`32×32×i32` 列主序加法，`-mattr=+m,+f,+zve32x,+zvl128b`）

| 指标 | 优化前（列主序跨步遍历） | 优化后（`interchange [1, 0]` 单位步长） | 实测收益 |
| --- | :---: | :---: | :---: |
| 跨步向量加载 `vlse32.v` | **2 条** | **0 条** | **−100%** |
| 连续单位步长加载 `vle32.v` | 0 条 | **2 条** | 全面切换为高效连续访存 |
| RV32V 总机器指令数 | 70 条 | **60 条** | **−14.3%** |

---

## 8. 优化七：零 `entry.c` 的 IR 级裸机入口包装与内联（`CoralKernelEntryPass.cpp`）

这是 [2.5 节](../ch02-scalar-single-core/05-runtime-wrapper-and-elf.md) 预告的**成熟裸机 NPU 编译器终极标准**——彻底淘汰临时 `entry.c` 和第二次 `clang` 进程调用！

[CoralKernelEntryPass.cpp](../../examples/ch08/passes/CoralKernelEntryPass.cpp) 直接在 MLIR `LLVM` Dialect 上完成全部入口包装：
1. 将原 Triton kernel（如 `@vec_add`）的 linkage 改为 `LLVM::Linkage::Internal` 并附带 `alwaysinline`；
2. 直接生成 `extern "C"` 的 `llvm.func @kernel_entry(!llvm.ptr %args)`：按 `task_abi.h` 偏移校验 `abi == 2 && size == 68` → GEP/Load 解包 `bindings[]`/`scalars[]` → `llvm.call` 内部 kernel → 发射 `llvm.fence seq_cst` 与 `store volatile i32 1, %done`；
3. 下游 `opt -O2/-Os` 将 `@vec_add` 完整内联进 `@kernel_entry`，消灭 `call`/`ret` 与 `sp` 栈帧压栈/恢复指令。

### 优化前 / 后 RV32 实测对照（`vec_add`，`-O2`）

| 指标 | 优化前（2.5 独立 `entry.o + kernel.o`） | 优化后（`CoralKernelEntryPass` 单模块内联） | 实测收益 |
| --- | :---: | :---: | :---: |
| 原始 `.text` 字节数（`llvm-size`） | `100 B + 44 B = 144 B` | **`100 B`** | **−30.6%** |
| RV32 机器指令数 | 37 条 | **26 条** | **−29.7%** |
| 跨函数 `call` 次数 | 1 次（含栈帧保存/恢复） | **0 次**（完全内联） | 零调用开销 |
| 外部 `clang` 进程数 | 2 次（`kernel.ll` + `entry.c`） | **1 次**（零临时 `entry.c`） | 编译延迟直降 |

---

## 9. 优化八：INT8 QDQ 量化融合进 Zvt 矩阵核（`CoralQdqFusionPass.cpp`）

PyTorch / ONNX 量化模型常以“反量化（`i8 → f32`）+ FP32 `matmul`”的形式进入编译器。如果不做融合，FP32 `matmul` 既无法调用 CoralNPU 的 Zvt INT8 硬件指令 `vtmms.tvv`，又会让输入 `A/B` 在 32 KiB DTCM 里膨胀 **4 倍**（`16×32×4 + 32×16×4 = 4,096 B`）。

[CoralQdqFusionPass.cpp](../../examples/ch08/passes/CoralQdqFusionPass.cpp) 通过 `FoldSymmetricQdqMatmul` 匹配对称反量化输入，直接重写为：
1. 硬件原生 INT8 × INT8 → INT32 `linalg.matmul`（`A/B` 仅占 `1,024 B`，**输入 DTCM −75.0%**，直接命中第 7.2 节 `coral.tile_mma`）；
2. 将两个输入缩放因子合并为 `combined_scale = scale_a * scale_b`，在输出 Epilogue `linalg.generic` 中一次性完成 `sitofp(acc_i32) * combined_scale + init_c`，还可继续与下游 `bias`/`relu`/`requant` 融合。

统一 Pass 注册头文件见 [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h)，可直接接入 `triton-opt` 暴露 `--coral-*` 全部 12 个命令行开关（本章 8 个单核主线 Pass + 第 9 章 4 个工业 NPU 扩展 Pass）。

---

## 10. 进阶生态接入：PyTorch `torch.compile` 后端原型与 `FileCheck` lit 回归

### A. `torch.compile(backend=make_coral_backend(policy))`（单核/多核完全解耦）
[examples/ch08/torch_coral_backend.py](../../examples/ch08/torch_coral_backend.py) 演示了如何把 PyTorch FX 图接入 CoralNPU，同时**完全解耦单核与多核**：
- 上层 PyTorch 模型与 `@triton.jit` 算子**一行都不改**；
- 仅切换 `CoralExecutionPolicy(num_cores=1, core_mask=1, tiered_dma=False)` 与 `CoralExecutionPolicy(num_cores=4, core_mask=15, tiered_dma=True)`，即可自动调整 Grid 切分粒度（保证多核下 `grid >= num_cores`）、切换张量存储区域（`sram` vs `dram`）并融合 QDQ Linear；
- 无 PyTorch 环境也可直接跑通内置自检（验证 1 核与 4 核 `max_diff == 0.0`）：

```bash
python3 -B docs/codex/triton-coral/examples/ch08/torch_coral_backend.py
```

### B. 真实 LLVM 24 `FileCheck` 回归集
[examples/lit/coral-optimizations.mlir](../../examples/lit/coral-optimizations.mlir) 用 `--split-input-file` 锁定了 Softmax 融合（`FUSE`）、Transpose 折叠（`FUSE`）和 Zvt `linalg.pack` 外提（`LICM`）的 `FileCheck` 断言，已集成到下方一键验证脚本中自动执行。

---

## 11. 在你的 `triton-coral` 仓库中挂接全部优化 Pass

当你在 `triton-coral` 中完成了第 5–7 章结构化/RVV/Zvt 主线后，可以按以下步骤把 `examples/ch08/passes/` 里的 8 个优化 Pass 与 `libdevice.py` 一次性并入工程：

1. **拷贝源码**：将 `examples/ch08/passes/*.{h,cpp}` 复制到 `third_party/coral/lib/TritonCoralToLLVM/`，把 `examples/ch08/libdevice.py`、`flaggems_adapter.py`、`torch_coral_backend.py` 复制到 `third_party/coral/backend/`，把 `examples/ch08/coral_libm.c` 与 `abi_v4_table.h` 复制到 `third_party/coral/backend/runtime/`。
2. **CMake 注册**：在 `third_party/coral/lib/TritonCoralToLLVM/CMakeLists.txt` 加入本章的 8 个 `.cpp` 文件（若同步接入第 9 章 4 个工业 Pass，则共 10 个 `.cpp` 文件），并确认链接 `MLIRTensorTilingInterfaceImpl`、`MLIRBufferizationAllExtensions`、`MLIRMathToLibm`、`MLIRAffineToStandard`。
3. **`triton_coral.cc` 暴露 Pass 开关**：依次注册 `add_qdq_fusion`、`add_elementwise_fusion`、`add_dtcm_tiling`、`add_zvt_packing`、`add_loop_interchange`、`add_static_memory_planner`、`add_software_pipelining`、`add_kernel_entry`，并在 `CoralBackend.get_module_map()` 返回 `{"triton.language.extra.libdevice": libdevice}`。
4. **链接 `libcoral_math.a`**：在 `compiler.py::make_elf()` 中用 `-ffunction-sections -fdata-sections -fno-builtin` 编译 `coral_libm.c`，并通过 `ld.lld --gc-sections` 静态裁剪未调用的数学函数，保证 ITCM 始终低于 8 KiB。

## 12. 一键编译验证与前后数据复现

在教程仓库根目录运行 [examples/ch08/check_optimizations.py](../../examples/ch08/check_optimizations.py)，它会一次性完成：
1. 用锁定 LLVM 24 `clang++ -std=c++20 -Wall -Wextra -Werror` 编译校验 `examples/ch08/passes/` 下全部 **10 个 C++ Pass 源文件（共 12 个 Pass，含本章 8 个 + 第 9 章 4 个）**；
2. 用 `mlir-opt` + `mlir-translate` + `opt` + `llc` + `llvm-size`（`riscv32`）逐一跑通上述 **8 组优化前/后实验与 `FileCheck` 回归**并断言全部收益成立：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch08/check_optimizations.py   --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install"
```

预期输出：

```text
PASS C++ passes (-Wall -Wextra -Werror): CoralAscendOptPasses.cpp, CoralDTCMTilingPass.cpp, CoralElementwiseFusion.cpp, CoralKernelEntryPass.cpp, CoralLoopInterchangePass.cpp, CoralLoopPtrCarryPass.cpp, CoralQdqFusionPass.cpp, CoralSoftwarePipeliningPass.cpp, CoralStaticMemoryPlanner.cpp, CoralZvtPackingPass.cpp
PASS Opt1 Fusion: allocs 3->1, DTCM 3072B->1024B, generics 3->1, RV32 insns 87->66
PASS Opt2 DTCM Tiling: working set 81920B->2048B (-97.5%), loops=3
PASS Opt3 Static Memory Reuse: DTCM 16384B->8192B (-50.0%), malloc calls 4->0, RV32 insns 90->63
PASS Opt4 Layout/Packing: transpose DTCM 8192B->4096B (allocs 2->1, RV32 insns 103->80), Zvt linalg.pack LICM hoisted (4x->1x)
PASS Opt5 Software Pipelining: steady-state starts with compute (fmul.s	fa5, fa0, fa5) before next prefetch (insns 10->16 incl. prologue/epilogue)
PASS Opt6 Loop Interchange: vlse32.v 2->0, vle32.v 0->2, RV32V insns 70->60
PASS Opt7 IR KernelEntry Inlining: .text 144B->100B, insns 37->26, calls 1->0
PASS Opt8 QDQ Fusion + FileCheck lit: input DTCM 4096B->1024B (-75.0%), FileCheck(FUSE + LICM)=PASS
```

> **挂接建议**：等你的主线后端跑通第 5 章（[5.6 节](../ch05-structured-tts/06-converge-structured.md)）与第 7 章（[7.2 节](../ch07-matrix-zvt/02-tile-representation.md)）后，即可按需把 `examples/ch08/passes/` 中的全部 10 个 C++ Pass 源文件（共 12 个 Pass，含 `CoralOptPasses.h`）直接并入 `third_party/coral/lib/TritonCoralToLLVM/`，后续进入片外分层存储与物理多核阶段时，可结合 [12.2 节](../ch12-multicore-memory/02-profiling-baseline.md) 的设备 `mcycle`/`minstret` 计数器做硬件周期级对照。

下一章作为**官方单核 CoralNPU 的生产级优化收官章**，横向对标 FlagTree（SpacemiT）与 Triton-Ascend，以全量无删减代码补齐中端避坑、RVV 向量累加/LMUL（−80.8%）、Zvt `mmt4d`、DTCM 压峰与静态 Roofline 代价模型：**[第 9 章：工业 NPU 编译器实战模式与 RVV / Zvt 深度优化](../ch09-industrial-opt-patterns/README.md)**。
