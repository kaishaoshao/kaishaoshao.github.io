# 0.3 节：结构化编译：TTS、SCF、Tensor/Linalg 与 Bufferization

> **适用章节**：第 5 章（结构化编译：TTS / triton-shared / Linalg / Bufferization）以及后续向量化/矩阵化的通用主线。

在第 2–3 章中，标量和一维规则 Block 可以直接从 `tt` 降到 `scf`/`llvm`。但一旦遇到**二维跨步访存（`stride_x != N`）、列广播、静态转置、动态循环携带指针步进**，手写单算子 Pattern 就会组合爆炸。第 5 章引入了一套标准的 MLIR 结构化降级流水线：

```text
TTIR (tt.*)
  ──▶ TTS 指针分析 (tts.get_structured_state：分离基址 / 偏移 / 步长 / 有效边界)
  ──▶ Tensor + Linalg + SCF (值语义计算、循环 iter_args、索引映射表达广播与转置)
  ──▶ One-Shot Bufferization (tensor → memref，决定原地复用或分配 scratch)
  ──▶ MemRef 资源/容量检查 (核对 DTCM 预算，禁止隐式 malloc/memrefCopy)
  ──▶ Linalg→Loops → SCF→CF → ExpandStridedMetadata → Affine→Standard → LLVM (index=32)
```

## 1. `tts`（TritonStructured）在流水线中解决什么问题

在 TTIR 中，二维指针往往是一长串 `tt.splat`、`tt.expand_dims`、`tt.broadcast`、`arith.muli`、`tt.addptr` 拼出来的张量指针（`tensor<MxNx!tt.ptr<i32>>`）。直接把它降成逐元素 GEP 会丢掉“这是一块连续/规则跨步矩形”的高层信息，后续既无法做 Linalg 融合，也无法推导出连续 DMA 段。

从 **Triton Ascend** 移植的最小 `tts` 方言（`mlir::tts`）充当**指针分析与结构化重写之间的桥梁**：
- 通过 `tts.get_structured_state` 把一个指针张量拆解为结构化元信息：**基址指针、各维起始 offset、各维 stride、各维有效尺寸（由 mask 推导）**。
- 在循环中（如 `scf.for` 累加 K 维或行维），offset 作为 `iter_args` 在迭代间显式传递，避免在循环体内反复从头推导基址。

## 2. `scf.for` 与 `scf.if` 的值语义状态传递

在结构化 IR 中，循环与分支均采用**值语义（无隐式可变局部寄存器）**：

```mlir
%final_offset, %final_sum = scf.for %iv = %c0 to %rounds step %c1
    iter_args(%off = %init_off, %acc = %c0_i32) -> (index, i32) {
  %val = memref.load %input[%off] : memref<?xi32>
  %next_off = arith.addi %off, %row_stride : index
  %next_acc = arith.addi %acc, %val : i32
  scf.yield %next_off, %next_acc : index, i32
}
```

- **零迭代边界天然安全**：当 `%rounds == 0` 时，循环体不执行，结果直接返回 `iter_args` 的初值（`%init_off, %c0_i32`）。
- **条件访存保护**：用 `scf.if %valid -> i32 { ... scf.yield %loaded } else { scf.yield %other }` 可以保证假分支绝不执行 `load`，也不会被错误提升为先读再 `select`。

## 3. 用 `linalg.generic` 表达广播、逐元素与转置

`linalg.generic` 把**计算公式**与**数据索引映射**彻底解耦，是第 5 章的核心表达形式：

```mlir
#map_2d   = affine_map<(d0, d1) -> (d0, d1)>
#map_col  = affine_map<(d0, d1) -> (d1)>       // 忽略 d0：把 1D 偏置沿行广播到每一行
#map_tr   = affine_map<(d0, d1) -> (d1, d0)>   // 交换 d0/d1：零拷贝表达二维转置

%out = linalg.generic {
  indexing_maps = [#map_2d, #map_col, #map_2d],
  iterator_types = ["parallel", "parallel"]
} ins(%x, %bias : tensor<?x?xi32>, tensor<?xi32>)
  outs(%init : tensor<?x?xi32>) {
^bb0(%a: i32, %b: i32, %unused: i32):
  %s = arith.addi %a, %b : i32
  linalg.yield %s : i32
} -> tensor<?x?xi32>
```

阅读 `linalg.generic` 只需抓三点：
1. **`indexing_maps`**：每个输入/输出一个 `affine_map`，把迭代空间坐标 `(d0, d1, ...)` 映射到对应张量的下标。
2. **`iterator_types`**：`"parallel"` 表示各迭代间独立（可任意重排、向量化或切分），`"reduction"` 表示存在跨迭代归约依赖。
3. **`ins` / `outs`**：`tensor` 阶段 `outs` 提供输出形状与初值（归约时用作累加初值）；到 `memref` 阶段 `outs` 成为目标写入缓冲区。

## 4. One-Shot Bufferization 与 DTCM 容量审查

`tensor` 是不可变的值（方便做融合、广播与转置分析），而硬件执行需要操作可读写的内存缓冲区 `memref`。**One-Shot Bufferization** 负责一次性完成整份函数的 `tensor → memref` 转换：

- **原地复用（In-place）**：如果 `outs` 对应的 `memref` 可写且旧值不再被后续读取，Bufferize 会直接复用该缓冲区，**不产生额外分配**。
- **拷贝与临时分配（`memref.alloc` / `memref.copy`）**：当存在读写别名冲突，或转置后要求连续布局时，Bufferize 会插入 `memref.alloc` 和 `memref.copy`。
- **裸机 NPU 铁律**：Coral 设备没有宿主 `malloc` 和 libc `memrefCopy`！因此在 Bufferize 之后必须检查所有 `memref.alloc` / `memref.copy`，将静态临时区映射到 DTCM scratch 预算内，超预算时在编译期直接拒绝（`NC_DTCM_CAPACITY`）。

## 5. MemRef 描述符与 RV32 的 `index-bitwidth=32`

当 `memref` 降到 LLVM 方言时，一个 $R$ 维 `memref` 会展开成一个结构体（或展开为多个函数参数）：

```text
{ allocated_ptr, aligned_ptr, offset, size_0, ..., size_{R-1}, stride_0, ..., stride_{R-1} }
```

例如 2D `memref<?x?xi32, strided<[?, 1], offset: ?>>` 展开为 7 个标量参数：`ptr, ptr, i32, i32, i32, i32, i32`；1D `memref<?xi32>` 展开为 5 个参数。

**关键细节**：MLIR 的 `index` 类型默认在 LLVM 转换中会降成 **`i64`**！在 RV32 目标上这会导致：
- 64 位地址/步长运算生成大量低效的双寄存器指令；
- 与 C 端 32 位 `entry.c`（`uint32_t` 参数）发生 ABI 错位！

因此第 5 章所有涉及 `index` 的标准转换 Pass 都必须显式传入 **`index-bitwidth=32`**（`--finalize-memref-to-llvm='index-bitwidth=32'`、`--convert-arith-to-llvm='index-bitwidth=32'`、`--convert-func-to-llvm='index-bitwidth=32'`、`--convert-cf-to-llvm='index-bitwidth=32'`）。

延伸阅读：[MLIR Linalg 方言](https://mlir.llvm.org/docs/Dialects/Linalg/) · [MLIR One-Shot Bufferization](https://mlir.llvm.org/docs/Bufferization/)。

下一步学习 [0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](04-riscv-rv32-abi-elf.md)。

---

## 导航

- 上一节：[0.2 节：MLIR 核心概念、TableGen 与 Triton 插件机制](02-mlir-tablegen-and-passes.md)
- 下一节：[0.4 节：RISC-V RV32 架构、裸机 ABI、链接脚本与 ELF 装载](04-riscv-rv32-abi-elf.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
