# 第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）（阶段 S4）

实现完整 6-Op `tts`（`TritonStructured` / 对标 `triton-shared`）结构化方言、`PtrAnalysis`/`MaskAnalysis` 指针与掩码分析、`StructuredToMemref` 降级与 Tensor/Linalg → Bufferization → LLVM 结构化编译主线。

> **可运行性**：`examples/ch05/` 的 7 项宿主用例与 RV32 回读可直接运行；G4 的正式验收需要适配器与 Coral 设备/RTL。
>
> **本章定位**：正式结构化编译主线设计 + 独立参考实验：`examples/ch05/` 包含结构化 MLIR 管道、C++ 构造片段和 Coral 单核 RTL 二维回读测试。

## 初学者导读：`tts` 方言到底是干什么用的？

一句话总结：**`tts`（`TritonStructured`）方言是把 Triton 里“一团散装的指针张量”翻译成 MLIR 标准 `memref` / `linalg` 的“中间翻译官”。**

### 1. 没有 `tts` 会遇到什么问题？

第 3 章处理的是一维连续 `vector_add`（`X + offs`），但真实二维 Triton 算子（Matmul、广播、跨步切片、循环步进 `ptrs += stride`）生成的 TTIR 长这样：

```mlir
// 每个元素都是一个独立的 !tt.ptr<f32>
%ptrs = base + row[:, None] * stride_m + col[None, :] * stride_n
%mask = (row[:, None] < M) & (col[None, :] < N)
%x    = tt.load %ptrs, %mask, %other : tensor<16x32x!tt.ptr<f32>>
```

这种表示对 **GPU 逐线程算地址**很自然，但 MLIR 标准栈（`linalg` / `memref` / `vector` / `Zvt`）**不认识 `tensor<16x32x!tt.ptr<f32>>`**，它们只认识“基址 + shape + offset + stride”的矩形视图（`memref.subview`）。如果不先还原出矩形结构，后端只能退化成逐元素算地址 + 逐元素标量 `load`，后续的 RVV 连续加载（`vle32.v`）和 Zvt 矩阵 tile（`16×16`）都无从下手。

### 2. 6 个 `tts` Op 各自扮演什么角色？

| Op | 作用 |
| --- | --- |
| `tts.make_tptr` | **还原矩形结构**：把 `base + row*stride_m + col*stride_n` 合并为带 `base / offsets / sizes / strides / order` 的结构化张量指针 |
| `tts.load` | 按结构化矩形视图读取（把 `mask` 里的连续边界折算成有效矩形尺寸，保留 `other` 填充） |
| `tts.store` | 按结构化矩形视图写回（只写有效矩形，保护越界 padding） |
| `tts.get_structured_state` | 当指针在 `scf.for` 中跨迭代步进（如 Matmul 沿 K 维 `a_ptrs += BK`）时，把结构化状态通过 `iter_args` 传下去 |
| `tts.gather` / `tts.scatter` | 非规则等步长访存（查表、间接索引、带空洞 mask）时的显式兜底通道 |

### 3. 它在编译流水线里站哪一格？

```text
TTIR (tt.make_range / tt.splat / tt.addptr / tt.load / tt.store)
   │   [5.1–5.3 PtrAnalysis + MaskAnalysis + 循环状态分析]
   ▼
TTS 方言 (tts.make_tptr / tts.load / tts.store / tts.get_structured_state / gather / scatter)
   │   [5.4 StructuredToMemref]
   ▼
标准 MLIR: memref.subview + tensor/linalg (linalg.generic / linalg.reduce / linalg.matmul)
   │   [5.5 One-Shot Bufferize]
   ▼
Bufferized Linalg (全部变成 memref 视图)
   │
   ├── 第 6 章：向量化 → MLIR Vector → RVV 1.0 (vle32.v / vredsum.vs / vfadd.vv)
   ├── 第 7 章：匹配矩阵块 → coral.tile_mma → Zvt (16×16×4)
   └── 兜底：ConvertLinalgToLoops → 标量 RV32 循环
```

**为什么要多一层 `tts`，而不是从 TTIR 一步降到 `memref`？** ① **职责解耦**：排查 IR 时一眼就能区分是“指针/mask 没分析出来”还是“lowering 写错了”；② **铺平第 6–9 章的路**：把矩形基址、stride 和有效区显式化后，RVV 连续访存、循环交换（`vlse32.v → vle32.v`）、Zvt `16×16` 矩阵 tile 和 DTCM 24 KiB 预算检查才有抓手；③ **安全兜底**：规则矩形走 `make_tptr`/`load`/`store`，不规则访存走 `gather`/`scatter`，不会卡死整个前端。

## 两个方言的接入点

| 步骤 | 写在哪 | 通过后看到什么 |
| --- | --- | --- |
| 5.2 表达内存视图 | `third_party/coral/lib/Analysis/PtrAnalysis.cpp` 与 `third_party/coral/lib/Conversion/StructuredToMemref/`。已具备基地址、尺寸和 stride 的输入可以直接构造 `memref.subview`。 | 有效矩形和父缓冲区的行步长都有显式表示。 |
| 5.4 生成结构化运算 | 5.2–5.4 的 TTIR 匹配文件，在 Python 后端的 `make_structured()` 调用该 pass 并保存中间 IR。 | `linalg.generic` 用 indexing map 表达逐元素运算与广播。 |
| 5.5 为 tensor 确定缓冲 | `make_bufferized()` 调用 One-Shot Bufferize。 | Tensor 形式的 Linalg 改为 MemRef 形式的 Linalg，现有 buffer view 保留布局。 |
| 5.6 导出 RV32 | `make_llir()` 调用 SDK 已注册的标准 pass 和翻译工具。 | Linalg 展开成循环，MemRef 地址及描述符转换成 RV32 LLVM IR。公开 kernel 入口继续使用 Coral ABI。 |

前四章的标量与一维 Block 继续由已有 pass 支持。第 5 章先选一个二维算例，跑通并核对上述四个输出后再增加模式。Linalg 和 MemRef 使用锁定 LLVM SDK 已提供的 MLIR 方言。 [Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/) · [MemRef](https://mlir.llvm.org/docs/Dialects/MemRef/)

## 与第 6、7 章的先后关系

先完成本章的窄路径。用同一个 Triton 输入核对 Linalg 的运算语义、MemRef 的地址范围和 RV32 回读。第 6 章在布局与掩码已经显式化之后接向量转换。第 7 章在通用循环展开之前选择矩阵设备调用，并复用第 5 章的 MemRef/ABI 桥接。第 6、7 章的 RVV 指令检查与 Zvt 微内核自检可以提前单独跑。

> **动手边界（初学者必看）**：
> - **正式主线代码（全部已合入 `third_party/coral/`）**：6-Op `tts` 方言、`PtrAnalysis`、`TritonToStructuredPass`、`StructuredToMemref` 与 `StandardPipeline`（详见 **[examples/ch05/README.md](../../examples/ch05/README.md)**）；
> - **已从正文剥离/折叠的旧原型**：`strided_lowering.py`、`loop_lowering.py`、`transpose_lowering.py`、`structured.py`、`strided_entry.c` 等早期 Python 模板替换脚本仅保留在 `examples/ch05/` 供归档对照，**不参与正式 `triton-coral` 编译**。

## 当前真实串联流水线与自动分派原理（`coral-tutorial-v1 @ 579f898286`）

> 第 5 章是第 6 章（RVV 自动向量化）和第 7 章（Zvt 矩阵串联）的**共同地基**。当前后端默认启用 **`CORAL_PIPELINE=auto`**，先由零开销 C++ 预检函数 **`coral.can_run_structured(mod)`** 决定是否进入 `structured` 管线：

```mermaid
flowchart TD
    A["TTIR"] --> B{"coral.can_run_structured()"}
    B -->|True: 1D 仿射核 (含 31 math.* / RemFOp)| C["TritonToStructuredPass + StructuredToMemrefPass"]
    C --> D["Canonicalize/CSE + CoralOpt (QDQ/Fuse/Tiling/ZvtPack/Interchange)"]
    D --> E["CoralMidEndSliceFusionPass (零 copy 融合, linalg.generic 4 -> 1)"]
    E --> F["OneShotBufferize"]
    F --> G{"CORAL_ENABLE_ZVT=1?"}
    G -->|是| H["LinalgToCoralTile -> CoralTileToDeviceCall (第 7 章)"]
    G -->|否| I["StaticMemoryPlanner + SoftwarePipelining"]
    H --> I
    I --> J["addCoralStandardLLVM (LowerMemRefCopyToLoops + 32-bit index)"]
    J --> K["CoralBarePtrWrapperPass -> clang/ld.lld (第 6 章 RVV 自动向量化)"]

    B -->|False: reduce / scf.for / tl.dot / extern| L["零噪音自动回退 direct 路径"]
```

### 为什么 `structured` 是 RVV 自动向量化的前提？
- **`CoralMidEndSliceFusionPass` + `LowerMemRefCopyToLoopsPass`**：消除中间 `alloca` / `malloc` / `memref.copy`，直接以 buffer 语义把融合后的 `linalg.generic` 写回目标缓冲；
- LLVM `LoopVectorize` 因此能直接发射 **`vsetvli` / `vle32.v` / `vfadd.vv` / `vse32.v`**（见第 6 章反汇编对照表）。

### 最新实测成绩单（默认 `CORAL_PIPELINE=auto`，`coral-rvv-sim` RTL）

| 测试项 | `direct` / 标量 | 默认 `auto`（自动 `structured`） | 加速比 / 精度 |
| :--- | :---: | :---: | :---: |
| **官方 `01-vector-add` (`N=37`)** | 标量 `1,868c` / `direct` `439c` | **`199c` / `119i`** | **`9.39×`** vs 标量 / **`2.21×`** vs `direct` |
| **`FlagGems relu` (`N=32`)** | `direct` `478c` / `315i` | **`180c` / `99i`** | **`2.66×`**, `err=9.54e-08` |
| **`vec_add_s` (`N=100, BLOCK=128`)** | `direct` `819c` / `587i` | **`365c` / `215i`** | **`2.24×`**, `err=0.0e+00` |
| **`fused_chain_s` (`N=100`, 4-op 链)** | `direct` `1,476c` / `852i` | **`618c` / `294i`** | **`2.39×`**, `linalg.generic 4→1` |

> **边界说明（如实区分）**：`coral.can_run_structured()` 目前仅放行**可结构化的 1D 仿射核**（含 31 个 `math.*`、`RemFOp`、移位与无符号除余）；包含 `tt.reduce`、`scf.for`、`tt.dot` 或 `extern_elementwise` 的核会无噪自动回退到 `direct` 路径，因此功能 100% 不丢失。

## 本章小节目录

- [5.1 节：实现完整 6-Op tts 结构化方言（对标 triton-shared）](01-tts-subset.md) `[已验证]`：完整定义并注册 `tts.make_tptr` / `load` / `store` / `get_structured_state` / `gather` / `scatter`。
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](02-stride-layout.md) `[已验证]`：聚焦 C++ `PtrAnalysis.{h,cpp}` 与 `StructuredBuilders.cpp`（已折叠旧 `strided_lowering.py` 原型）。
- [5.3 节：让循环状态与运行时分支保持源语义](03-loop-dynamic-branch.md) `[部分已验证]`：聚焦 `scf.for`/`iter_args` 与 `ResolveStructuredState.cpp`（已折叠旧 `loop_lowering.py` 原型）。
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md) `[已验证]`：聚焦 `linalg.generic` 索引映射与 `StaticTransposeLowering.cpp`（已折叠旧 `transpose_lowering.py` 原型）。
- [5.5 节：完成 Bufferization、资源检查及 LLVM 降低](05-bufferization-llvm.md) `[已验证]`：聚焦 `StructuredToMemref.{h,cpp}`、`StandardPipeline.cpp` 与 `CoralBarePtrWrapperPass`（已折叠旧 `strided_entry.c` 原型）。
- [5.6 节：接通结构化编译与 core0 验收](06-converge-structured.md) `[已验证]`：聚焦真实 `CORAL_PIPELINE=auto` / `structured` 主线（`2.14×–2.39×` Live RTL）与 `TritonToStructured.h`。

## 导航

- 上一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回：[全书总目录](../../README.md)
