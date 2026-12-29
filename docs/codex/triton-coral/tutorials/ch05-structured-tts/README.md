# 第 5 章：结构化编译（TTS / triton-shared / Linalg / Bufferization）（阶段 S4）

实现完整 6-Op `tts`（`TritonStructured`，对标 `triton-shared`）结构化方言、`PtrAnalysis`/`MaskAnalysis` 指针与掩码分析、`TritonToStructuredPass`、`StructuredToMemref` 与 `StandardPipeline`，为第 6 章（RVV 自动向量化）和第 7 章（Zvt 矩阵串联）提供共同中端地基。

> **状态**：`[已验证]`（`compiler-1 @ 579f898286` 默认 `CORAL_PIPELINE=auto` Live RTL：`vec_add_s` **`2.14×–2.24×`**、`fused_chain_s` **`2.39×`**、`01-vector-add N=37` **`199c`**）。
>
> **整理说明**：原 5.5 + 5.6 已合并为统一的 **[5.5 节：Bufferization、LLVM 降低与结构化主线收口](05-bufferization-llvm.md)**；早期 Python 模板匹配原型（`strided_lowering.py` / `loop_lowering.py` / `transpose_lowering.py` / `structured.py` / `strided_entry.c`）已全部从正文剥离/折叠，仅归档在 [examples/ch05/README.md](../../examples/ch05/README.md)。

## 一、正式 C++ 代码地图（直接对照 `triton-coral/third_party/coral/`）

本章共 **13 个正式源文件**（全部通过 LLVM 24 `-Wall -Wextra -Werror` 编译校验，并已合入 `compiler-1` 主线）：

```text
third_party/coral/
├── include/
│   ├── Dialect/TritonStructured/
│   │   ├── TritonStructured.td         # [5.1] 6-Op tts 方言 TableGen（无 IR/ 子目录）
│   │   └── TritonStructured.h          # [5.1] 方言与 6 个 Op 声明头文件
│   ├── Analysis/
│   │   └── PtrAnalysis.h               # [5.2] PtrState / MaskState 仿射分析头文件
│   ├── Conversion/TritonToStructured/
│   │   └── TritonToStructured.h        # [5.5] createTritonToStructuredPass / canRunStructuredPipeline / BarePtrWrapper
│   └── Conversion/StructuredToMemref/
│       └── StructuredToMemref.h        # [5.5] createStructuredToMemrefPass 声明
└── lib/
    ├── Dialect/TritonStructured/       # CMake: TritonCoralStructuredDialect
    │   └── TritonStructured.cpp        # [5.1] 方言初始化 + 6 个 Op Verifier
    ├── Analysis/                       # CMake: TritonCoralAnalysis
    │   └── PtrAnalysis.cpp             # [5.2] 逆向追踪 tt.addptr/splat/broadcast/mask
    ├── Conversion/TritonToStructured/  # CMake: TritonCoralTritonToStructured
    │   ├── TritonToStructuredPass.cpp  # [5.5] 通用 TTIR -> tts + linalg.generic
    │   └── ResolveStructuredState.cpp  # [5.3] 消解 scf.for 循环携带 tts.get_structured_state
    └── Conversion/StructuredToMemref/  # CMake: TritonCoralStructuredToMemref
        ├── StructuredBuilders.cpp      # [5.2] memref.subview 动态步长视图构造器
        ├── StaticTransposeLowering.cpp # [5.4] 静态 2D 转置 -> linalg.transpose
        ├── StructuredToMemref.cpp      # [5.5] 消除全部 6 个 tts Op -> memref/linalg/scf
        └── StandardPipeline.cpp        # [5.5] SliceFusion + OneShotBufferize + LowerMemRefCopyToLoops
```

> 逐文件对照与归档原型说明见 **[examples/ch05/README.md](../../examples/ch05/README.md)**。

## 二、流水线执行顺序（`CORAL_PIPELINE=auto`）

```mermaid
flowchart TD
    A["TTIR"] --> B{"coral.can_run_structured()"}
    B -->|True: 1D 仿射核 (含 31 math.* / RemFOp)| C["TritonToStructuredPass (TTIR -> tts + linalg)"]
    C --> D["StructuredToMemrefPass (消除全部 6 个 tts Op)"]
    D --> E["Canonicalize/CSE + CoralOpt (Fuse/Tiling/ZvtPack/Interchange)"]
    E --> F["CoralMidEndSliceFusionPass (linalg.generic 4 -> 1)"]
    F --> G["OneShotBufferize"]
    G --> H{"CORAL_ENABLE_ZVT=1?"}
    H -->|是| I["LinalgToCoralTile -> CoralTileToDeviceCall (Ch07)"]
    H -->|否| J["StaticMemoryPlanner + SoftwarePipelining (Ch08.5)"]
    I --> J
    J --> K["LowerMemRefCopyToLoops + 32-bit index -> LLVM"]
    K --> L["CoralBarePtrWrapperPass -> clang/ld.lld (Ch06 RVV 自动向量化)"]

    B -->|False: reduce / scf.for / tl.dot / extern| M["零噪音自动回退 direct 路径"]
```

核心调用链（`backend/compiler.py` → `triton_coral.cc`）：

```python
# 1. 零开销预检：只放行结构化 1D 仿射核，其余无噪回退 direct
if pipeline == "auto":
    use_structured = coral.can_run_structured(mod)

# 2. 进入 C++ 标准结构化管线（对应 StandardPipeline.cpp + TritonToStructuredPass.cpp）
if use_structured:
    coral.add_coral_structured_pipeline(pm, enable_zvt=enable_zvt)
```

### 为什么需要 `tts` + `SliceFusion`？
- **没有 `tts`**：TTIR 里是“一团散装指针张量”，LLVM 看不出连续块和行步长，只能生成逐元素标量访存。
- **有 `tts` + `CoralMidEndSliceFusionPass` + `LowerMemRefCopyToLoopsPass`**：消除中间 `alloca`/`malloc`/`memref.copy`，直接以 buffer 语义把融合后的 `linalg.generic` 写回目标缓冲，LLVM 24 `LoopVectorize` 就能稳定发射 **`vsetvli` / `vle32.v` / `vfadd.vv` / `vse32.v`**。

## 三、最新实测成绩单（`compiler-1 @ 579f898286`，`coral-rvv-sim` RTL）

| 测试项 | `direct` / 标量 | 默认 `auto`（自动 `structured`） | 加速比 / 精度 |
| :--- | :---: | :---: | :---: |
| **官方 `01-vector-add` (`N=37`)** | 标量 `1,868c` / `direct` `439c` | **`199c` / `119i`** | **`9.39×`** vs 标量 / **`2.21×`** vs `direct` |
| **`FlagGems relu` (`N=32`)** | `direct` `478c` / `315i` | **`180c` / `99i`** | **`2.66×`**, `err=9.54e-08` |
| **`vec_add_s` (`N=37, BLOCK=64`)** | `direct` `448c` / `315i` | **`209c` / `119i`** | **`2.14×`**, `err=0.0e+00` |
| **`vec_add_s` (`N=100, BLOCK=128`)** | `direct` `819c` / `587i` | **`365c` / `215i`** | **`2.24×`**, `err=0.0e+00` |
| **`fused_chain_s` (`N=100`, 4-op 链)** | `direct` `1,476c` / `852i` | **`618c` / `294i`** | **`2.39×`**, `linalg.generic 4→1` |

一键验证命令：

```bash
# 本地 LLVM 24 零警告编译校验（TableGen + 5 个核心 C++ 文件）
python3 -B docs/codex/triton-coral/examples/ch05/check_tts_dialect.py \
  --sdk "${{CORAL_WORKSPACE:-$HOME/work/coral}}/coralnpu-compiler/out/llvm-zvt/install"

# 远端/验证机 Live coral-rvv-sim RTL 对比实测
.venv/bin/python3 -B third_party/coral/unittest/L08/test_structured_pipeline_rtl.py
.venv/bin/python3 -B third_party/coral/unittest/L08/test_coral_opt_and_dialects_e2e.py
```

## 四、本章小节目录

- [5.1 节：实现完整 6-Op tts 结构化方言（对标 triton-shared）](01-tts-subset.md) `[已验证]`：定义并注册 `tts.make_tptr` / `load` / `store` / `get_structured_state` / `gather` / `scatter`。
- [5.2 节：分析二维指针的基址、偏移、步长和有效范围](02-stride-layout.md) `[已验证]`：`PtrAnalysis.{h,cpp}` 与 `StructuredBuilders.cpp`（已折叠旧 `strided_lowering.py`）。
- [5.3 节：让循环状态与运行时分支保持源语义](03-loop-dynamic-branch.md) `[部分已验证]`：`scf.for`/`iter_args` 与 `ResolveStructuredState.cpp`（已折叠旧 `loop_lowering.py`）。
- [5.4 节：把二维计算和转置表示为 Tensor/Linalg 操作](04-linalg-tensor.md) `[已验证]`：`linalg.generic` 索引映射与 `StaticTransposeLowering.cpp`（已折叠旧 `transpose_lowering.py`）。
- [5.5 节：Bufferization、LLVM 降低与结构化主线收口](05-bufferization-llvm.md) `[已验证]`：`StructuredToMemref.{h,cpp}`、`StandardPipeline.cpp`、`TritonToStructured.h`、`CORAL_PIPELINE=auto` 与 Live RTL 验收（合并原 5.5 + 5.6）。

## 导航

- 上一章：[第 4 章：JIT 运行时与动态特化](../ch04-jit-runtime/README.md)
- 下一章：[第 6 章：向量归约、前缀扫描与 RVV 指令生成](../ch06-vector-rvv/README.md)
- 返回：[全书总目录](../../README.md)
