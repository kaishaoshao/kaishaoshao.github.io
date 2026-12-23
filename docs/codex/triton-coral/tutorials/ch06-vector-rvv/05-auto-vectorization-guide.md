# 6.5 节：自动向量化完全指南（三条路径、目录分层与 `vfmacc.vf` 实战）

## 1. 为什么单有 `RVVVectorizePipeline` 还不够？

读完 6.1–6.4 节后，初学者最常遇到两个困惑：

1. **“我把 `02-softmax` / `05-layernorm` 用标量循环编出来，反汇编里竟然也有 `vfredmax.vs` / `vfsub.vv`！到底是谁生成的？”**
2. **“为什么 `03-matmul` 和 `07-asin` 里也搜到了 `vle32.v` / `vse32.v`，性能却还是很慢？”**

答案是：在 `triton-coral` 里，**生成 RVV 1.0 指令共有三条完全不同的路径**，它们的可控性、触发条件和代码体积代价各不相同。

---

## 2. 生成 RVV 指令的三条路径对比

| 路径 | 机制与关键文件 | 触发条件 | 确定性 | ITCM 体积代价 | 当前在 `compiler-1` 上的实测例子 |
| --- | --- | --- | --- | --- | --- |
| **路径 A：前端显式向量降级** | `lib/Transforms/Vectorize/BlockRvvLowering.cpp` 直接把 1D `tensor<BLOCK×T>` 降为 `scf.for(step=4)` + `vector<4×T>` + `LLVM::MaskedLoadOp/StoreOp` | `CORAL_ENABLE_RVV=1`，直通单块连续 1D 算子 | **高**（不受 `-O2/-Oz` 影响） | 小（`256 B–512 B`） | `01-vector-add`（`vfadd.vv`, `439` cycles）、`04-dropout`（`vle8.v`/`vle32.v`） |
| **路径 B：中端结构化 Vector 管线** | `RVVVectorizePipeline.cpp` + `CoralReduceToRvvPass.cpp`（`Linalg → MLIR Vector → RV32V`） | 接入 `TTIR → tts → Linalg` 中端链后 | **高**（可精确控制 `LMUL`、`tu` 尾保留） | 可控 | 6.1–6.2 节已完成独立 `-Werror` 与 `llc` 验收，待与主线串联 |
| **路径 C：后端 LLVM `LoopVectorize`** | `BlockLowering.cpp` 发标量 `scf.for`，由 `clang -march=rv32imf_zve32f_zvl128b -O2` 自动向量化 | **仅 `-O2`**，且无指针别名、无 64-bit 复杂运算、无外部函数调用 | **低**（易静默退回标量） | **大**（常引发 `8 KiB ITCM` 溢出） | `02-fused-softmax`（`vfredmax.vs`/`vfredosum.vs`/`vfsub.vv`）、`05-layer-norm`（`vfredosum.vs`/`vfmul.vv`） |

> **关键警示**：`03-matmul`（加 `-Oz` 省 ITCM）与 `07-asin`（调用标量 `asinf`）在反汇编里同样会出现 `vle32.v` / `vse32.v`，**那只是 LLVM 把数组拷贝/清零向量化了，核心计算仍然是标量 `fmul.s` / `fadd.s`！**

---

## 3. 官方算子真实反汇编画像与判定标准

在 `compiler-1`（锁定 LLVM 24 + `coral-rvv-sim`，VLEN=128 / `Zve32f`）上的真实反汇编统计：

| 官方算子 | 优化级别 | `.text / .bss` | 命中的关键指令 | 核心计算是否真向量化？ |
| --- | --- | ---: | --- | --- |
| `01-vector-add` | `-O2` | `256 B / 0 B` | **`vfadd.vv`**, `vle32.v`, `vse32.v`, `vsetivli` | **是**（路径 A，**4.26×–5.82×** 加速） |
| `02-fused-softmax` | `-O2` | `4864 B / 0 B` | **`vfredmax.vs`, `vfredosum.vs`, `vfsub.vv`, `vfdiv.vv`, `vmerge.vvm`** + `f*.s` | **部分是**（路径 C；`expf` 为标量） |
| `03-matmul`（改前） | `-Oz` | `5888 B / 9096 B` | `vle32.v`, `vle8.v`, `vse32.v` + **`fadd.s`, `fmul.s`** | **否**（`-Oz` 关闭了 LoopVectorize） |
| **`03-matmul`（显式 `vfmacc.vf`）** | **`-Oz`** | **`5888 B / 9096 B`** | **`vfmacc.vf`**, `vle32.v`, `vse32.v`, `vsetivli` | **是**（显式外积累加，`114051 → 66522` cycles，**1.71×**） |
| `04-dropout` | `-O2` | `512 B / 0 B` | `vle32.v`, `vle8.v`, `vse32.v`, `vsetivli` | **是**（路径 A） |
| `04-seeded-dropout` | `-O2` | `1024 B / 0 B` | `fdiv.s`, `fmul.s` | **否**（被 64-bit `tt.mulhiui` 阻断） |
| `05-layer-norm` | `-O2` | `4096 B / 0 B` | **`vfredosum.vs`, `vfadd.vv`, `vfmul.vv`, `vfsub.vv`** + `fadd/fdiv.s` | **部分是**（路径 C） |
| `07-asin` | `-O2` | `4096 B / 0 B` | `vle32.v`, `vse32.v` + **`fadd/fdiv/fmul.s`** | **否**（外部标量调用 `asinf` 阻断） |

**RVV 验收铁律**：不要只 `grep vsetvli` 或 `grep vle32.v`；必须**同时检查向量计算指令**（`vfadd.vv` / `vfmul.vv` / `vfmacc.vf` / `vfmacc.vv` / `vfred*.vs` / `vmax.vv`）。

---

## 4. 实战案例：在 `-Oz` 下为 `03-matmul` 确定性生成 `vfmacc.vf`

`-O2` 下 `03-matmul` 超出 CoralNPU 8 KiB ITCM `512 B`；切到 `-Oz -fno-unroll-loops` 后代码压回 **`5888 B`**，但 LLVM 自动向量化随之失效（`114,051` cycles）。

解法是在 `lib/Transforms/Tile/Block2DDotLowering.cpp` 的 `tt.dot` 降级里，直接发出 **`vector<4xf32>` 外积累加（零横向归约、零 shuffle）**：

```cpp
// M×K × K×N（B、C 行连续且 N % 4 == 0）：
// 标量 a[m,k] 广播到 vector<4xf32>，与 B[k, n..n+3] 做 LLVM::FMAOp -> vfmacc.vf
Value poison = LLVM::PoisonOp::create(b, loc, vecF32);
Value aIns = LLVM::InsertElementOp::create(b, loc, poison, av, c0);
Value aSplat = LLVM::ShuffleVectorOp::create(
    b, loc, aIns, poison, ArrayRef<int32_t>{0, 0, 0, 0});
Value bGep = LLVM::GEPOp::create(b, loc, llvmPtrTy, f32, bv.slot, ValueRange{bFlat});
Value bVec = LLVM::LoadOp::create(b, loc, vecF32, bGep, 4);
Value next = LLVM::FMAOp::create(b, loc, aSplat, bVec, acc);
```

- **实测结果（`coral-rvv-sim` RTL，`16×16×16`）**：
  - 命中的计算指令：**`vfmacc.vf`**（`vle32.v`、`vse32.v`、`vsetivli`、`vsetvli`）
  - `.text` 体积：**`5888 B`（零增长！）**，`.bss = 9096 B`
  - 周期：`114,051` → **`66,522`**（**1.71× 加速**）；指令：`72,366` → **`48,193`**（**-33.4%**）
  - 精度：**`max_err = 0.00e+00`**

> **为什么没有直接达到 4×？** 因为 `tt.dot` 之外的 2D `addptr`/`load`/`store`/`f32↔f16` 拷贝循环仍是标量。下一步把它们也改成 `vector<4xf32>` 或接入第 7 章 `Zvt tile_mma` 即可继续压低周期。

---

## 5. 推荐的 `third_party/coral/lib/` 分层结构

不要把所有 Pass 全堆在一个 `lib/TritonCoralToLLVM/` 目录里，应按标准 Triton / MLIR 后端职责拆分。**以下全部目录均已在远程 `compiler-1`（`tutorial-verify @ 5f57dc00b7`）完成 CMake/TableGen 挂接并零错误编译出 8 个静态库**：

```text
third_party/coral/lib/
├── Dialect/                        # [已落地 compiler-1] TableGen + 静态库
│   ├── TritonStructured/           #   libTritonCoralStructuredDialect.a (Ch05 tts 6-Op)
│   └── Coral/                      #   libTritonCoralComputeDialect.a (Ch07 coral.tile_mma)
├── Analysis/                       # [已落地 compiler-1] libTritonCoralAnalysis.a (PtrAnalysis.cpp)
├── Conversion/
│   ├── TritonToStructured/         # [已落地 compiler-1] libTritonCoralToStructured.a
│   ├── StructuredToMemref/         # [已落地 compiler-1] libTritonCoralStructuredToMemref.a (4 .cpp)
│   ├── DotToLinalg/                # [已落地 compiler-1] libTritonCoralDotToLinalg.a
│   └── TritonCoralToLLVM/          # [已落地 compiler-1] TritonCoralToLLVM.cpp
└── Transforms/
    ├── Vectorize/                  # [已落地 compiler-1] BlockLowering, BlockRvvLowering,
    │                               #                    RVVVectorizePipeline, CoralReduceToRvvPass
    ├── Tile/                       # [已落地 compiler-1] Block2DDotLowering + libTritonCoralTileLower.a
    └── CoralOpt/                   # [已落地 compiler-1] libTritonCoralOpt.a (10 .cpp, Ch08.5 Opt1–Opt8)
```

> **`driver.py` 防撞提示**：对于静态 `.bss` 较大的内核（如 `03-matmul` 的 `9096 B`），`load_binary()` 必须扫描 ELF 中 `[0x10100, 0x17000)` 段的结束地址，将 `session.free_windows[0]` 的起始地址抬高到 `max(DTCM_IO_BASE, align_up(dtcm_end, 64))`，避免默认 `0x12000` 输入缓冲踩坏 `.bss`（已同步到 [examples/ch04/driver.py](../../examples/ch04/driver.py)）。

### 教程 `examples/` ↔ 远程 `compiler-1`（`5f57dc00b7`）一一对应表

| 本教程 `docs/codex/triton-coral/examples/` | 远程 `triton-coral/third_party/coral/` | 职责 |
| --- | --- | --- |
| [ch04/driver.py](../../examples/ch04/driver.py) | `backend/driver.py` | 含 `coral_bss_guard`（按 `seg["address"] + seg["memsz"]` 防撞） |
| [ch06/BlockRvvLowering.cpp](../../examples/ch06/BlockRvvLowering.cpp) | `lib/Transforms/Vectorize/BlockRvvLowering.cpp` | 路径 A：1D 连续张量显式 `vector<4×T>` + `MaskedLoad/Store` |
| [ch06/RVVVectorizePipeline.cpp](../../examples/ch06/RVVVectorizePipeline.cpp) | `lib/Transforms/Vectorize/RVVVectorizePipeline.cpp` | 路径 B：Ch06 `Linalg → Vector → RVV` 参考 Pass（已入 CMake） |
| [ch06/CoralReduceToRvvPass.cpp](../../examples/ch06/CoralReduceToRvvPass.cpp) | `lib/Transforms/Vectorize/CoralReduceToRvvPass.cpp` | 路径 B：Ch06 归约向量化参考 Pass（已入 CMake） |
| [ch07/Block2DDotLowering.cpp](../../examples/ch07/Block2DDotLowering.cpp) | `lib/Transforms/Tile/Block2DDotLowering.cpp` | 2D Tile + `expand_dims/broadcast` + `tt.dot` RVV `vfmacc.vf` |
| [ch07/test_official_matmul_rtl.py](../../examples/ch07/test_official_matmul_rtl.py) | `unittest/L07/test_official_matmul_rtl.py` | 官方 `03-matmul` Live RTL 测试 |
| [ch08/Structured1DBlockLowering.cpp](../../examples/ch08/Structured1DBlockLowering.cpp) | `lib/Transforms/Vectorize/BlockLowering.cpp` | 路径 C + `scf.for`/`tt.reduce`/`math.*`/`tt.extern` 结构化 1D 降级 |
| [TritonStructured.cpp](../../examples/ch05/TritonStructured.cpp) / [PtrAnalysis.cpp](../../examples/ch05/PtrAnalysis.cpp) / [ResolveStructuredState.cpp](../../examples/ch05/ResolveStructuredState.cpp) / [StructuredToMemref.cpp](../../examples/ch05/StructuredToMemref.cpp) | `lib/{Dialect/TritonStructured,Analysis,Conversion/TritonToStructured,Conversion/StructuredToMemref}/` | Ch05 6-Op `tts` 方言、指针分析与 MemRef 降级静态库 |
| [Coral.cpp](../../examples/ch07/Coral.cpp) / [DotToLinalg.cpp](../../examples/ch07/DotToLinalg.cpp) / [LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp) / [MatrixDescriptor.h](../../examples/ch07/MatrixDescriptor.h) | `lib/{Dialect/Coral,Conversion/DotToLinalg,Transforms/Tile}/` | Ch07 `coral.tile_mma` 方言与 Tile 降级静态库 |
| [CoralOptPasses.h](../../examples/ch08/passes/CoralOptPasses.h)（及同目录 10 个 `.cpp`） | `lib/Transforms/CoralOpt/` | Ch08.5 全部单核优化 Pass（`libTritonCoralOpt.a`） |
| [ch08/bench_opt_passes_rtl.py](../../examples/ch08/bench_opt_passes_rtl.py) | `unittest/L08/bench_opt_passes_rtl.py` | Ch08.5 Opt1–Opt8 成对 Live `coral-rvv-sim` RTL 性能基准 |
| [ch08/coral_libm.c](../../examples/ch08/coral_libm.c) | `backend/runtime/coral_libm.c` | 13 个 `f32` 数学函数 + IEEE-754 `f32↔f16` 转换 |
| [ch08/freestanding_mem.c](../../examples/ch08/freestanding_mem.c) | `backend/runtime/freestanding_mem.c` | 裸机 `memset` / `memcpy`（`05-layer-norm` 必需） |
| [ch08/softfp_builtins.c](../../examples/ch08/softfp_builtins.c) | `backend/runtime/softfp_builtins.c` | LLVM `compiler-rt` 算法纯整数 `u64↔f32`（`__fixunssfdi` / `__floatundisf`） |
| [ch08/libdevice.py](../../examples/ch08/libdevice.py) | `backend/libdevice.py` | 35 个 `triton.language.extra.libdevice` C99 函数映射 |
| [ch08/test_official_and_flaggems_rtl.py](../../examples/ch08/test_official_and_flaggems_rtl.py) | `unittest/L08/test_official_and_flaggems_rtl.py` | 官方 `01/02/04/05/07` + 5 个 FlagGems 风格算子 Live RTL 测试 |
| [ch08/test_upstream_flaggems_rtl.py](../../examples/ch08/test_upstream_flaggems_rtl.py) | `unittest/L08/test_upstream_flaggems_rtl.py` | 真实上游 `FlagOpen/FlagGems` Live RTL 测试 |

---

## 6. 排查“为什么我的循环没生成 RVV 指令？”速查清单

1. **用 `-Rpass=loop-vectorize -Rpass-missed=loop-vectorize` 编译 `kernel.ll`**：
   ```bash
   "$CORAL_LLVM_ROOT/bin/clang" --target=riscv32-unknown-elf      -march=rv32imf_zicsr_zve32f_zvl128b -mabi=ilp32 -O2      -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -c kernel.ll -o /tmp/k.o
   ```
   常见失败原因：`cannot prove pointers do not alias`（补 `noalias`）、`call to external function`（如 `expf`/`asinf`）、`unsupported reduction`、或使用了 **`-Oz` / `-Os`**。
2. **确认 `LLVM::SplatOp` 替代写法**：LLVM 24 已移除 `mlir::LLVM::SplatOp`，统一使用 `LLVM::PoisonOp + InsertElementOp + ShuffleVectorOp`。
3. **确认 `VectorToLLVM` 位宽**：独立使用 `VectorToLLVM` 时必须共享 `overrideIndexBitwidth(32)` 的 `LLVMTypeConverter`（见 6.1 节）。

---

## 导航

- 上一节：[6.4 节：用 RVV 跑通 Triton 官方 `01-vector-add.py`（端到端收官）](04-official-vector-add-rvv.md)
- 下一章：[7.1 节：提供 Coral 真实 dot 形状和类型契约](../ch07-matrix-zvt/01-dot-contract.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)
