# 6.3 节：接入 `libtriton.so`、三路线 Live RTL 实测与周期对比验收 `[已验证]`

> **本节目标**：把 6.1 / 6.2 节重写的 3 个 C++ Pass 编译进 `libtriton.so` 并暴露给 Python，用零环境变量脚本 [test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py) 在 **`coral-rvv-sim` Verilator RTL** 上一次性验收全部 **5/5 门禁** 与真实周期对比，同时保留 `01-vector-add.py` 与 `check_rvv_codegen.py` 辅助校验。

---

## 一、接入 `libtriton.so`（`CMakeLists.txt` + `triton_coral.cc`）

在 `third_party/coral/lib/Transforms/Vectorize/CMakeLists.txt` 中，静态库 `TritonCoralRvvVectorize` 必须带 `-fno-rtti -fno-exceptions` 与 `POSITION_INDEPENDENT_CODE ON`：

```cmake
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
  CoralRvvIntrinsicsPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

在 `third_party/coral/triton_coral.cc` 中暴露 3 个带默认参数的绑定（向后兼容旧调用）：

```cpp
namespace mlir::coral {
std::unique_ptr<mlir::Pass> createCoralReduceToRvvPass(int64_t vlenBits, int64_t lmul, int64_t numAcc);
std::unique_ptr<mlir::Pass> createCoralRvvIntrinsicsPass(int64_t lmul);
void addCoralVectorToRVVLLVM(mlir::PassManager &pm, unsigned vlenBits, bool useScalable,
                             int64_t lmul, bool fastMathReduce);
} // namespace mlir::coral

// 在 init_triton_coral() 内注册：
  passes.def("add_coral_reduce_to_rvv",
             [](mlir::PassManager &pm, int64_t vlenBits, int64_t lmul, int64_t numAcc) {
               pm.addNestedPass<mlir::func::FuncOp>(
                   mlir::coral::createCoralReduceToRvvPass(vlenBits, lmul, numAcc));
             },
             py::arg("pm"), py::arg("vlen_bits") = 128,
             py::arg("lmul") = 2, py::arg("num_acc") = 1);
  passes.def("add_coral_rvv_intrinsics",
             [](mlir::PassManager &pm, int64_t lmul) {
               pm.addPass(mlir::coral::createCoralRvvIntrinsicsPass(lmul));
             },
             py::arg("pm"), py::arg("lmul") = 1);
  passes.def("add_coral_vector_to_rvv_llvm",
             [](mlir::PassManager &pm, unsigned vlenBits, bool useScalable,
                int64_t lmul, bool fastMathReduce) {
               mlir::coral::addCoralVectorToRVVLLVM(
                   pm, vlenBits, useScalable, lmul, fastMathReduce);
             },
             py::arg("pm"), py::arg("vlen_bits") = 128,
             py::arg("use_scalable") = false,
             py::arg("lmul") = 1,
             py::arg("fast_math_reduce") = false);
```

---

## 二、`L06` 三路线 Live RTL 实测与周期对比表

在 `compiler-1` 上直接运行（零环境变量）：

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

### A. 5/5 门禁实测输出（全部 0 非法 `vfw*`、0 `e64`、0 `unrealized_conversion_cast`）

```text
PASS 1/5: vec_add (Route A structured) err=0.0e+00 cycles=199
PASS 2/5 [tl.sum(f32)] (Route C) opcode=vfredosum.vs err=9.54e-07 cycles=2870
PASS 2/5 [tl.max(f32)] (Route C) opcode=vfredmax.vs err=0.00e+00 cycles=2804
PASS 2/5 [tl.min(f32)] (Route C) opcode=vfredmin.vs err=0.00e+00 cycles=2804
PASS 2/5 [tl.sum(i32)] (Route C) opcode=vredsum.vs exact=364 cycles=2677
PASS 2/5 [tl.max(i32)] (Route C) opcode=vredmax.vs exact=96 cycles=2609
PASS 2/5 [tl.min(i32)] (Route C) opcode=vredmin.vs exact=-91 cycles=2608
--- Route A Live RTL Benchmark: 1D f32 sum (N=256) ---
  m1 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=1116
  m2 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=904
  m2 num_acc=2 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=818
  m4 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=817
  m2 num_acc=1 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=904
  m4 num_acc=2 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=808
PASS 3/5: Route A 2D linalg.reduce (8x32->8, m2, acc=2) max_err=0.0e+00 cycles=1131
PASS 3/5: Route A tail N=251 (m2, acc=2) exact=251.0 cycles=383
PASS 4/5: Route B (CoralRvvIntrinsicsPass, m2) cumsum+find_eq+select_eq+nclip LIVE exact! cycles=530
PASS 5/5: Zve32f legality guard cleanly rejected f64 (e64) vector reduction
=== ALL 5/5 CH06 3-ROUTE RVV LIVE RTL TESTS & BENCHMARKS PASSED ===
```

### B. Route A 加速手段对比总结（`1D f32 sum, N=256`，`err=0.0`）

| 配置 | 横向归约指令 | RTL `core_cycles` | 相对 `m1` 基线 |
| :--- | :--- | :---: | :---: |
| `m1, num_acc=1, fast_math=False` | `vfredosum.vs` | `1116` | `1.00×` |
| `m2, num_acc=1, fast_math=False` | `vfredosum.vs` | `904` | `1.23×`（−19.0%） |
| `m2, num_acc=2, fast_math=False` | `vfredosum.vs` | `818` | `1.36×`（−26.7%） |
| `m4, num_acc=1, fast_math=False` | `vfredosum.vs` | `817` | `1.37×`（−26.8%） |
| `m2, num_acc=1, fast_math=True` | `vfredusum.vs` | `904` | `1.23×`（仅 1 次循环外归约） |
| **`m4, num_acc=2, fast_math=True`** | **`vfredusum.vs`** | **`808`** | **`1.38×`（−27.6%）** |

---

## 三、官方 `01-vector-add.py` 与辅助校验（18 指令编码 / 链接冲突）

### A. 官方 `01-vector-add.py`

在 `compiler-1` 上，官方 `./python/tutorials/01-vector-add.py` 已在零环境变量下通过（`size=1024`, `max diff = 0.0`），并经 `llvm-objdump` 确认发射 `vsetvli` / `vle32.v` / `vfadd.vv` / `vse32.v`。

### B. 辅助校验：18 指令编码与 `entry.o` 链接冲突

在本地 WSL（无须 `compiler-1`），用独立脚本校验 `collectives.c` 的 18 条 RVV 指令编码、`_RUNTIME_EXTRA_SRCS` 无 `kernel_entry()` 冲突，以及全部 3 个 C++ Pass 的 LLVM 24 严格编译：

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install
python3 -B "$DOCS/examples/ch06/check_rvv_codegen.py" --sdk "$SDK"
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror \
  -isystem "$SDK/include" "$DOCS/examples/ch06/CoralRvvIntrinsicsPass.cpp"
```

---

## 四、本章尚未自动接通的边界（下一步交接）

- `BlockLowering` 尚未把 `tl.cumsum` / `tl.argmax` 的 Triton IR 调用自动重定向到 Route B 的 `coral_intr_*` 函数（当前由 `CoralRvvIntrinsicsPass` 在 MLIR 模块级直接生成并 Live RTL 验证）；
- Route A 的 `CoralReduceToRvvPass` 仍使用定长 `vector<lanes x T>` + `Lower1DConstantMaskToArith` 尾块，后续可按需求切换到 scalable `<vscale x 2*LMUL x T>` + `tu`；
- `u32` 位归约仍在 Route C `collectives.c` 覆盖，`BF16` / 完整量化管线 / 矩阵 `tl.dot`（Zvt）分别在第 7–9 章展开。

## 导航

- 上一节：[6.2 节：路线 B & C — `llvm.intr.riscv.*` 可伸缩内建指令与 `collectives.c` 微内核](02-reduce-scan.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
