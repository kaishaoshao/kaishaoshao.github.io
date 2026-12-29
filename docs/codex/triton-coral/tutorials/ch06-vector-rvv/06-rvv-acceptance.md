# 6.6 节：接入 `libtriton.so`、`7/7` Live RTL 实测与验收 `[已验证]`

> **本节目标**：汇总 6.1–6.5 节所有代码的 `CMakeLists.txt`、`triton_coral.cc`、`BlockLowering.cpp` 与 `compiler.py` 接线，给出零环境变量 **`7/7` Live RTL 门禁实测输出** 与辅助校验命令。（完整测试脚本见 [examples/ch06/test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py)。）

---

## 一、主线接线清单（对应 `origin/coral-tutorial-v1 @ 63aff6ea2a`）

### 1. `third_party/coral/lib/Transforms/Vectorize/CMakeLists.txt`

```cmake
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
  CoralRvvIntrinsicsPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

### 2. `third_party/coral/triton_coral.cc`

注册 3 个带默认参数的绑定：`add_coral_reduce_to_rvv(pm, vlen_bits=128, lmul=2, num_acc=1)`、`add_coral_rvv_intrinsics(pm, lmul=1)`、`add_coral_vector_to_rvv_llvm(pm, vlen_bits=128, use_scalable=False, lmul=1, fast_math_reduce=False)`。

### 3. `BlockLowering.cpp` 与 `backend/compiler.py`

- `lowerScanOp()`：将 1D 静态 `i32` 前向 `tt.scan`（`tl.cumsum`）自动重定向至 Route B `coral_intr_cumsum_i32`；
- `lowerReduceOp()`：
  - 识别 Triton `tl.argmax`/`tl.argmin` 的第二段 `tt.reduce(minsi)`（`select(cmpi eq x, splat(target), make_range(0..N), INT_MAX)`）→ 自动重定向至 Route B `coral_intr_find_eq_i32`（`vmseq.vx + vfirst.m`）；
  - 补齐 `maxui`/`minui`/`andi`/`ori`/`xori` → `collectives.c` 的 `coral_rvv_reduce_{maxu,minu,and,or,xor}_u32`；
- `compiler.py` `make_llir()`：在 `coral.passes.add_to_llvmir(pm)` 后自动调用 `coral.passes.add_coral_rvv_intrinsics(pm, lmul=2)`（未使用 `coral_intr_*` 时零开销 no-op）。

---

## 二、`L06` 7/7 Live RTL 实测输出

在 `compiler-1` 上直接运行（零环境变量）：

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

```text
PASS 1/7: vec_add (Route A structured) err=0.0e+00 cycles=199
PASS 2/7 [tl.sum(f32)] (Route C) opcode=vfredosum.vs err=9.54e-07 cycles=2870
PASS 2/7 [tl.max(f32)] (Route C) opcode=vfredmax.vs err=0.00e+00 cycles=2804
PASS 2/7 [tl.min(f32)] (Route C) opcode=vfredmin.vs err=0.00e+00 cycles=2804
PASS 2/7 [tl.sum(i32)] (Route C) opcode=vredsum.vs exact=364 cycles=2677
PASS 2/7 [tl.max(i32)] (Route C) opcode=vredmax.vs exact=96 cycles=2609
PASS 2/7 [tl.min(i32)] (Route C) opcode=vredmin.vs exact=-91 cycles=2608
PASS 3/7 [tl.cumsum(i32) -> Route B] vslideup.vi LIVE exact! cycles=910
PASS 3/7 [tl.argmax/argmin(i32) -> Route B] idx=(3, 5) vmseq.vx+vfirst.m LIVE exact! cycles=629
--- Route A Live RTL Benchmark: 1D f32 sum (N=256) ---
  m1 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=1117
  m2 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=905
  m2 num_acc=2 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=819
  m4 num_acc=1 fast_math=False -> vfredosum.vs got=8224.00 err=0.0e+00 cycles=818
  m2 num_acc=1 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=905
  m4 num_acc=2 fast_math=True  -> vfredusum.vs got=8224.00 err=0.0e+00 cycles=809
PASS 4/7: Route A 2D (8x32->8, m2, acc=2) max_err=0.0e+00 cycles=1130
PASS 4/7: Route A tail N=251 (m2, acc=2) exact=251.0 cycles=383
PASS 5/7: Route B ALL 13 Zve32f primitives (26 opcodes) LIVE exact! cycles=765
PASS 6/7: Gap 3 vlseg2/vsseg2 + BF16 (vfncvt/vfwcvt/vfwmaccbf16) LIVE exact! cycles=201
PASS 7/7: Zve32f legality guard cleanly rejected f64 (e64) vector reduction
=== ALL 7/7 CH06 FULL ZVE32F/BF16/SEG RVV LIVE RTL GATES PASSED ===
```

---

## 三、本地 WSL 严格编译与 18 指令编码校验

```bash
DOCS=/home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral
SDK=/home/kaikai/work/coral/coralnpu-compiler/out/llvm-zvt/install

python3 -B "$DOCS/examples/ch06/check_rvv_codegen.py" --sdk "$SDK"
clang++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror   -isystem "$SDK/include" "$DOCS/examples/ch06/CoralRvvIntrinsicsPass.cpp"
"$SDK/bin/clang" -target riscv32-unknown-elf   -march=rv32imf_zicsr_zve32f_zvl128b_zvfbfmin_zvfbfwma -mabi=ilp32f   -O2 -Wall -Wextra -Werror -ffreestanding -c "$DOCS/examples/ch06/rvv_bf16_seg.c" -o /tmp/rvv_bf16_seg.o
```

## 导航

- 上一节：[6.5 节：实战 — 官方 Triton `01-vector-add.py`（标量 vs RVV）](05-official-vector-add.md)
- 下一章：[第 7 章：单核矩阵语义与 Zvt](../ch07-matrix-zvt/README.md)
- 返回：[全书总目录](../../README.md)
