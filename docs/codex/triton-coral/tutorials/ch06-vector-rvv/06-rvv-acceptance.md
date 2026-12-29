# 6.6 节：接入 `libtriton.so`、`7/7` Live RTL 实测与验收 `[已验证]`

> **本节目标**：把 6.1–6.5 节的所有模块真正串联进 `triton-coral` 编译器，看懂 `BlockLowering` 是怎么识别 Triton 的 **`tl.cumsum` / `tl.argmax` / `u32` 位归约** 的，最后跑通零环境变量 **`7/7` Live RTL 总门禁**。完整测试脚本见 [examples/ch06/test_rvv_auto_codegen_e2e.py](../../examples/ch06/test_rvv_auto_codegen_e2e.py)。

---

## 一、主线接线四步走（对应 `origin/coral-tutorial-v1 @ 63aff6ea2a`）

### 1. 编译进 `libtriton.so`（`CMakeLists.txt`）
Triton 本身使用 `-fno-rtti -fno-exceptions` 编译，所以第 6 章的静态库 `TritonCoralRvvVectorize` **必须保持相同 ABI**，否则链接时会报 `undefined reference to typeinfo`：

```cmake
add_library(TritonCoralRvvVectorize STATIC
  RVVVectorizePipeline.cpp
  CoralReduceToRvvPass.cpp
  CoralRvvIntrinsicsPass.cpp
)
target_compile_options(TritonCoralRvvVectorize PRIVATE -fno-rtti -fno-exceptions)
set_target_properties(TritonCoralRvvVectorize PROPERTIES POSITION_INDEPENDENT_CODE ON)
```

> **提示**：执行 `ninja triton` 后产物在 `build/coral-llvm24/libtriton.so`，记得同步复制到 `python/triton/_C/libtriton.so`，否则 `.venv/bin/python` 仍会加载旧库。

### 2. 注册 Python 绑定（`triton_coral.cc`）
给所有新增参数都留好默认值，保证老代码不改也能直接调：
- `coral.passes.add_coral_reduce_to_rvv(pm, vlen_bits=128, lmul=2, num_acc=1)`
- `coral.passes.add_coral_rvv_intrinsics(pm, lmul=1)`
- `coral.passes.add_coral_vector_to_rvv_llvm(pm, vlen_bits=128, use_scalable=False, lmul=1, fast_math_reduce=False)`

### 3. `BlockLowering.cpp` 自动拦截 `tl.cumsum` / `tl.argmax` / `u32` 位归约
为什么要单独在 `BlockLowering` 里写模式匹配？看 Triton 3.9 给 `tl.argmax` 生成的真实 TTIR：

```mlir
%value   = "tt.reduce"(%x) maxsi -> i32                  // 第 1 次归约：求最大值
%matches = tt.splat %value
%cmp     = arith.cmpi eq, %x, %matches                   // 逐元素比较谁等于最大值
%idx     = tt.make_range {start = 0, end = 8}
%sel     = arith.select %cmp, %idx, dense<2147483647>    // 非最大值填 INT_MAX
%index   = "tt.reduce"(%sel) minsi -> i32                // 第 2 次归约：取最小下标
```

如果我们不拦截，第 2 次归约就会掉进标量循环！因此在 `BlockLowering.cpp` 中做了 3 处精准接线：
- **`lowerScanOp()`**：匹配 1D 静态 `i32` 前向 `tt.scan`（`arith.addi`），直接调用 Route B **`coral_intr_cumsum_i32`**；
- **`lowerReduceOp()`**：识别上面那组 `minsi(select(cmpi eq x, splat(target), make_range(0..N), INT_MAX))` 模式，直接换成 Route B **`coral_intr_find_eq_i32`**（`vmseq.vx + vfirst.m`）；
- **`lowerReduceOp()`**：在 `i32` 分支补齐 `maxui` / `minui` / `andi` / `ori` / `xori` → Route C `collectives.c` 的 `coral_rvv_reduce_{maxu,minu,and,or,xor}_u32`。

### 4. `backend/compiler.py` 的 `make_llir()` 自动运行 Route B
```python
      coral.passes.add_to_llvmir(pm)
      coral.passes.add_coral_rvv_intrinsics(pm, lmul=2)
    pm.run(src, "coral_make_llir")
```
`CoralRvvIntrinsicsPass` 只改写模块里已经声明的 `coral_intr_*` 符号。所以没用到扫描/查找的普通算子完全零开销；一旦 `BlockLowering` 发出了 `coral_intr_cumsum_i32` 或 `coral_intr_find_eq_i32`，LLVM IR 阶段就会自动展开为标准可伸缩 RVV 1.0！

---

## 二、7 个 Live RTL 门禁各自在验证什么？

在 `compiler-1` 上直接运行（零环境变量）：

```bash
cd /home/compiler-1/work/coral-tutorial-verify/triton-coral
.venv/bin/python -B third_party/coral/unittest/L06/test_rvv_auto_codegen_e2e.py
```

| 门禁 | 验证内容与意义 | 实测结果 |
| :---: | :--- | :--- |
| **1/7** | Route A 结构化 `vec_add` 端到端正确性与 RVV 指令发射 | `err=0.0`, **`199c`** |
| **2/7** | Route C `collectives.c` 对 `f32`/`i32` 的 `tl.sum/max/min` 兜底 | `2870/2804/2804c` (`f32`), `2677/2609/2608c` (`i32`) |
| **3/7** | **Gap 1 闭环**：真实 Triton `tl.cumsum` 与带并列极值的 `tl.argmax/argmin` 自动落到 Route B | `cumsum` **`910c`** (`vslideup.vi`), `argmax/min` **`629c`** (`idx=(3,5)`, `vmseq.vx+vfirst.m`) |
| **4/7** | Route A `N=256` 基准（`m1/m2/m4`, `acc=1/2`, `vfredosum/usum`）+ 2D `8×32→8` + 尾块 `N=251` | **`1117c → 809c`**, 2D **`1130c`**, tail **`383c`** |
| **5/7** | **Gap 2 闭环**：Route B 全部 13 个 `Zve32f` 原语 / 26 条操作码 Live exact | **`765c`**（含 `vsadd` 饱和至 `INT32_MIN`） |
| **6/7** | **Gap 3 闭环**：`rvv_bf16_seg.c` 的 `vlseg2/vsseg2` 与 BF16 `vfncvt/vfwcvt/vfwmaccbf16` | **`201c`** |
| **7/7** | `Zve32f` 红线护栏：拒绝 `f64` (`e64`) 向量化，所有 ELF 零非法 `vfwadd/sub/mul/macc` | PASS |

> **为什么 `_check_rvv_text()` 的非法指令正则要写成 `vfw(?:add|sub|mul|macc|nmacc|msac|nmsac)\.[a-z0-9.]+`？**
> 注意那个点号 `\.`：它可以精准抓出 `RvvDecode.scala` 会 trap 的 FP32→FP64 宽化浮点指令（如 `vfwmacc.vv`），同时不会误伤 CoralNPU 合法支持的 BF16 指令 **`vfwmaccbf16.vv`**。

---

## 三、两个验证脚本怎么分工？（远端 RTL vs 本地 WSL）

- **`test_rvv_auto_codegen_e2e.py`**（需 `compiler-1` + `coral-rvv-sim`）：真正把 ELF 跑在 Verilator RTL 上比对 DTCM 输出和 `core_cycles`。
- **`check_rvv_codegen.py` + 严格语法检查**（仅需本地 WSL + LLVM 24 SDK，**无需模拟器**）：交叉编译检查 `collectives.c` 的 18 条 RVV 指令编码、`entry.o` 无符号冲突，并用 `-Wall -Wextra -Werror` 校验全部 3 个 C++ Pass 与 `rvv_bf16_seg.c`：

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
