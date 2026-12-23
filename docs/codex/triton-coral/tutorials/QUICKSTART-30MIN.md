# 30 分钟快速跑通 Triton-Coral（单核正式版 v1.0）

> 面向希望**立刻跑通并看清能力边界**的读者。全程使用**真实 `torch.Tensor` + 零环境变量**，直接跑在 `coral-rvv-sim` Verilator RTL 上；底层逐章原理请再回到 [第 0–8 章主目录](../README.md)。

---

## 第 1 步：准备环境（5 分钟）

- **仓库**：`Learn-Compiler/triton` 分支 **`coral-tutorial-v1`**（最新提交 **`a340cda660`**）
- **目录布局**（默认同级目录自动探测，**无需手敲 `export`**）：
  - `triton-coral/`
  - `llvm-zvt/install/`（锁定 LLVM 24 + Zvt）
  - `coral-sim/bin/coral-rvv-sim`（`RV32IMF_Zicsr_Zve32f_Zvl128b`, `VLEN=128`）
- **`.venv` 依赖与自动发现**：
  - 安装 `torch`（CPU）、`numpy`、`tabulate`
  - 若使用 `triton.pth` 而非 `pip install -e .`，在 `.venv/lib/python3.x/site-packages/triton_coral_backend-0.0.0.dist-info/entry_points.txt` 写入：
    ```ini
    [triton.backends]
    coral = triton.backends.coral
    ```
  - 如需覆盖默认路径，仍可显式导出 `CORAL_LLVM_ROOT` / `CORAL_RTL_SIM` / `TRITON_DEFAULT_BACKEND=coral` / `TRITON_BACKENDS_IN_TREE=1`。

---

## 第 2 步：正常 Triton 写法 + 一键验收（零环境变量）

### 最像官方 GPU 的写法（无需 `ASTSource` / `pack_frame` / `allocate_f32`）

```python
import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()  # cpu

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

x = torch.rand(1600, device=DEVICE)
y = torch.rand(1600, device=DEVICE)
out = torch.empty_like(x)
add_kernel[(triton.cdiv(1600, 1024),)](x, y, out, 1600, BLOCK_SIZE=1024)
print("max diff:", torch.max(torch.abs(out - (x + y))).item())  # 0.0
```

### 一键验收命令（直接复制运行，均无需 `export`）

```bash
cd triton-coral

# 1) 官方 01-vector-add.py（原版 add_kernel + torch.Tensor，max_diff = 0.0）
.venv/bin/python python/tutorials/01-vector-add.py
.venv/bin/python third_party/coral/unittest/L04/tutorial_01_vector_add.py

# 2) 官方 04-low-memory-dropout.py（零改动原样跑通）
.venv/bin/python python/tutorials/04-low-memory-dropout.py

# 3) 正常 kernel[grid](...) UX（单块 / 多块 / 原地别名 / DTCM 自动回收，4/4 PASS）
.venv/bin/python third_party/coral/unittest/L04/test_normal_triton_rtl.py

# 4) 官方教程 01-10 全量或单跑（01-08 PASS，09-10 标为 Hopper/Blackwell 跳过）
.venv/bin/python third_party/coral/unittest/L04/run_tutorials_01_to_10.py
.venv/bin/python third_party/coral/unittest/L04/run_tutorials_01_to_10.py 03

# 5) 单个真实上游 FlagGems 算子（直接加载 FlagGems/src/flag_gems/ops/*.py）
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py --list
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py relu
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py silu
.venv/bin/python third_party/coral/unittest/L08/run_one_flaggems.py --all   # 9/9 PASS

# 6) 真实 Zvt ELF 机器码生成 + CORAL_ENABLE_ZVT=1 管线串联校验（5/5 PASS）
.venv/bin/python third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

### 进阶诊断命令

```bash
# 切换中端流水线（默认 auto：可结构化 1D 核走 structured，其余无噪回退 direct）
CORAL_PIPELINE=direct     .venv/bin/python ...
CORAL_PIPELINE=structured .venv/bin/python ...
CORAL_PIPELINE=auto       .venv/bin/python ...
CORAL_ENABLE_ZVT=1        .venv/bin/python ...   # 启用 Zvt 管线（切换 Zvt -march 并链接 coral_zvt.S / coral_zvt_host.c）

# 其余回归：Ch04 JIT / 方言与 CoralOpt / IEEE-754 精度 / Opt1-Opt8 性能基准
.venv/bin/python third_party/coral/unittest/L04/test_jit_rtl.py
.venv/bin/python third_party/coral/unittest/L08/test_coral_opt_and_dialects_e2e.py
.venv/bin/python third_party/coral/unittest/L08/test_flaggems_accuracy_and_structured_rtl.py
.venv/bin/python third_party/coral/unittest/L08/test_structured_pipeline_rtl.py
.venv/bin/python third_party/coral/unittest/L08/bench_opt_passes_rtl.py
```

---

## 第 3 步：官方教程 01–10 与 FlagGems 单算子实测成绩单（`a340cda660`）

### 官方教程 01–10（`run_tutorials_01_to_10.py`，[同步副本](../examples/ch04/run_tutorials_01_to_10.py)）

| 编号 | 教程 | 状态 | 实测结果（`coral-rvv-sim` RTL） |
| --- | --- | --- | --- |
| `01` | `01-vector-add` | `PASS (official)` | `n=1024, BLOCK=1024, max_err=0.0e+00, cycles=2778` |
| `02` | `02-fused-softmax` | `PASS (official)` | `4x17, BLOCK=32, max_err=8.20e-08, last_row_cycles=4688` |
| `03` | `03-matrix-multiplication` | `PASS (official)` | `16x16x16 fp32 tl.dot, max_err=0.00e+00, cycles=73390` |
| `04` | `04-low-memory-dropout` | `PASS (official)` | `n=10, seed-deterministic, diff_seed_ok, cycles=1125` |
| `05` | `05-layer-norm-fwd` | `PASS (official)` | `2x16 fp32 fwd, max_err=4.77e-07, last_row_cycles=4873` |
| `06` | `06-fused-attention` | `PASS (coral-fp32)` | `S=8,D=16 fp32 attn, max_err=2.68e-07, last_row_cycles=16301`（上游用 FP8/TMA） |
| `07` | `07-extern-functions` | `PASS (official)` | `n=37, libdevice.asin BLOCK=64, max_err=6.29e-05, cycles=8626` |
| `08` | `08-grouped-gemm` | `PASS (coral-fp32)` | `2 groups 16x16x16, max_err=0.00e+00, total_cycles=146726`（上游用 `128x128 fp16+ptr<i64>`） |
| `09` | `09-persistent-matmul` | `SKIP (hw/pkg)` | 需要 `triton.profiler (proton)` + Hopper/Blackwell TMA persistent descriptor |
| `10` | `10-block-scaled-matmul` | `SKIP (hw/pkg)` | 需要 `triton.profiler (proton)` + Blackwell FP4/MXFP8 `tl.dot_scaled` 硬件 |

### 上游 FlagGems 单算子（`run_one_flaggems.py --all`，[同步副本](../examples/ch08/run_one_flaggems.py)，9/9 PASS）

| 算子 | 上游 FlagGems 源码 | `max_err` | 周期数 |
| --- | --- | --- | --- |
| `relu` | `relu.py::relu_forward` | `0.00e+00` | `180` |
| `silu` | `silu.py::silu_forward` | `2.38e-07` | `10379` |
| `sigmoid` | `sigmoid.py::sigmoid_forward` | `4.77e-07` | `10930` |
| `tanh` | `tanh.py::tanh_kernel` | `1.09e-06` | `12576` |
| `gelu` | `gelu.py::gelu_none` | `3.58e-07` | `13962` |
| `add` | `add.py::add_func` | `0.00e+00` | `194` |
| `rms_norm` | `rms_norm.py::rms_norm_kernel` | `0.00e+00` | `6421` |
| `layernorm` | `layernorm.py::layer_norm_persistent_kernel` | `2.98e-07` | `8650` |
| `softmax` | `softmax.py::softmax_kernel_inner` | `5.96e-08` | `8683` |

### 流水线与全量普查基准

| 测试项 | 标量 / 旧基线 | 默认 `CORAL_PIPELINE=auto` | 提升 / 精度 |
| --- | --- | --- | --- |
| **官方 `01-vector-add` (`N=37`)** | 标量 `1,868c` / RVV `direct` `439c` | **`199c` / `119i`**（自动 `structured`） | **`9.39×`** vs 标量 / **`2.21×`** vs `direct` |
| **`fused_chain_s` (`N=100`, 4-op 链)** | `direct` `1,476c` / `852i` | **`618c` / `294i`**（`linalg.generic 4→1`） | **`2.39×`**, `err=0.0e+00` |
| **官方 `03-matmul` (`16×16×16`)** | 标量 `114,051c` / `72,366i` | **`57,462c` / `42,398i`**（RVV `vfmacc.vf`） | **`1.98×`**, `max_err=0.00e+00` |
| **IEEE-754 `nextafter` / `isnan` / `isinf`** | — | Live RTL 逐项通过 | **`err=0.0e+00`** / 逐位全中 |
| **上游 `FlagOpen/FlagGems` 普查** | v1 `116/231` | **`174 / 231`（`75.3%`）** + 3 row kernel | 共 **177** 个真实上游算子（`done==1` 冒烟） |

---

## 第 4 步：真实物理硬件边界与未处理软件项

| 能力域 | 状态 | 说明 |
| --- | --- | --- |
| **默认 `core_mini_axi_sim` 片上内存** | **物理硬件上限** | `Parameters.scala` 默认 **8 KiB ITCM + 32 KiB DTCM（无外部 DRAM）**，I/O 池 `[0x12000, 0x17000)` = **20 KiB**；更大张量需用 `highmem`（1 MiB）重编仿真器或实现 DRAM + DMA |
| **`direct` 路径 `BLOCK` 上限与 `05` 类型** | **软件待扩** | `BlockLowering.cpp` `kMaxStructuredStackBlock=256`（受 4 KiB 裸机栈限制）；`runtime_abi.py` 待扩 `fp16`/`bf16`/`i64` |
| **`do_bench()` 接口** | **未实现（默认跳过）** | `CoralDriver` 缺 `get_device_interface()` / `get_empty_cache_for_benchmark()` / `clear_cache()`；`01-vector-add.py` 默认跳过 `benchmark.run()`（设 `CORAL_RUN_BENCHMARK=1` 开启） |
| **Zvt 硬件指令生成与在线仿真** | `[已验证]`（ELF） | [coral_zvt.S](../examples/ch07/coral_zvt.S) 零警告生成 `10,600 B` ELF，对齐官方 `zvt.c`；**RTL 在线执行需构建带 `--vme`/`-DZVT_ON` 的 `smoke_die_vme`** |
| **FP64 / FP8 / FP4 / `tl.dot_scaled` / `proton`** | **硬件/包边界（不做）** | RV32IMF 无 D 扩展，无 Hopper/Blackwell TMA 与 `triton.profiler` |

## 导航

- 零基础入门：[第 0 章：Triton IR 基础](ch00-triton-ir/README.md) · [7.0 节：Zvt 最基础入门](ch07-matrix-zvt/00-zvt-basics.md)
- 完整优化实测：[8.5 节：单核编译器进阶优化](ch08-single-core-coverage/05-single-core-optimizations.md)
- FlagGems 单算子说明：[8.2a 节：ABI v4 与 FlagGems](ch08-single-core-coverage/02a-abi-v4-and-flaggems.md)
- 返回：[全书总目录](../README.md)
