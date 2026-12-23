# Triton-Coral 30 分钟最短跑通路径（单核正式版 v1.0）

如果你想跳过理论细节、用最短时间把 **Triton-Coral** 在单核 `coral-rvv-sim` RTL 上从零跑起来，直接按下面 4 步执行。

---

## 第 1 步：拉取已验证的参考分支

完整后端代码已冻结并推送至：

- **仓库**：`git@github.com:Learn-Compiler/triton.git`
- **分支**：`coral-tutorial-v1`（最新提交 **`7d9ccd9177`**）
- **配套锁定工具链**：
  - `CORAL_LLVM_ROOT`：锁定 LLVM 24 SDK（含 `Zvtbase` / `Zvti8i32mm` / `Zvtf32f32mm`）
  - `CORAL_RTL_SIM`：`coral-rvv-sim`（`RV32IMF_Zicsr_Zve32f_Zvl128b`, `VLEN=128`）

```bash
export TRITON_DEFAULT_BACKEND=coral
export TRITON_BACKENDS_IN_TREE=1
export CORAL_LLVM_ROOT=/path/to/llvm-zvt/install
export CORAL_RTL_SIM=/path/to/coral-sim/bin/coral-rvv-sim
export CORAL_ENABLE_RVV=1
# 默认即 CORAL_PIPELINE=auto（可结构化的 1D 仿射核自动走 structured，其余零噪音回退 direct）
```

---

## 第 2 步：运行 4 条一键验收命令

### 最像官方 GPU 的写法（直接跑，无需 `ASTSource` / `pack_frame` / `allocate_f32`）

```python
import os
os.environ["TRITON_DEFAULT_BACKEND"] = "coral"
os.environ["TRITON_BACKENDS_IN_TREE"] = "1"
import triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

# 直接传 torch.Tensor / numpy.ndarray / HostTensor（支持多块 grid、原地别名 x += y、自动回收 DTCM）
add_kernel[(triton.cdiv(n, 64),)](x, y, out, n, BLOCK_SIZE=64)
```

实测验收脚本：`third_party/coral/unittest/L04/test_normal_triton_rtl.py`（[同步副本](../examples/ch04/test_normal_triton_rtl.py)，**4/4 PASS**，`grid=(1,)` / `grid=(4,)` / 原地别名 / 连续复用全部 `max_err=0.0e+00`）。



```bash
# 1) 标准 JIT + ABI v2/v3 + DeviceBuffer + 缓存（4/4 PASS）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L04/test_jit_rtl.py

# 2) Coral 方言 (tts, coral.tile_mma) + 12 个 CoralOpt Pass + 端到端 RTL（6/6 PASS）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_coral_opt_and_dialects_e2e.py

# 3) 官方 Triton 01/02/04/05/07 + FlagGems 风格算子 Live RTL（ALL PASS）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_official_and_flaggems_rtl.py

# 4) 真实 Zvt ELF 代码生成 + llvm-objdump 校验 + 主机 K-major 参考（3/3 PASS）
.venv/bin/python -u -B third_party/coral/unittest/L07/test_zvt_codegen_e2e.py
```

---

### 进阶仿真命令（按需执行）

```bash
# 对比 direct（旧直降 RVV） vs structured（中端 SliceFusion，快 2.14x-2.39x）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_structured_pipeline_rtl.py

# 跑 Ch08.5 全部 8 项优化 Pass（Opt1-Opt8）成对 Live RTL 性能基准
.venv/bin/python -u -B third_party/coral/unittest/L08/bench_opt_passes_rtl.py

# 跑 IEEE-754 / FlagGems 数值精度验收（nextafter err=0.0, isnan/isinf 逐位）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L08/test_flaggems_accuracy_and_structured_rtl.py

# 跑官方 03-matrix-multiplication.py（single-tile 57,462 cycles；multi-tile 需放宽超时）
TRITON_ALWAYS_COMPILE=1 .venv/bin/python -u -B third_party/coral/unittest/L07/test_official_matmul_rtl.py

# 手动切换流水线模式
CORAL_PIPELINE=direct     .venv/bin/python ...   # 强制直降 RVV
CORAL_PIPELINE=structured .venv/bin/python ...   # 强制结构化中端（仅限 1D 仿射核）
CORAL_PIPELINE=auto       .venv/bin/python ...   # 默认：自动预检分派，零噪音回退
```

## 第 3 步：单核正式版 v1.0 核心实测成绩单（`coral-rvv-sim` Live RTL）

| 测试项 | 标量 / 旧基线 | 默认 `CORAL_PIPELINE=auto` | 提升 / 精度 |
| --- | --- | --- | --- |
| **官方 `01-vector-add` (`N=37`)** | 标量 `1,868c` / RVV `direct` `439c` | **`199c` / `119i`**（自动 `structured`） | **`9.39×`** vs 标量 / **`2.21×`** vs `direct` |
| **`fused_chain_s` (`N=100`, 4-op 链)** | `direct` `1,476c` / `852i` | **`618c` / `294i`**（`linalg.generic 4→1`） | **`2.39×`**, `err=0.0e+00` |
| **`FlagGems [relu]` (`N=32`)** | `direct` `478c` / `315i` | **`180c` / `99i`**（自动 `structured`） | **`2.66×`**, `err=9.54e-08` |
| **官方 `03-matmul` (`16×16×16`)** | 标量 `114,051c` / `72,366i` | **`57,462c` / `42,398i`**（RVV `vfmacc.vf`） | **`1.98×`**, `max_err=0.00e+00` |
| **IEEE-754 `nextafter` / `isnan` / `isinf`** | — | Live RTL 逐项通过 | **`err=0.0e+00`** / 逐位全中 |
| **上游 `FlagOpen/FlagGems` 普查** | v1 `116/231` | **`174 / 231`（`75.3%`）** + 3 row kernel | 共 **177** 个真实上游算子 |

---

## 第 4 步：v1.0 能力边界表（清晰区分已做与不做）

| 能力域 | 状态 | 说明 |
| --- | --- | --- |
| **1D 仿射逐元素核 + 掩码尾块** | `[已验证]` | 默认 `CORAL_PIPELINE=auto` 自动走 `structured` + `CoralMidEndSliceFusionPass`（零 `malloc`/`alloca`/`copy`） |
| **归约 / 循环 / 超越函数 / `RemFOp`** | `[已验证]` | 零噪音自动回退 `direct`；35+ `libdevice` 映射 + `coral_libm.c` + `softfp_builtins.c` + `--gc-sections` |
| **单核 2D 矩阵乘（RVV 回退）** | `[已验证]` | `Block2DDotLowering.cpp` `vfmacc.vf` 实测 `03-matmul` `16×16×16` |
| **Zvt 硬件指令生成（`msetmtype`/`vtmms.tvv`/`vtfmm.tvv`）** | `[已验证]`（ELF） | [coral_zvt.S](../examples/ch07/coral_zvt.S) 零警告生成 `10,600 B` ELF，对齐官方 `zvt.c`；**RTL 在线执行需带 `--vme`/`-DZVT_ON` 的 `smoke_die_vme` 仿真器**（当前 `compiler-1` 未装 `verilator`/`bazel`/`java`，WSL 缺 `verilator`） |
| **复数 `c_*` / FP64 / 超 8 KiB ITCM 冷门特殊函数** | **硬件/类型边界（暂不做）** | RV32IMF 无 D 扩展，且片上 ITCM 固定 8 KiB |
| **多核 `coral_rt` / 显式 DMA `coral_mem`（Ch10–Ch12）** | **二期实验（延后）** | 仅保留教学设计与宿主模型验证，不属于官方单核 v1.0 范围 |

## 导航

- 零基础入门：[第 0 章：Triton IR 基础](ch00-triton-ir/README.md) · [7.0 节：Zvt 最基础入门](ch07-matrix-zvt/00-zvt-basics.md)
- 完整优化实测：[8.5 节：单核编译器进阶优化](ch08-single-core-coverage/05-single-core-optimizations.md)
- 返回：[全书总目录](../README.md)
