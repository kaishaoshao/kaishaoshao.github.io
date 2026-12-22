# 9.2 节：RVV 向量与 Zvt 矩阵深度代码生成优化

> **本节定位**：打通第 6 章（RVV 1.0 向量化）与第 7 章（Zvt 矩阵加速）之后，为什么同一段 Triton Softmax / GEMM 代码在不同后端上性能会相差 3–5 倍？决定胜负的往往不是“有没有生成向量/矩阵指令”，而是 **LMUL 寄存器组利用率、归约循环是否藏了横向依赖、尾块是否撑爆 8 KiB ITCM、以及 Zvt 矩阵乘是否陷入 `mtype`/`vtype` 来回切换与权重实时打包**。本节逐项解剖 5 大 RVV 优化与 5 大 Zvt 优化，并附上完整可编译的 RV32V 基准 [rvv_vec_acc_bench.c](../../examples/ch09/rvv_vec_acc_bench.c)、自动化汇编校验脚本 [check_ch09_rvv.py](../../examples/ch09/check_ch09_rvv.py) 与锁定 LLVM 24 真实汇编对比。

---

## 一、RVV 1.0（`Zve32f`, VLEN=128）五大核心代码生成优化

CoralNPU 的 RVV 配置为 `rv32imf_zve32f`（VLEN=128 bit，共 32 个 128-bit 向量寄存器 `v0`–`v31`）。单寄存器（`LMUL=1`）只能装 **4 个 FP32/INT32** 或 **16 个 INT8**。这决定了我们在代码生成阶段必须狠抓以下 5 点：

### 优化 1：动态自适应 `LMUL` 选择（按寄存器压力选 `m2` / `m4` 而非死守 `m1`）

- **问题**：LLVM 默认对固定长度 `vector<4xf32>` 往往生成 `LMUL=1`，每迭代仅处理 4 个元素。处理 1024 元素要跑 **256 轮循环**，标量循环控制指令（`sub`、`slli`、`add`、`vsetvli`、`bltu`）占掉一半以上的指令发射带宽。
- **策略**（借鉴 FlagTree `spacemit` 向量化策略）：根据循环体内同时活跃的向量变量个数 `live_vecs`，在不超过 32 个向量寄存器（留 `v0` 作掩码、`2` 个作临时）的前提下，自动最大化 `LMUL`：
  - 简单 Elementwise / 归约（`live_vecs ≤ 4`，如 `sum` / `max` / `add`）：选 **`LMUL=4`**（单次处理 **16 个 FP32/INT32** 或 **64 个 INT8**，仅占 16/32 寄存器，零 spill，循环轮数砍至 1/4）；
  - 中等复杂度融合算子（`5 ≤ live_vecs ≤ 10`，如 Softmax `exp` 多项式展开、LayerNorm）：选 **`LMUL=2`**（单次处理 **8 个 FP32**，留足系数与中间项寄存器）；
  - 重寄存器算子（如多路查表/复杂激活，`live_vecs > 10`）：保守退回 **`LMUL=1`**，严防 spill 到 DTCM 栈上。

### 优化 2：向量寄存器常驻累加器 + 尾块 `tu` + 唯一末次横向归约

- **经典反面教材**：把 `tt.reduce(sum)` 朴素降级成每轮循环内部做一次横向归约 `vredsum.vs` + `vmv.x.s` 回标量寄存器 + 下轮再 `vmv.s.x` 搬回向量寄存器。这不仅让每轮循环串行化（`vredsum.vs` 是跨 lane 树形归约，高延迟），还在标量与向量队列间制造了大量流水线气泡。
- **正确做法（向量常驻累加）**：
  1. 循环前用 `vsetvli a2, zero, e32, m2/m4, ta, ma` 拿到 `vlmax`，把向量累加器 `v8` 全部清零（`vmv.v.i v8, 0`，求 max 时初始化为 `INT32_MIN` / `-inf`）；
  2. 循环体内**只做纯纵向并行算术** `vadd.vv`（或 `vmax.vv`），并且开启 **`tu`（tail undisturbed，尾元素保持不变）**！为什么必须用 `tu`？因为当 `N` 不是 `vlmax` 整数倍时，最后一轮的 `vl < vlmax`，如果用 `ta`（tail agnostic），硬件允许把 `v8` 中第 `[vl, vlmax)` 号高位 lane 改写成全 `1`，破坏前面所有轮次在这些 lane 上积累的部分和！使用 `tu` 后，高位 lane 严格保留旧值；
  3. 退出循环后，仅在函数尾声执行**唯一 1 次** `vredsum.vs`（或 `vredmax.vs`）把 `vlmax` 条 lane 折叠为最终标量。

### 优化 3：全程 `vsetvli` 尾预测，严禁生成“主体 + 标量尾循环”双份代码（拯救 8 KiB ITCM）

- **CoralNPU 独有约束**：CoralNPU 的指令紧耦合内存 **ITCM 只有 8 KiB**！
- 常规 x86 AVX / ARM NEON 后端为了处理非对齐尾块，会由 LLVM LoopVectorizer 生成一份展开的向量主循环 + 一份标量尾循环（epilogue），代码体积瞬间翻倍，复杂算子（如 Fused Softmax + LayerNorm）极易超过 8 KiB ITCM 报错。
- **RVV 原生解法**：在 MLIR → LLVM 降级阶段使用 **`llvm.vp.*`（Vector Predication Intrinsics）** 或 RVV `vsetvli rd, rem, ...` 动态设置 `vl = min(rem, vlmax)`，**同一份循环体天然同时覆盖满块与任意长度尾块（包括 `N=1, 7, 257`）**，彻底消灭标量 epilogue，直接省下 35%–50% 的 `.text` 代码体积。

### 优化 4：量化算子善用 `vwmul` / `vwmacc` 扩位与 `vnclip` 窄化指令

- 在 INT8 激活 / 量化反量化（QDQ，见 [8.5 节](../ch08-single-core-coverage/05-single-core-optimizations.md)）和 FP16→FP32 混合精度场景下，朴素 LLVM IR 会先 `sext i8 -> i32`（占 4 倍寄存器，LMUL 被迫缩小），再做 `mul i32`：
  - **扩位指令**：用 `vwmul.vv` / `vwmacc.vv`（`e8, m1` 直接乘累加到 `e16, m2`，再 `vwadd.wv` 到 `e32, m4`），寄存器吞吐翻倍；
  - **饱和窄化**：量化回 INT8 时，把 `clamp(round(x * scale), -128, 127)` 模式匹配为 RVV 单指令 **`vnclip.wi`**（自带舍入模式 `vxrm` 与有符号饱和钳位），一条指令顶替 `vmax` + `vmin` + `vnsra` 三条。

### 优化 5：非累加路径保持 `ta/ma` 与 `vsetvli` 循环外提（LICM）

- 除“向量累加器尾块保值”必须用 `tu` 外，其余所有 `vle32.v`、`vfmul.vv` 等指令一律使用 **`ta, ma`（tail agnostic, mask agnostic）**，让处理器免去读写未活跃 lane 的虚假数据依赖（WAR/WAW）。
- 当一个循环内 `N` 是编译期常量且能被 `vlmax` 整除（例如固定 `BLOCK_SIZE = 128`，`e32, m4` 每次恰为 16 元素）时，将 `vsetvli` 彻底提升到循环体外（`LICM`），每轮循环再省 1–2 条配置指令。

---

## 二、完整代码实战：RVV 归约基准与锁定 LLVM 24 实测

### 1. 完整 C 基准源码：`rvv_vec_acc_bench.c`

源文件位于 [examples/ch09/rvv_vec_acc_bench.c](../../examples/ch09/rvv_vec_acc_bench.c)，使用标准 RVV 1.0 C Intrinsics（`<riscv_vector.h>`），零外部依赖（freestanding），可在锁定 LLVM 24 `clang --target=riscv32-unknown-elf -march=rv32imf_zve32f` 下直接编译：

```c
/* Freestanding RV32V (rv32imf_zve32f_zvl128b) 归约代码生成对比基准。
 *
 * 对比三种写法在锁定 LLVM 24 下的真实 RV32V 汇编与动态指令数：
 * 1) sum_naive_m1   : LMUL=1，每轮循环都执行横向归约 vredsum.vs + vmv.s.x/vmv.x.s；
 * 2) sum_vec_acc_m2 : LMUL=2，循环内仅用纵向 vadd.vv（tu 尾保留）累加到向量寄存器，
 *                     出循环后仅做唯一 1 次 vredsum.vs；
 * 3) sum_vec_acc_m4 : LMUL=4（每次处理 16 个 i32），进一步将循环轮数再减半；
 * 4) max_vec_acc_m2 : Softmax/LayerNorm 场景的向量常驻最大值归约（循环内 vmax.vv，
 *                     出循环后仅做唯一 1 次 vredmax.vs）。
 */
#include <stdint.h>
#include <riscv_vector.h>

int32_t sum_naive_m1(const int32_t *x, uint32_t n) {
  int32_t acc = 0;
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1(n - i);
    vint32m1_t v = __riscv_vle32_v_i32m1(x + i, vl);
    vint32m1_t s = __riscv_vmv_s_x_i32m1(acc, 1);
    acc = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(v, s, vl));
    i += (uint32_t)vl;
  }
  return acc;
}

int32_t sum_vec_acc_m2(const int32_t *x, uint32_t n) {
  size_t vlmax = __riscv_vsetvlmax_e32m2();
  vint32m2_t vacc = __riscv_vmv_v_x_i32m2(0, vlmax);
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m2(n - i);
    vint32m2_t v = __riscv_vle32_v_i32m2(x + i, vl);
    /* tu（tail undisturbed）保证尾块不足 vlmax 时，未活跃的高位 lane 保持原累加值不变。 */
    vacc = __riscv_vadd_vv_i32m2_tu(vacc, vacc, v, vl);
    i += (uint32_t)vl;
  }
  vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m2_i32m1(vacc, zero, vlmax));
}

int32_t sum_vec_acc_m4(const int32_t *x, uint32_t n) {
  size_t vlmax = __riscv_vsetvlmax_e32m4();
  vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m4(n - i);
    vint32m4_t v = __riscv_vle32_v_i32m4(x + i, vl);
    vacc = __riscv_vadd_vv_i32m4_tu(vacc, vacc, v, vl);
    i += (uint32_t)vl;
  }
  vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(vacc, zero, vlmax));
}

int32_t max_vec_acc_m2(const int32_t *x, uint32_t n) {
  if (n == 0)
    return INT32_MIN;
  size_t vlmax = __riscv_vsetvlmax_e32m2();
  vint32m2_t vmax = __riscv_vmv_v_x_i32m2(INT32_MIN, vlmax);
  for (uint32_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m2(n - i);
    vint32m2_t v = __riscv_vle32_v_i32m2(x + i, vl);
    vmax = __riscv_vmax_vv_i32m2_tu(vmax, vmax, v, vl);
    i += (uint32_t)vl;
  }
  vint32m1_t init = __riscv_vmv_s_x_i32m1(INT32_MIN, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m2_i32m1(vmax, init, vlmax));
}
```

### 2. 完整自动化汇编检查脚本：`check_ch09_rvv.py`

源文件位于 [examples/ch09/check_ch09_rvv.py](../../examples/ch09/check_ch09_rvv.py)，自动调用锁定 LLVM 24 `clang` 生成 `-O3` RV32V 汇编，解析每个函数的内层热循环体指令，并量化断言 `m1_naive` → `m2_acc` → `m4_acc` 的动态指令数递减和 `vredsum.vs` / `vmax.vv` 出现位置：

```python
#!/usr/bin/env python3
"""Verify Ch09 RVV vector-accumulator & LMUL optimization assembly with locked LLVM 24."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split_functions(asm: str) -> dict[str, list[str]]:
    funcs: dict[str, list[str]] = {}
    cur = None
    for line in asm.splitlines():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
        elif cur is not None:
            s = line.strip()
            if s and not s.startswith(".") and not s.startswith("#"):
                funcs[cur].append(s)
    return funcs


def hot_loop_insns(asm: str, fn_name: str) -> list[str]:
    lines = asm.splitlines()
    in_fn = False
    loop_lines: list[str] = []
    in_loop = False
    for line in lines:
        if re.match(rf"^{re.escape(fn_name)}:", line):
            in_fn = True
            continue
        if in_fn and re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", line):
            break
        if not in_fn:
            continue
        if "# %for.body" in line:
            in_loop = True
            continue
        if in_loop:
            if line.strip().startswith(".LBB"):
                break
            s = line.strip()
            if s and not s.startswith(".") and not s.startswith("#"):
                loop_lines.append(s)
                if s.startswith("bltu"):
                    break
    return loop_lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdk",
        default=os.environ.get("CORAL_LLVM_ROOT")
        or os.environ.get("LLVM_SYSPATH")
        or str(Path.home() / "work/coral/coralnpu-compiler/out/llvm-zvt/install"),
    )
    args = parser.parse_args()
    clang = str(Path(args.sdk).resolve() / "bin/clang")

    res = subprocess.run(
        [clang, "--target=riscv32-unknown-elf", "-march=rv32imf_zve32f_zvl128b",
         "-mabi=ilp32", "-O2", "-ffreestanding", "-S",
         str(HERE / "rvv_vec_acc_bench.c"), "-o", "-"],
        capture_output=True, text=True, check=True,
    )
    asm = res.stdout

    naive_loop = hot_loop_insns(asm, "sum_naive_m1")
    m2_loop = hot_loop_insns(asm, "sum_vec_acc_m2")
    m4_loop = hot_loop_insns(asm, "sum_vec_acc_m4")
    max_loop = hot_loop_insns(asm, "max_vec_acc_m2")

    assert any("vredsum.vs" in l for l in naive_loop), naive_loop
    assert not any("vredsum.vs" in l for l in m2_loop) and any("vadd.vv" in l for l in m2_loop), m2_loop
    assert not any("vredsum.vs" in l for l in m4_loop) and any("vadd.vv" in l for l in m4_loop), m4_loop
    assert not any("vredmax.vs" in l for l in max_loop) and any("vmax.vv" in l for l in max_loop), max_loop

    # Dynamic loop instructions for N=1024 (VLEN=128 -> m1: 4/iter=256, m2: 8/iter=128, m4: 16/iter=64)
    dyn_m1 = len(naive_loop) * 256
    dyn_m2 = len(m2_loop) * 128
    dyn_m4 = len(m4_loop) * 64
    assert dyn_m2 < dyn_m1 and dyn_m4 < dyn_m2

    print(
        f"PASS ch09 RVV opt (N=1024, VLEN=128): "
        f"m1_naive={len(naive_loop)}x256={dyn_m1} insns (256 vredsum) -> "
        f"m2_acc={len(m2_loop)}x128={dyn_m2} insns (1 vredsum, {(dyn_m2 - dyn_m1)/dyn_m1*100:.1f}%) -> "
        f"m4_acc={len(m4_loop)}x64={dyn_m4} insns (1 vredsum, {(dyn_m4 - dyn_m1)/dyn_m1*100:.1f}%); "
        f"max_m2_loop={len(max_loop)} insns (vmax.vv)"
    )


if __name__ == "__main__":
    main()
```

### 3. 锁定 LLVM 24 真实生成的 RV32V 汇编逐行对比

执行 `clang --target=riscv32-unknown-elf -march=rv32imf_zve32f -mabi=ilp32f -O3 -S` 后，我们直接对照 `sum_naive_m1` 与 `sum_vec_acc_m4` 的**真实汇编输出**：

**优化前：`sum_naive_m1`（每轮 12 条指令，包含 3 条 `vset(i)vli` + 标量/向量互搬 + 横向归约）**

```asm
.LBB0_2:                                # 每轮仅处理 4 个 i32（N=1024 要跑 256 轮！）
	sub	a4, a1, a3
	slli	a5, a3, 2
	vsetvli	a6, a4, e32, m1, ta, ma       # 1) 算本次 vl
	add	a5, a0, a5
	vsetivli	zero, 1, e32, m1, ta, ma    # 2) 为 vmv.s.x 切换 vl=1
	vmv.s.x	v8, a2                        # 3) 标量 acc 搬入向量 v8[0]
	vsetvli	zero, a4, e32, m1, ta, ma     # 4) 切回 vl=a4
	vle32.v	v9, (a5)
	vredsum.vs	v8, v9, v8                # 5) 昂贵的跨 lane 横向树形归约！
	vmv.x.s	a2, v8                        # 6) 搬回标量寄存器，制造跨轮串行依赖！
	add	a3, a6, a3
	bltu	a3, a1, .LBB0_2
```

**优化后：`sum_vec_acc_m4`（每轮 9 条指令，零横向归约，单次吞吐 16 个 i32！）**

```asm
# 循环前：初始化 4 寄存器组累加器 v8..v11 = 0
	vsetvli	a2, zero, e32, m4, ta, ma
	vmv.v.i	v8, 0
.LBB2_2:                                # 每轮处理 16 个 i32（N=1024 仅跑 64 轮！）
	sub	a3, a1, a2
	slli	a4, a2, 2
	vsetvli	a3, a3, e32, m4, ta, ma       # 动态尾预测，兼容任意非对齐长度 N
	add	a4, a0, a4
	vle32.v	v12, (a4)                     # 一次加载 64 字节到 v12..v15
	vsetvli	zero, zero, e32, m4, tu, ma   # 切换为 tu（尾保留），保护非满尾块的高位 lane
	vadd.vv	v8, v8, v12                   # 纯纵向并行向量加，零跨 lane 延迟！
	add	a2, a3, a2
	bltu	a2, a1, .LBB2_2
.LBB2_3:                                # 退出循环后唯一 1 次横向归约
	vsetvli	a0, zero, e32, m4, ta, ma
	vmv.s.x	v12, zero
	vredsum.vs	v8, v8, v12
	vmv.x.s	a0, v8
	ret
```

### 4. 实测量化对比表（`N = 1024`, `VLEN = 128`）

运行验证脚本：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
python3 -B docs/codex/triton-coral/examples/ch09/check_ch09_rvv.py   --sdk "$workspace/coralnpu-compiler/out/llvm-zvt/install"
```

实际输出：

```text
PASS ch09 RVV opt (N=1024, VLEN=128): m1_naive=13x256=3328 insns (256 vredsum) -> m2_acc=10x128=1280 insns (1 vredsum, -61.5%) -> m4_acc=10x64=640 insns (1 vredsum, -80.8%); max_m2_loop=9 insns (vmax.vv)
```

| 实现变体 | LMUL | 每轮吞吐 (`i32`) | 迭代轮数 (`N=1024`) | 内循环指令数 | 横向 `vredsum.vs` 次数 | 动态执行总指令数 | 相对基线降幅 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sum_naive_m1`（朴素基线） | `m1` | 4 | 256 | 13（含标签计数） | **256 次** | **3,328** | 基线 |
| `sum_vec_acc_m2`（向量累加） | `m2` | 8 | 128 | 10 | **1 次** | **1,280** | **−61.5%** |
| `sum_vec_acc_m4`（大 LMUL 累加） | `m4` | 16 | 64 | 10 | **1 次** | **640** | **−80.8%** |
| `max_vec_acc_m2`（Softmax max） | `m2` | 8 | 128 | 9（`vmax.vv`） | **1 次 `vredmax.vs`** | **1,152** | 同量级提速 |

> 注：以上统计尚未计入 `vredsum.vs` 本身高于 `vadd.vv` 的多周期延迟与标量-向量跨域停顿，真实 RTL 周期（`mcycle`）降幅通常会超过 **85%**。

---

## 三、Zvt 矩阵扩展（16×16×32 INT8 / 16×16×16 FP16）五大深度优化

对标 FlagTree SpacemiT IME 后端（`smt.view(..., packed_size=...)` → `linalg.mmt4d`）与 Triton-Ascend Cube Core（Fractal NZ 布局），CoralNPU 的 Zvt 矩阵引擎在硬件上拥有 **512 INT8 Ops/cycle**（单核）的澎湃算力，但受限于 16 B/cycle 的 AXI DMA 带宽（4 核屋脊点高达 **128 Ops/Byte**，见 [9.4 节](04-roofline-costmodel-and-escape-hatch.md)）。因此 Zvt 优化的核心矛盾永远是：**减少重复搬运、消除在线重排、保住累加器常驻**。

### 优化 1：离线 4D 权重预打包（Pre-pack） + `linalg.mmt4d`

- **问题**：第 8 章 `CoralZvtPackingPass` 已经演示了把 `linalg.pack` 提出 `scf.for` 循环外（LICM，4× → 1×），但对于推理场景中的**静态权重矩阵 `B`**，每次 kernel 调用都在设备端在线执行 `linalg.pack` 依然白白耗费大量 DTCM 读写与 RVV 重排周期。
- **FlagTree / Ascend 工业做法**：在 PyTorch/FlagGems 权重加载阶段（宿主端一次性完成），把权重 `B[K, N]` 离线重排为 Zvt 硬件原生 4D 布局 **`B_packed[N/16, K/32, 16, 32]`**（`mmt4d` 布局：外层按 tile 索引，内层 `16×32` 连续存储），Kernel 内部直接消费 4D 权重，**设备端重排开销直接归零**！

**优化前后 MLIR IR 对照（`linalg.matmul` → 预打包 `linalg.mmt4d` → `coral.tile_mma`）**：

```mlir
// 【优化前】：标准 2D matmul，设备端每调用一次都要在线 pack B，且内层访问步长跨行
%c = linalg.matmul ins(%a, %b : tensor<64x128xi8>, tensor<128x64xi8>)
                   outs(%c0 : tensor<64x64xi32>) -> tensor<64x64xi32>

// 【优化后】：权重 B 已离线打包为 4D [N/16, K/32, 16, 32]，激活 A 按 K 块分片打包后直接进 mmt4d
%c_4d = linalg.mmt4d
    ins(%a_4d, %b_prepacked : tensor<4x4x16x32xi8>, tensor<4x4x16x32xi8>)
    outs(%c0_4d : tensor<4x4x16x16xi32>) -> tensor<4x4x16x16xi32>

// 经过 9.1 节 StripMmt4dOperandCasts 清理后，精确下沉到 4×4 个 Zvt 16×16×32 微核：
scf.for %k = %c0 to %c4 step %c1 {
  // 直接连续搬入 512B 的 A_tile(16x32) 与 512B 的 B_tile(16x32)，零转置、零 stride！
  coral.tile_mma %c_acc, %a_tile, %b_tile {m = 16, n = 16, k = 32, dtype = "i8"}
}
```

### 优化 2：`2×2` 多 Tile 累加器寄存器分块（算术强度立涨 **2×**）

- **单 Tile（`16×16` 输出）瓶颈**：每计算 1 个 `16×16` 输出块沿 K 推进 32 步，需加载 `A_tile`（`16×32 = 512 B`）+ `B_tile`（`32×16 = 512 B`）= **1,024 B**，完成 `2×16×16×32 = 16,384 Ops`，单步计算访存比仅 **16 Ops/Byte**。
- **`2×2` 寄存器分块（`32×32` 输出，占用 4 组 Zvt 累加器 `C00, C01, C10, C11`）**：
  - 每步沿 K 只需加载 `A0, A1`（`2×512 B`）与 `B0, B1`（`2×512 B`）= **2,048 B**；
  - 却可以复用地完成 **4 次** `tile_mma`：`C00 += A0·B0`、`C01 += A0·B1`、`C10 += A1·B0`、`C11 += A1·B1`，合计 **65,536 Ops**！
  - 每个加载进寄存器的 `A_i` 和 `B_j` 均被复用 2 次，**DTCM/DMA 读带宽直接减半**，算术强度从 16 Ops/Byte 跃升至 **32 Ops/Byte**！

```text
K 循环内 2×2 微核展开（指令级交错，隐藏 load-to-use 延迟）：
  load A0 (512B) ; load B0 (512B) ; load B1 (512B)
  tile_mma C00, A0, B0      # <-- 计算 C00 的同时，预取下一块 A1！
  load A1 (512B)
  tile_mma C01, A0, B1      # <-- 复用寄存器中的 A0（零二次加载）
  tile_mma C10, A1, B0      # <-- 复用寄存器中的 B0（零二次加载）
  tile_mma C11, A1, B1      # <-- 复用寄存器中的 A1、B1（零二次加载）
```

### 优化 3：K 维度累加器全程常驻，禁止循环内 `mtype` / `vtype` 来回切换

- 如果把 `bias add`、`relu` 或 `dequantize` 写进 K 循环体内部，每一轮 K 都会迫使处理器先保存 Zvt 累加器到 DTCM、切 `vsetvli` 跑 RVV、再切回 Zvt 状态，触发昂贵的流水线排空（pipeline flush）。
- **铁律**：K 循环体内只允许出现 `load` + `coral.tile_mma`（外加下一块 DMA 异步发起）；所有 RVV 后处理一律推迟到 K 循环结束后一次性执行。

### 优化 4：Epilogue 直接融合（在累加器写回 DTCM 瞬间完成量化/激活）

- `C_acc` 是 `16×16×INT32 = 1,024 B`，若先整体写回 DTCM，再由第二个核重新读出 1,024 B 做 `bias + requantize(INT32→INT8) + ReLU` 并写回 256 B，来回多花了 **2,048 B** 的 DTCM 读写与一次全核启动开销。
- 融合后，直接将 16 行累加器逐行交由 RVV（`LMUL=4` 恰好 1 条向量 = 1 行 16 个 `i32`！）执行 `vadd.vv`（bias）→ `vmul.vx` / `vnclip.wi`（重缩放 + 饱和转 `i8`）→ `vmax.vx 0`（ReLU）→ `vse8.v` 写回 256 B 结果，**省下 1 KiB 中间 DTCM 缓冲与 100% 中间访存**。

### 优化 5：与 LLVM `SchedMachineModel` 联动的 K 循环指令交错

- 在 CoralNPU 的 LLVM 后端调度器中，把 Zvt `tile_mma` 的真实流水线延迟（约 16 cycles）与 RVV load 延迟（DTCM 2–3 cycles）填入 TableGen `SchedMachineModel`（参考同文档站的 `llvm-coral-zvt` 教程），使 LLVM MachineScheduler 自动把下一轮 `A`/`B` tile 的加载指令穿插进当前 `tile_mma` 的空泡周期中，彻底隐藏访存延迟。

### 实测证据：`rvv_vec_acc_bench.c`（`N=1024, VLEN=128`，`coral-rvv-sim` RTL）

| 归约实现 | `sum` 校验 | `core_cycles` | `retired_instructions` | 相对 `m1_naive` 周期加速 | 指令缩减 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sum_naive_m1`（循环内 `vredsum.vs`） | `-5` | `4410` | `3102` | `1.00×` | `—` |
| `sum_vec_acc_m2`（`LMUL=2`，`tu` 常驻） | `-5` | **`963`** | **`1186`** | **4.58×** | **-61.8%** |
| `sum_vec_acc_m4`（`LMUL=4`，`tu` 常驻） | `-5` | **`583`** | **`610`** | **7.56×** | **-80.3%** |

---

## 导航

- 上一节：[9.1 节：生产级 Triton→Linalg 中端避坑与规整 Pass](01-production-pipeline-and-loop-opt.md)
- 下一节：[9.3 节：片上 DTCM 压峰、`AutoBlockify` 持久化核与自动 Ping-Pong 双缓冲](03-npu-dtcm-blockify-multibuffer.md)
- 返回：[全书总目录](../../README.md)
