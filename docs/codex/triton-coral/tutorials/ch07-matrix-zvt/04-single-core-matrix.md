# 7.4 节：验收 core0 矩阵、尾块与指令状态

## 1. 目标

`S8-04` 在 core0 完成 INT8→INT32 矩阵的数值、资源和真实指令验收。A/B/C 位于共享 SRAM，DTCM 或寄存器用于本地打包和累加。初版采用 M/N 独立输出 tile，K 在同一 program 内累加。

## 2. 实现顺序

1. 校验正常 `min_dot_size` 路径的 TTIR。用同一份源码的逐元素宽位参考比较合法矩阵输出与写回范围。
2. 在编译及装载记录里核对 ITCM 文本、栈、参数区及 DTCM scratch。尾块允许依法补零，C 的 padding 和保护区保持初值。
3. 先跑固定对齐块和尾块，再在同一次模拟器或设备会话顺序提交 `reduce_sum(37) → matmul_i8 → reduce_sum(19)`。记录各步 `session_id`、递增的 `submission_seq`、实际执行区间及 RVV/Zvt 事件，核对切换后的向量和矩阵状态。

为每步保留带指令原始字的反汇编。例如当前 INT8 Zvt SDK 可用下面的命令解码。`elf` 指本次提交给 core0 的矩阵镜像。

```bash
"$(dirname "$CORAL_FILECHECK")/llvm-objdump" -d \
  --mattr=+m,+f,+zve32f,+zvl128b,+zvtbase,+zvt8e,+zvti8i32mm "$elf"
```

每个矩阵 program 的轨迹需要出现 `vtmms.tvv`。校验器把相应 PC 与该次 ELF 的实际指令字和执行区间对应。RVV/Zvt 切换用例按步骤单独检查 opcode。

## 3. 运行参考代码与设备验收

按 [统一命令](../../README.md#第-6-到-10-章参考测试) 设置路径，再编译矩阵：

```bash
"$py" -B "$examples/ch07/run.py" --sdk "$sdk" --coralnpu "$workspace/coralnpu" --out "$out"
```

预期看到两组矩阵参考通过，并生成 `matmul-zvt.elf`、`zvt.dis`、栈占用报告与 `summary.json`。参考数值是在宿主执行 K-major 打包与 C 端叶函数验证的。ELF 的 Zvt 指令已由 SDK 实际编码和反汇编，Zvt 在 Coral 上的执行与状态切换由下列设备门禁继续核对。脚本要求芯片仓库包含 `f9ab975c`。


```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S8 \
  --case S8.dot.16x16x32.mask1 --case S8.dot.17x19x35.mask1 \
  --case S8.dot.16x16x32.mask1.jit --case S8.dot.17x19x35.mask1.jit --case S8.state-reload --case S8.state-reload.jit \
  --case S8.reject-v2 --case S8.bad-tile --adapter "$CORAL_ADAPTER" --output "$CORAL_TEST_OUT/s8-matrix"
```

| 用例 | 重点 |
| --- | --- |
| `16×16×32` 与 `17×19×35` | 形状、stride、尾块、写回和真实 Zvt 轨迹，结果对照独立参考。 |
| `S8.state-reload` | 先后两次归约使用不同长度，逐步核对 RVV、Zvt、RVV 及同会话身份。 |
| `S8.reject-v2` | 六个运行时标量超出 ABI v2 槽位，启动前报容量错误。 |
| `S8.bad-tile` | `BK=16` 违反本目标的 INT8 tile 下界，编译阶段报形状错误。 |

单核结果接到 [ch08 累计验收](../ch08-single-core-coverage/02-single-core-acceptance.md)。后续共享 SRAM 多核和四核分层章沿用同一个矩阵 kernel。

## 3.5 在你的 `triton-coral` 仓库中注册 `Coral` 方言与 `CoralTilePass`

在自己动手把第 7 章落地到 `triton-coral` 仓库时，需要新增方言目录并把两阶段降级接入 `libtriton.so`：

```text
third_party/coral/
├── include/Dialect/Coral/
│   ├── CMakeLists.txt        # add_mlir_dialect(Coral coral)
│   ├── Coral.td              # examples/ch07/Coral.td (定义 coral.tile_mma)
│   └── Coral.h               # examples/ch07/Coral.h
├── lib/Dialect/Coral/
│   ├── CMakeLists.txt        # add_triton_library(CoralDialect Coral.cpp ...)
│   └── Coral.cpp             # examples/ch07/Coral.cpp
└── lib/TritonCoralToLLVM/
    ├── LowerCoralTile.h      # examples/ch07/LowerCoralTile.h
    ├── LowerCoralTile.cpp    # examples/ch07/LowerCoralTile.cpp
    └── CoralTilePass.cpp     # 薄包装 Pass：调用 populateLowerCoralTilePatterns()
```

接入检查清单：
1. **`triton_coral.cc` 注册方言与 Pass**：在 `coral.load_dialects(context)` 中加载 `mlir::coral::CoralDialect`（并在 `CoralBackend.load_dialects(context)` 中调用它），再暴露 `coral.passes.add_coral_tile_lowering(pm)`。
2. **静态叶函数链接**：将 `examples/ch07/MatrixDescriptor.h`、`examples/ch07/matmul.c` 与 [8.4 节](../ch08-single-core-coverage/04-fp16-dot-and-attention.md) 的 `HalfMatmul.c` 放入 `backend/runtime/`，按目标精度链接 `_mlir_ciface_coral_accumulate_i8`（Zvt INT8 `16×16×32`）或 `_mlir_ciface_coral_accumulate_f16`（FP16 `16×16×16`）。
3. **零依赖方言自检（不依赖 `triton-coral` 编译状态）**：直接运行 [examples/ch07/check_coral_dialect.py](../../examples/ch07/check_coral_dialect.py)，验证 `mlir-tblgen` 生成 `.inc` 与全部 C++ 文件零报错编译：

```bash
python3 -B docs/codex/triton-coral/examples/ch07/check_coral_dialect.py \
  --sdk "${CORAL_LLVM_ROOT:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/install}" \
  --out /tmp/coral-ch07-dialect
```

预期输出：`PASS coral compute dialect and tile_mma lowering (TableGen + C++ objects)`。

### `17×19×35` 尾块补零与状态守恒核对表

| 检查维度 | 对齐块（`16×16×32`） | 尾块（`17×19×35`） |
| --- | --- | --- |
| M / N / K 切分数 | `1 × 1 × 1`（1 个 tile） | `2 × 2 × 2`（4 个输出 tile，每个沿 K 累加 2 轮） |
| K 尾块打包补零 | 无需补零 | 第 2 轮 K 仅有效 `35 - 32 = 3` 列，打包缓冲其余 29 列清零 |
| 输出写回保护 | 精准写回 `16×16` i32 | `row >= 17` 或 `col >= 19` 禁止写回；尾哨兵字保持初值 |
| 状态切换（`S8.state-reload`） | 单次 Zvt 调用 | `RVV(37) → Zvt matmul → RVV(19)` 切换后 `vtype` / `mtype` / `mstatus` 零串扰 |

## 4. 编译新增 C++ 和验证 MemRef 调用

在教程仓库根目录运行：

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
sdk="$workspace/coralnpu-compiler/out/llvm-zvt/install"
triton="$workspace/triton-coral"
"$triton/.venv/bin/python" -B docs/codex/triton-coral/examples/ch07/run.py \
  --sdk "$sdk" --triton "$triton" --coralnpu "$workspace/coralnpu" \
  --out "$(mktemp -d /tmp/coral-dot-XXXXXX)"
```

`--triton` 同时编译检查两个原生 C++ pattern。脚本用 [matmul-link.mlir](../../examples/ch07/matmul-link.mlir) 通过标准 Func-to-LLVM 生成真实 RV32 调用，链接 C wrapper 和 Zvt 微内核，预期输出 `PASS RV32 index32 MemRef calls linked to INT8 Zvt and FP16 software leaves`。原始 `tl.dot` 的 TTIR、宿主数值和 Zvt ELF 的编码也分别检查。把 pattern 注册进后端后，正式测试仍须从实际 `tl.dot` 一次编译得到该调用，再上设备验证。

完成单核矩阵验收后，进入第 8 章补齐单核类型与算子覆盖：[8.1 节：补齐单核类型、数学库（coral_libm / libdevice）与核心算子](../ch08-single-core-coverage/01-type-op-extension.md)。

## 当前双路径验收快照（`compiler-1 @ 68e6bb7ba2`）

- **路径 A（默认 `coral-rvv-sim`，未开 `-DZVT_ON`）**：通过 `Block2DDotLowering.cpp` 的 RVV `vfmacc.vf` 外积累加已跑通官方 `03-matrix-multiplication.py` `16×16×16`（`CORAL_ENABLE_RVV=1`，`cycles=57,462, insns=42,398, max_err=0.00e+00`，标量基线 `114,051` cycles → **`1.98×`**）。
- **路径 B（锁定 `llvm-zvt` 真实 Zvt 硬件 ELF）**：通过 [coral_zvt.S](../../examples/ch07/coral_zvt.S) + [coral_zvt_host.c](../../examples/ch07/coral_zvt_host.c) + [LowerCoralTile.cpp](../../examples/ch07/LowerCoralTile.cpp) 与 [test_zvt_codegen_e2e.py](../../examples/ch07/test_zvt_codegen_e2e.py) 达成 **3/3 PASS**（零警告编出 `10,600 B` RV32+Zvt ELF，全部 10 条 Zvt/RVV 操作码校验通过，主机 K-major `i8`/`f32` 参考 `diff=0`）。在带 `-DZVT_ON` 的 Verilator 目标（`//experiments/multicore:smoke_die_vme`）上实跑步骤见 [7.0 节](00-zvt-basics.md#9-进阶如何在官方-coralnpu-里编出带-zvt-的-verilator-仿真器)。

---

## 导航

- 上一节：[7.3 节：按固定 SDK 生成可执行的 Zvt 指令](03-zvt-instruction-gen.md)
- 下一章：[第 8 章：补齐单核语法与累计验收](../ch08-single-core-coverage/README.md)
- 返回本章：[本章目录](README.md)
- 返回：[全书总目录](../../README.md)

> **更新（`a340cda660`）**：`CORAL_ENABLE_ZVT=1` 已将 `createLinalgToCoralTilePass()` → `createCoralTileToDeviceCallPass()`、Zvt `-march` 与 `coral_zvt.S` / `coral_zvt_host.c` 正式串联进 `backend/compiler.py` 与 `triton_coral.cc`；`L07/test_zvt_codegen_e2e.py` 已 **5/5 PASS**（默认 `CORAL_ENABLE_ZVT=0` 保持 `coral-rvv-sim` RVV 矩阵乘与全部回归不变）。
