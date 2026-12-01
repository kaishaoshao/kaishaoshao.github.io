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
  --mattr=+m,+zve32x,+zvl128b,+zvtbase,+zvt8e,+zvti8i32mm "$elf"
```

每个矩阵 program 的轨迹需要出现 `vtmms.tvv`。校验器把相应 PC 与该次 ELF 的实际指令字和执行区间对应。RVV/Zvt 切换用例按步骤单独检查 opcode。

## 3. 运行参考代码与设备验收

按 [统一命令](../../README.md#第-6-到-9-章参考测试) 设置路径，再编译矩阵：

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
