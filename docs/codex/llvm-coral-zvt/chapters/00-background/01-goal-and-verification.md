# L00.1 目标、四个真实缺口与四层验收边界

## 1. 现场问题（Symptom）：补丁离“可用芯片工具链”还差多远？

拿到 CoralNPU 的 `llvm-project-0001-add-zvt-support.patch`（9 文件、824 行）并编译完成后，很多人会误以为“LLVM 已经支持 Coral Zvt 了”。但只要按真实工程流跑四条命令，就会立刻撞上四堵墙：

```text
# 墙 1：没有 Target 身份（-mcpu 不认识）
$ llvm-mc -triple=riscv32 -mcpu=coral-rv32
'coral-rv32' is not a recognized processor for this target (ignoring processor)

$ llc -mtriple=riscv32 -mcpu=help 2>&1 | grep coral-rv32
（无任何输出）

# 墙 2：反汇编闭环断裂（若只应用原始 9 文件补丁）
$ llvm-mc -triple=riscv32 -mattr=+zvtbase,+zvti8i32mm -filetype=obj zvt.s -o zvt.o
$ llvm-objdump -d --mattr=+zvtbase,+zvti8i32mm zvt.o
（因为 RISCVDisassembler.cpp 未挂接 DecoderTableZvt32，无法解码 Zvt 机器码）

# 墙 3：中端/后端语义与状态机漏洞
# 3a. opt -passes=gvn 遇到 vtmv.v.t -> vtmms -> vtmv.v.t 会静默折叠成 0（Ch01.4 实测）
# 3b. 普通 RVV vadd.vv 混入 msetmtype..vtmms 区间时，InsertVSETVLI 会插入破坏状态的 vsetvli（Ch05.2 实测）

# 墙 4：调度模型缺失，llvm-mca 连第一条指令都过不去
$ llvm-mca -mtriple=riscv32 -mcpu=generic-rv32 \
    -mattr=+zvtbase,+zvt8e,+zvti8i32mm examples/zvt.s
error: unable to resolve scheduling class for write variant., use -skip-unsupported-instructions=lack-sched to ignore these on the input.
note: instruction: 	msetmtype	a0, a1
```

这四堵墙不是学术假设，而是任何自研 AI 芯片把“指令编码补丁”推进到“量产编译器后端”必经的四道关卡。

## 2. 底层原理（Under the Hood）：四个演进阶段与能力矩阵

在 LLVM 后端工程里，一个新扩展的成熟度可以分为四个清晰台阶：

| 阶段 | 核心能力 | 对应 LLVM 子系统 | 典型盲区 |
| --- | --- | --- | --- |
| **Stage A（指令补丁）** | 汇编器认识助记符，ISel 能选出基本指令 | `RISCVInstrInfo*.td`、`RISCVISelDAGToDAG` | 无 `-mcpu`、无反汇编表、无调度类、隐藏副作用漏洞 |
| **Stage B（Target 身份）** | `-mcpu=coral-rv32` 打包 ISA/Feature/ABI/ELF 属性 | `RISCVFeatures.td`、`RISCVProcessors.td`、Clang Driver | 调度仍回退默认，MachineScheduler 瞎排 |
| **Stage C（正确性闭环）** | 中端优化不误删、RA 不破坏物理寄存器、VSETVLI 不破坏活跃区段 | `Intrinsics*.td`、`MachineVerifier`、`RISCVInsertVSETVLI`、Hazard Pass | 正确但流水线冒泡严重 |
| **Stage D（性能与回归）** | 调度模型驱动 `MachineScheduler` 与 `llvm-mca`，全量 lit 门禁零回归 | `RISCVSched*.td`、`ScheduleDAGMI`、`llvm-lit` + RTL 校准 | 需随硬件版本迭代校准周期数 |

本教程覆盖完整的 **Stage A → Stage D**。

## 3. 四层验收边界：什么能证明，什么不能证明

编译器验证最忌讳“拿低层通过当成高层正确”。全书严格遵守以下四层验收边界：

| 验证层 | 使用工具 | 它能证明什么 | 它**绝对不能**证明什么 |
| --- | --- | --- | --- |
| **L1 MC 层** | `llvm-mc`、`llvm-objdump` | 汇编语法、Feature 谓词正负例、32-bit 编码/解码字节稳定 | 编译器能不能从 IR 选出这条指令 |
| **L2 IR/CodeGen 层** | `opt`、`llc -verify-machineinstrs` | GVN/DCE 不误删、类型合法化、ISel 选出正确 Pseudo、RA/MIR 合法、VSETVLI 状态正确 | 硬件执行周期或吞吐 |
| **L3 调度/微架构层** | `llc -debug-only=machine-scheduler`、`llvm-mca -timeline` | 每条指令有调度类、资源压力与理论流水线气泡趋势符合模型假设 | 真实 RTL 周期数（未校准前只是自洽假设） |
| **L4 仿真/硬件层** | QEMU / CoralNPU RTL 仿真器 / 硅片 | 真实数值精度、内存一致性、真实硬件周期 | （本教程在 Ch07.3 给出校准闭环接口，不内置 RTL 仿真环境） |

## 4. 可观测验证（Observe）：确认本机工具链基线

在开始任何修改前，先用下面一组命令确认你的 LLVM 24 构建环境齐全：

```bash
export LLVM_BUILD="${LLVM_BUILD:-$HOME/work/coral/coralnpu-compiler/out/llvm-zvt/build}"  # 实测机为 /home/compiler-1/work/coral/...，按需覆盖
export BIN="$LLVM_BUILD/bin"

# 1. 工具版本与断言状态（建议开启 Assertions，否则很多非法 MIR/DAG 不会立刻暴露）
"$BIN/llc" --version | head -n 4

# 2. 验证 Zvt feature 已被编译进 Subtarget 表（注意输出在 stderr）
"$BIN/llc" -mtriple=riscv32 -mattr=help 2>&1 | grep zvt

# 3. 验证 llvm-lit 可用
"$BIN/llvm-lit" --version
```

期望在 feature 列表中看到 8 个 `zvt*` 开关：`zvtbase`、`zvt8e`、`zvt16e`、`zvt64e`、`zvti8i32mm`、`zvtf8f32mm`、`zvtf16f32mm`、`zvtf32f32mm`。

## 5. 刻意破坏实验（Break-It Lab）：为什么 `llc -mcpu=help | grep` 会悄悄失败？

试试运行下面两条命令并查看退出码 `$?`：

```bash
"$BIN/llc" -mtriple=riscv32 -mcpu=help | grep generic-rv32 ; echo "rc=$?"
"$BIN/llc" -mtriple=riscv32 -mcpu=help 2>&1 | grep generic-rv32 ; echo "rc=$?"
```

- 第一条会打印整页帮助信息，但 `grep` 什么也没匹配到并返回 `rc=1`——因为 LLVM 的 `SubtargetFeatures` 帮助文本默认打印到 **`stderr`**，而不是 `stdout`！
- 在写 CI 校验脚本（配合 `set -euo pipefail`）时，漏掉 `2>&1` 会导致脚本误报失败。这是写编译器自动化门禁最常踩的第一个小坑。

## 6. 进阶思考（Deep Dive）

1. 为什么在开发期强烈建议打开 `-DLLVM_ENABLE_ASSERTIONS=ON`？如果在 Release-without-asserts 构建上跑 Zvt CodeGen，哪些 `assert(Op1.getValueType() == MVT::nxv8f32)` 会变成静默错误代码？
2. 为什么补丁作者最初只实现了 Stage A，而把 `-mcpu` 和 `SchedMachineModel` 留给下游？在多代硬件（如 Coral v1 / v2）演进时，把 ISA 扩展（`RISCVFeatures.td`）与具体微架构（`RISCVProcessors.td` + `RISCVSched*.td`）解耦有什么好处？

下一步：建立 Zvt 硬件状态机模型 → [L00.2 Zvt 硬件状态机](02-zvt-hardware.md)。
