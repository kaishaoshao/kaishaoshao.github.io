# L06.1 `MachineScheduler` 原理：`ScheduleDAGMI`、`SUnit` 与 `MicroOpBufferSize`

## 1. 现场问题（Symptom）：没有调度模型时，`llvm-mca` 直接罢工，`MachineScheduler` 只能盲排

在挂载 `CoralZvtModel` 之前，对 `examples/zvt.s` 运行 `llvm-mca`：

```bash
llvm-mca -mtriple=riscv32 -mcpu=generic-rv32 \
  -mattr=+zvtbase,+zvt8e,+zvti8i32mm examples/zvt.s
```

实测报错：

```text
error: unable to resolve scheduling class for write variant., use -skip-unsupported-instructions=lack-sched to ignore these on the input.
note: instruction: 	msetmtype	a0, a1
```

为什么 `generic-rv32`（背后是 `SpacemitX60Model`）连 `CompleteModel = 0` 都挡不住这个错误？因为 Zvt 指令没有任何 `SchedWrite` / `InstRW` 绑定，静态微架构分析器 `llvm-mca` 根本不知道 `msetmtype` 消耗几个微操作（uOp）、延迟几拍、占用哪个执行端口；同理，`llc` 的 `MachineScheduler` 也无法区分“1 拍标量 `addi`”和“16 拍矩阵乘 `vtmms.tvv`”。

## 2. 底层原理（Under the Hood）：`SchedMachineModel` 如何驱动 `MachineScheduler`

LLVM 现代后端使用的 Per-Operand Scheduling Model（`TargetSchedModel`）由四层对象组成：

```text
  SchedMachineModel (CoralZvtModel)
     │  全局参数：IssueWidth, MicroOpBufferSize, LoadLatency, MispredictPenalty
     ├──► ProcResource<N> (硬件执行端口，如 CoralUnitTileMMA)
     │       └─ BufferSize = 0 表示顺序非缓冲（In-Order）；>0 表示乱序发射队列深度
     ├──► SchedWrite / WriteRes<Write, [Resources]>
     │       └─ 描述一条微操作的 Latency（结果就绪拍数）与 ReleaseAtCycles（端口占用拍数）
     └──► InstRW<[Write], (instrs ...)>
             └─ 把具体 MC 指令 / Pseudo 指令绑定到对应的 SchedWrite
```

### `MachineScheduler`（`ScheduleDAGMI` + `GenericScheduler`）的核心决策链

对每个基本块（或调度区间），`MachineScheduler` 执行以下 4 步：
1. **构建依赖图（`ScheduleDAGInstrs::buildSchedGraph`）**：
   - 每个 `MachineInstr` 包装为一个 `SUnit`；
   - 寄存器真依赖（RAW）添加 `SDep::Data` 边，边权 = 生产者的 `WriteRes.Latency`；
   - 副作用/内存保序（如 `vtle8` → `vtmms.tvv` → `vtse8`）添加 `SDep::Order` / `SDep::Barrier` 边；
   - 执行自定义 `ScheduleDAGMutation`（如 Ch05.3 的 `ZvtRegionDAGMutation`）。
2. **计算关键路径（Critical Path）**：自顶向下算 `Depth`，自底向上算 `Height`。延迟高达 16 拍的 `vtmms.tvv` 拥有极高的 `Height`，会成为调度器优先照顾的关键节点。
3. **按 `MicroOpBufferSize` 切换两种调度策略**：
   - **`MicroOpBufferSize == 0`（顺序发射，In-Order）**：调度器极度看重**消除数据冒险停顿（Stall）**，会积极把独立的标量地址计算（`addi a6, a6, 4`）和下一块数据的 `vtle8` 插进长延迟指令的阴影里；
   - **`MicroOpBufferSize > 0`（乱序发射，OoO）**：硬件 ROB/RS 本身能隐藏短延迟，调度器转而优先控制**寄存器压力（RegPressure）**与**端口负载均衡**。
4. **资源冲突与 `ReleaseAtCycles`**：如果 `vtmms.tvv` 占用 `CoralUnitTileMMA` 达 `ReleaseAtCycles = [16]`，调度器知道连续发射两条 `vtmms.tvv` 会直接堵死端口 16 拍，从而倾向在中间穿插占用 `CoralUnitALU` 或 `CoralUnitTileMem` 的指令。

## 3. Zvt 各类指令的微架构特征画像

| 指令类 | 逻辑执行单元 | 延迟特征（占位基准） | 端口占用（`ReleaseAtCycles`） | 备注 |
| --- | --- | ---: | ---: | --- |
| `msetmtype`、`msettn/m/k` | `CoralUnitCfg` | 1 拍 | `[1]` | 写 `mtype`/`vtype`/`vl`，带 `hasSideEffects` |
| `vtle*` / `vtse*` | `CoralUnitTileMem` | 4 拍 | `[1]`（流水发射） | 取决于片上 DTCM/DMA 通道带宽 |
| `vtmv.v.t` / `vtmv.t.v` / `vtzero` / `vtdiscard` | `CoralUnitTileMove` | 2 拍 | `[1]` | Tile 与向量寄存器之间搬运/状态清零 |
| `vtmms` / `vtmmu` / `vtfmm*` | `CoralUnitTileMMA` | 16 拍 | `[16]`（16×16×4 非流水占位） | 矩阵核心算力瓶颈，决定 `Block RThroughput` |
| `addi` / `vsetvli` 等标量与配置 | `CoralUnitALU` | 1 拍 | `[1]` | 必须一并建模，否则混合代码在 `llvm-mca` 会报错 |

## 4. 可观测验证（Observe）：用 `-debug-only=machine-scheduler` 透视 `SUnit` 图

在完成下节 `CoralZvtModel` 后，运行：

```bash
llc -mtriple=riscv32 -mcpu=coral-rv32 -debug-only=machine-scheduler \
  -run-pass=machine-scheduler examples/zvt-sched.mir -o /dev/null 2>&1 | head -n 45
```

你可以亲眼看到每个 `SU(n)` 的 `Latency`（`PseudoVTMMS_TVV` 为 16、`PseudoVTLE8` 为 4）、`Depth`、`Height` 以及各个 `SDep`（Data / Order）边！

## 5. 刻意破坏实验（Break-It Lab）：为什么只建 Zvt 四个 `WriteRes` 会在混合代码上翻车？

如果在 `RISCVSchedCoralZvt.td` 里只写 4 个 Zvt 的 `WriteRes`，而不写标量 `WriteIALU` 和 `VSETVLI` 的 `InstRW`，哪怕设置了 `CompleteModel = 0`，实测对 `examples/zvt-mixed.s` 运行 `llvm-mca` 时也会遇到：

```text
error: found an unsupported instruction in the input assembly sequence, use -skip-unsupported-instructions=lack-sched to ignore these on the input.
note: instruction: 	vsetvli	t0, a0, e8, m1, ta, ma
```

因为 `UnsupportedSchedV` 会把 `WriteVSETVLI` 标为不支持！下一节我们给出经过 LLVM 24 实测通过的完整、无坑 `RISCVSchedCoralZvt.td`。

## 6. 进阶思考（Deep Dive）

- `Latency = 16, ReleaseAtCycles = [16]` 与 `Latency = 16, ReleaseAtCycles = [4]` 在物理硬件上分别代表什么微架构？（前者是完全非流水化的 16 拍矩阵阵列，每 16 拍才能接下一条指令；后者是 4 级流水化阵列，单条延迟仍是 16 拍，但每 4 拍就能发射一条新 MMA 指令——`Block RThroughput` 会直接从 16.0 降到 4.0！）

下一节：动手写出 LLVM 24 规范、零报错编译通过的 `RISCVSchedCoralZvt.td` → [L06.2 编写 LLVM 24 调度模型](02-coral-zvt-sched-model-llvm24.md)。
