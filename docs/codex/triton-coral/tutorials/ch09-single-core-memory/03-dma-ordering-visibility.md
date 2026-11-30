# 9.3 节：把 copy、launch、wait 和回写串成有序计划

## 1. 这节课做什么
- **功能目标**：把 copy、launch、wait 和回写串成有序计划。
- **支持语法**：`coral_mem.copy` 与数据版本依赖
- **涉及方言**：DMA 计划方言
- **阶段标记**：`S7-03`（所属章节：第 9 章：单核多级存储与显式 DMA（coral_mem））
- **实现注意**：消费者等待生产者可见完成。每次搬入和回写都要关联实际 buffer 版本。

## 2. 核心代码实现
现有 `Dma.scala` 是独立 AXI 主设备。PicoRV32 通过 `0x50000100` 寄存器提交源、目标、长度与 tag。控制固件的 `queued_demo.c` 已把 COPY 和 KERNEL 串成任务图，COPY 与 KERNEL 共用同一事件队列。[DMA RTL](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/Dma.scala) · [固件提交与轮询](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queued_demo.c)

```text
HBF A/B → 3D DRAM A/B → 核私有 DTCM
                              ↓ 两路输入就绪
                         Coral kernel
                              ↓ kernel done
输出 DTCM → 3D DRAM → 共享 SRAM（测试读回）
```

### 实现 `coral_mem` 专属方言（`CoralMem.td` + Verifier + 插件注册）

完整可编译源码位于 [examples/ch09/CoralMem.td](../../examples/ch09/CoralMem.td)、[CoralMem.h](../../examples/ch09/CoralMem.h) 与 [CoralMem.cpp](../../examples/ch09/CoralMem.cpp)（已在锁定 LLVM 24 SDK 通过 `mlir-tblgen` 与 `clang++` 编译校验）。

#### 1) TableGen 定义：`include/Dialect/CoralMem/CoralMem.td`

```tablegen
#ifndef CORAL_MEM_TD
#define CORAL_MEM_TD
include "CoralRT.td"

// 声明 coral_mem 方言，并声明依赖 coral_rt（复用统一的 !coral_rt.event 事件类型）。
def CoralMem_Dialect : Dialect {
  let name = "coral_mem";
  let cppNamespace = "::mlir::coral::mem";
  let dependentDialects = ["::mlir::coral::rt::CoralRTDialect"];
}

// coral_mem.copy：描述一次显式 DMA 搬运，返回完成事件 !coral_rt.event。
// - source / target : 源与目的 32 位系统总线地址
// - bytes           : 搬运字节数（必须 > 0 且 4 字节对齐）
// - from_region / to_region : 存储区域（只允许 hbf->dram、dram->dtcm、dtcm->dram）
// - owner           : 当任一端是私有 DTCM 时必须指定目标核号（0..3）
// - dependencies    : 最多 2 个不重复的前驱完成事件，保证生产者可见性
def CoralMem_CopyOp : Op<CoralMem_Dialect, "copy"> {
  let arguments = (ins I32:$source, I32:$target, I32Attr:$bytes,
                       StrAttr:$from_region, StrAttr:$to_region,
                       OptionalAttr<I32Attr>:$owner, Variadic<CoralRT_Event>:$dependencies);
  let results = (outs CoralRT_Event:$done);
  let hasVerifier = 1;
}
#endif
```

#### 2) 核心 Verifier：`lib/Dialect/CoralMem/CoralMem.cpp`

`CopyOp::verify()` 在 IR 层面把 5 条硬件存储契约全部锁死，非法计划在生成控制固件前就被拦截：
1. **合法路线与 HBF 只读保护**：只允许 `hbf→dram`、`dram→dtcm`、`dtcm→dram`，任何以 `hbf` 为目的端的写操作直接失败；
2. **非零且 4 字节对齐**：`bytes > 0 && bytes % 4 == 0`，且常量地址必须 4 字节对齐；
3. **DTCM `owner` 约束**：仅当 `from_region == "dtcm"` 或 `to_region == "dtcm"` 时必须提供 `owner ∈ [0, 3]`；
4. **队列硬件前驱上限**：`dependencies.size() <= 2` 且两个前驱事件不能相同（对应 `NcTask.wait[2]`）。

#### 3) 接入 `third_party/coral/` CMake 与 `load_dialects()`

按 [7.2 节](../ch07-matrix-zvt/02-tile-representation.md#step-3-接入-third_partycoral-构建链与-load_dialects) 相同的 `mlir_tablegen` 模板在 `include/Dialect/CoralMem/CMakeLists.txt` 生成 `CoralMemDialect.{h,cpp}.inc` 与 `CoralMemOps.{h,cpp}.inc`，再在 `triton_coral.cc` 的 `load_coral_dialects()` 中加载：

```cpp
context.loadDialect<mlir::coral::rt::CoralRTDialect,
                    mlir::coral::mem::CoralMemDialect>();
```

一次完整的单核 `HBF → 3D DRAM → DTCM → core0 → 3D DRAM` 合法计划 IR 如下（完整可解析样例见 [examples/ch10/control-plan.mlir](../../examples/ch10/control-plan.mlir)）：

```mlir
%e1 = "coral_mem.copy"(%hbf_src, %dram_in) {
  bytes = 64 : i32, from_region = "hbf", to_region = "dram"
} : (i32, i32) -> !coral_rt.event
%e2 = "coral_mem.copy"(%dram_in, %dtcm_in, %e1) {
  bytes = 64 : i32, from_region = "dram", to_region = "dtcm", owner = 0 : i32
} : (i32, i32, !coral_rt.event) -> !coral_rt.event
%e3 = "coral_rt.launch"(%dtcm_in, %dtcm_out, %n, %delta, %e2) {
  kernel = @block_add, grid = array<i32: 1, 1, 1>, core_mask = 1 : i32,
  operandSegmentSizes = array<i32: 4, 1>
} : (i32, i32, i32, i32, !coral_rt.event) -> !coral_rt.event
%e4 = "coral_mem.copy"(%dtcm_out, %dram_out, %e3) {
  bytes = 64 : i32, from_region = "dtcm", to_region = "dram", owner = 0 : i32
} : (i32, i32, !coral_rt.event) -> !coral_rt.event
"coral_rt.wait"(%e4) : (!coral_rt.event) -> ()
```

#### 4) 在 `backend/compiler.py` 流水线中的位置

`CoralMem` 方言与 9.1–9.2 的区域/DMA 规划器（[model.py](../../examples/ch09/model.py)、[plan.py](../../examples/ch09/plan.py)）工作在 [5.6 节](../ch05-structured-tts/06-converge-structured.md) 的 `bufferized` 阶段之后、控制计划下发之前：

```text
ttir ──▶ structured ──▶ bufferized
                           ├──▶ [计算核分支，沿用 Ch02–Ch08] make_llir() -> make_elf()（核内 DTCM 局部视图）
                           └──▶ [数据搬运分支，Ch09–Ch10]   plan.py / coral_mem.copy -> Ch10 LowerControlPlan -> 控制器固件队列
```

这样一来，第 2–8 章已经通过单核验证的全部计算核 ELF（含标量、1D Block、RVV、Zvt 与 FP16）无需改写算子代码，直接作为 `coral_rt.launch` 调度的黑盒计算阶段嵌入三级存储流水线。

## 3. 解释说明与注释

[controller.c](../../examples/ch09/controller.c) 给出单核串行执行器。它先写 DMA 地址、长度和 tag，再启动并等待最终状态、tag 与 progress。到达可见完成后才放行后继。kernel 用 v2 帧启动 core0，等待 done 和 WFI 后才回写。任一任务出错立刻终止本次计划；平台必须确认停止或复位后才重启下一会话。ch10 再把这套依赖翻译到多核队列和带 generation 的事件。
DMA 校验地址和长度至少 4 字节对齐、范围合法且不重叠。最后一个写响应成功后发布完成。固件同时核对 `DONE_TAG` 与搬运进度，再让依赖开始。满四核的分层用例提交 28 个任务，包含 24 次 DMA。最后的 SRAM 搬运供测试台读回。Triton 端的 copy/launch/wait lowering 仍需要对接这套 C 接口。

控制器真正消费的是 `PlanTask` 数组。下面是 [controller.c](../../examples/ch09/controller.c) 中的串行调度入口。只有 `copy_sync()` 或 `launch_sync()` 成功返回才推进 `completed`，下一条任务才能使用新版本的数据。

```c
uint32_t run_plan(const PlanTask *tasks, unsigned count, uint32_t entry,
                  uint32_t n, uint32_t grid, uint32_t timeout) {
  // Caller validates the entire generated plan, loads the kernel and preloads HBF.
  uint32_t completed = 0;
  for (unsigned i = 0; i < count; ++i) {
    const PlanTask *task = &tasks[i];
    if (task->wait != completed || task->signal != completed + 1)
      return DIE_BAD_CONFIG;
    uint32_t error;
    if (task->kind == TASK_COPY)
      error = copy_sync(task, timeout);
    else if (task->kind == TASK_KERNEL)
      error = launch_sync(task, entry, n, grid, timeout);
    else
      return DIE_BAD_CONFIG;
    if (error)
      return error;  // Stop submitting. Caller resets/revalidates before reuse.
    completed = task->signal;
  }
  return 0;
}
```

## 4. 测试与验证代码

用现有 runner 准备一核分层请求，核对源区域、目标区域和 core mask。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S7 \
  --case S7.tiers.mask1 --emit-only --output "$CORAL_TEST_OUT/s7-copy-plan"
```

主机自检 `test_legal_dma_chain`、`test_rejects_input_dma_after_kernel` 和 `test_rejects_output_dma_before_kernel` 可以检查依赖判定。接通 core0 后，再运行 `S7.tiers.mask1` 与 JIT 镜像，核对真实搬运、数值与回写。已有的硬件回归可用于对照控制接口。

复查 [9.1 节](01-region-resource-model.md) 的 `storage --build --test`。旧 SRAM 路线可在相应仿真器与固件已构建时用以下入口跑队列、DMA 与 Zvt 回归。

```bash
cd "${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu"
python3 experiments/multicore/tools/ncoral.py pipeline --zvt --test --jobs 2
```

历史报告覆盖尾部、空分片、背压、无效地址、拒绝重叠以及忙时 START 拒绝和活动描述符快照。[DMA 与队列验证记录](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/dma_events_zvt.md)

## 5. 从任务事件到设备可见完成

[CoralMem.td](../../examples/ch09/CoralMem.td) 和 [CoralMem.cpp](../../examples/ch09/CoralMem.cpp) 定义可注册的 `coral_mem.copy` 及 verifier。源、目标是 i32 设备地址，固定长度以字节计。verifier 检查允许的区域组合、DTCM owner 和常量对齐，动态地址由 [control_abi.c](../../examples/ch10/control_abi.c) 在提交前检查整段跨度和对齐。在 [10.2](../ch10-multicore-rt/02-coral-rt-dialect.md) 的命令里一并构建并验证。

控制核代码见 [mmio_backend.c](../../examples/ch10/mmio_backend.c)。DMA 的 `start_task` 写入 src、dst、bytes、event token，执行 fence 后才触发 START。`poll_task` 核对 DONE 状态、token 和完成字节数，再执行 fence 并返回成功，随后真实 `nc_pump` 发布事件。Kernel 等完成字和 WFI。遇到 DMA 或 core 错误返回失败码，让队列拒绝继续运行依赖此结果的任务。构建和宿主回归命令见 [11.3](../ch11-multicore-memory/03-double-buffering-overlap.md)。

下一节在 core0 上跑通完整分层搬入、计算与写回闭环：[9.4 节：先让一核完整搬入、计算并写回](04-single-core-tiered.md)。
