# 9.3 节：把 copy、launch、wait 和回写串成有序计划

## 1. 这节课做什么
- **功能目标**：把 copy、launch、wait 和回写串成有序计划。
- **支持语法**：`coral_mem.copy_async` 与数据版本依赖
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

### coral_mem 方言的拟议 IR

`coral_mem` 管理区域和搬运。在 `include/Dialect/CoralMem/` 与 `lib/Dialect/CoralMem/` 放置区域属性、搬运操作及 verifier。先用内存空间属性区分 HBF、3D DRAM、共享 SRAM 和每核 DTCM。DTCM 的所属核以及 buffer 的逻辑版本需要经过校验。

```mlir
%x_dram_ready = coral_mem.copy_async %x_hbf to %x_dram
%x_ready = coral_mem.copy_async %x_dram to %x_dtcm after [%x_dram_ready]
%computed = coral_rt.launch @block_add(%x_dtcm, %y_dtcm)
    grid [1, 1, 1] core_mask 1 after [%x_ready]
%written = coral_mem.copy_async %y_dtcm to %y_dram after [%computed]
coral_rt.wait %written
```

这是控制侧的依赖草图。`copy_async` 与 `launch` 使用同一种拟议事件类型 `!coral_rt.event`。ch09 可以先用已有 core0 启动入口实现中间一步，`launch` 的通用核掩码和队列降低在 [10.2](../ch10-multicore-rt/02-coral-rt-dialect.md) 展开。搬运事件成功时，目标数据必须已对消费者可见。发布失败状态后，消费该版本的后继任务要按队列协议停止或报错。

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
