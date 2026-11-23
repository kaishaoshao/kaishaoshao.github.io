# 10.2 节：定义可验证的 coral_rt 启动与依赖计划

## 1. 这节课做什么

任务 `S6-02` 将标准 Triton 的逻辑 Grid 变成可由 PicoRV32 控制核提交的任务。用 `coral_rt.launch` 描述 kernel 符号、设备参数、逻辑 Grid、允许的物理核与前驱。`wait` 消费完成事件，`join` 可以汇总多个事件。

## 2. coral_rt 方言的拟议 IR

在 `include/Dialect/CoralRT/` 和 `lib/Dialect/CoralRT/` 中声明控制操作和共享事件类型。`launch` 的 lowering 将 kernel 元数据和 ABI 参数帧映射为实际任务描述符。设备 ELF 仍由 kernel 编译流水线生成，控制计划引用其身份。

```mlir
%done = coral_rt.launch @grid_ids(%output)
    grid [5, 13, 1] core_mask 3
coral_rt.wait %done
```

这份计划有 65 个逻辑 program，核掩码 `3` 允许 core0 和 core1。调度器要给每个逻辑坐标恰好分派一次。任务验证还要检查掩码是否合法、参数帧是否符合版本、缓冲 owner 是否匹配，以及事件依赖有无非法引用或环。运行时要继续检查过期 token 与执行错误，旧事件不能完成新提交。现有固件用 `NC_COPY` 和 `NC_KERNEL` 共用 `wait[]` 与 `signal`，IR 里的依赖与这套接口对接。 [Coral 任务与事件队列](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queue.h)

## 3. 测试与验证

先准备标准 Triton 用例的执行请求，检查 `grid` 和 `core_mask`。接上多核 runtime 后，按同一源程序对照 1/2/4 核的数值和逻辑坐标。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S6 \
  --case S6.grid.5x13.mask3 --emit-only --output "$CORAL_TEST_OUT/s6-launch-plan"
```

用 `S6.grid.3d.jit` 核对 75 个坐标不重不漏。用 `S6.dot.shared.mask15.jit` 复用 [单核矩阵](../ch07-matrix-zvt/04-single-core-matrix.md) 并检查物理核分派。队列回收与失效用例见 [10.3](03-bounded-queue-isolation.md)。

[9.3 的存储计划](../ch09-single-core-memory/03-dma-ordering-visibility.md) 与控制计划共用事件。若后续选用两个自定义方言，可以把搬运操作也放进 `coral_rt`，用同一套队列 lowering。静态区域标记仍可由 memref 的内存空间属性承载。
