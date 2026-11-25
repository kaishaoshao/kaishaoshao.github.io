# 3.3 节：让 core0 顺序执行一至三维逻辑 Grid

## 1. 这节课做什么

`S2-03` 把 `grid=(nx,ny,nz)` 展开为一系列逻辑 program。每次还用物理 core0，每个 program 都能读到自己的 `program_id` 和相同的 `num_programs`。从 [2.7 的控制端流程](../ch02-scalar-single-core/07-core0-execution.md) 提取镜像装载和单次启动，镜像与输入数据每次提交只初始化一次。

## 2. 扩展控制固件

在 2.7 的 `triton_scalar.c` 中把镜像装载和初始数据准备保留在提交外层，用下面的 `run_core0_grid()` 取代原先运行一次 program 的部分。上层先检查 ELF、帧版本、各轴和总 program 数、缓冲地址、访问区间，以及 kernel 用到的 i32 线性索引范围。进入此函数时，代码段和初始缓冲区已装载，`args` 持有固定的 grid、binding 与 scalar。`coral_wait_mask()` 检查的是 `SHARED_BASE + 0xc00` 的 core0 完成槽，提交前将 `done` 固定为同一地址。 [控制核等待实现](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/runtime.c)

```c
static uint32_t run_core0_grid(const NcKernelArgs *args, uint32_t entry) {
  const uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  const uint32_t done = SHARED_BASE + 0xc00u;
  if (args->abi != NC_KERNEL_ABI || args->size != sizeof(*args) ||
      args->core_id != 0u || args->done != done ||
      !args->grid[0] || !args->grid[1] || !args->grid[2])
    return DIE_BAD_CONFIG;

  for (uint32_t z = 0; z < args->grid[2]; ++z) {
    for (uint32_t y = 0; y < args->grid[1]; ++y) {
      for (uint32_t x = 0; x < args->grid[0]; ++x) {
        // x 最快变化。只更新逻辑坐标，继续使用同一份绑定和网格尺寸。
        const uint32_t words[] = {
          NC_KERNEL_ABI, sizeof(*args), x, y, z,
          args->grid[0], args->grid[1], args->grid[2], 0u,
          args->bindings[0], args->bindings[1], args->bindings[2],
          args->scalars[0], args->scalars[1], args->scalars[2], args->scalars[3], done
        };
        _Static_assert(sizeof(words) == sizeof(NcKernelArgs), "expected v2 frame");

        write32(csr, 3u);  // Reset and gate core0 before rewriting its frame.
        write32(csr + 4u, entry);
        // 清掉上一个 program 的完成字，再让 core0 看到新一帧。
        write32(done, 0u);
        for (unsigned i = 0; i < sizeof(words) / sizeof(words[0]); ++i)
          write32(coral_address(0, NC_ARGS_ADDRESS + 4u * i), words[i]);
        coral_start_mask(1u);
        // 等待本次写回和停核后，下一轮才能覆盖参数帧。
        const uint32_t status = coral_wait_mask(1u, 100000u);
        if (status) {
          write32(csr, 3u);
          return status;
        }
      }
    }
  }
  return 0u;
}
```

`coral_start_mask()` 在开核前做内存屏障，保证新帧先于启动可见。`coral_wait_mask()` 同时等待 `done=1` 和 WFI，并检查故障与超时。成功后才能写下一份帧。失败时调用方结束本次提交，确认复位和平台状态后再复用内存。

2.7 的 `Job` 和只读 testbench 为标量报告设计，最多保留 8 行。G2 的 3D 用例有 75 次启动。接入本节时，为每个 program 输出包含调用序号、逻辑坐标和物理核的事件，或按实际容量分批读回。保留一次提交内部连续的序号以及启动计数差，验收器才能识别重复或遗漏。结果缓冲区按整个 Grid 分配，程序之间不重置。

## 3. 跟踪坐标怎样到达输出

三维用例的源码保存在 [s6_grid.py](../../examples/kernels/s6_grid.py)，和后续 [多核章](../ch10-multicore-rt/01-core-mask.md) 共用。当前 `x` 最快变化。kernel 依据各轴的坐标和值域计算输出位置，逻辑坐标为 `(2,4,4)` 时，`x + nx*(y+ny*z) = 74`，写入 `2+10*4+100*4+1000*5 = 5442`。`core_id=0` 只用于物理执行和追踪。

| 用例 | 要观察什么 |
| --- | --- |
| `S2.abi-grid-tail` | `N=17`、`BLOCK=16`，两次启动。第二次只读写索引 16。 |
| `S2.grid.2d` | `5×13×1` 共 65 次启动，每个坐标恰好回写一次。 |
| `S2.grid.3d` | `3×5×5` 共 75 次启动，最后一个下标为 74，值为 5442。 |

## 4. 验证 TTIR 和真实启动

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/dump_ttir.py" \
  --stage S2 --case S2.grid.2d --case S2.grid.3d --output "$s2/grid-ir"
"$CORAL_FILECHECK" "$CORAL_TUTORIAL/ir_checks.txt" --check-prefix=GRID3D \
  --input-file="$s2/grid-ir/S2.grid.3d.0.ttir"
```

设备适配器实现后再执行下面的命令。坐标和 grid 长度分别从 frame 得到，源码检查无法替代对每次实际启动的核对。

```bash
"$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S2 \
  --case S2.abi-grid-tail --case S2.grid.2d --case S2.grid.3d \
  --adapter "$CORAL_ADAPTER" --output "$s2/grid-device"
```

检查每次的 core0、坐标、完成与写回范围。3D 用例最后索引正确后，还要确认其余 74 个坐标各执行一次。然后进入 [3.4 边界回归](04-block-boundary.md)。
