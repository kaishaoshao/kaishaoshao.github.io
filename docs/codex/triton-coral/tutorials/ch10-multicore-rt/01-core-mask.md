# 10.1 节：参数化核数及有效核掩码

## 1. 这节课做什么
- **功能目标**：参数化核数及有效核掩码。
- **支持语法**：`多核配置参数与 Core Mask (1, 3, 15)`
- **涉及方言**：TargetSpec 多核拓扑描述
- **所属章节**：第 10 章（CLI 门禁参数：`--stage S6`）
- **实现注意**：物理容量来自实际 TargetSpec。运行掩码选择可用核的子集。

先通过 [ch08 的 G9 单核语法验收](../ch08-single-core-coverage/02-single-core-acceptance.md) 和 [ch09 的 G7 单核 DMA 验收](../ch09-single-core-memory/04-single-core-tiered.md)。本章复用已验收的 kernel，逻辑坐标沿用 [3.3](../ch03-block-mask/03-sequential-multi-program.md) 的定义。此章从共享 SRAM 验证 1/2/4 核 placement。

## 2. 核心代码实现
现有 RTL 在 `coralnpu` 的 `experiments/multicore/Cluster.scala` 与 `die/Die.scala`。本章的多核模型用 PicoRV32 控制固件，通过系统总线访问四组私有 ITCM/DTCM 地址窗。各个 Triton program 由被选中的 Coral 核执行。固件已有如下核选择函数。[RTL 核簇](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/Cluster.scala) · [控制固件](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/runtime.c)

```c
void coral_start_mask(unsigned mask) {
  memory_fence();
  for(unsigned core=0;core<CORAL_COUNT;++core)if(mask&(1u<<core)) {
    write32(coral_address(core,CLUSTER_CSR_ADDRESS),1);
    write32(coral_address(core,CLUSTER_CSR_ADDRESS),0);
  }
}
```

## 3. 解释说明与注释
现有 `nc_submit()` 校验四核掩码、非空 grid 和选中核数能否覆盖在剩余的逻辑 program 区间。启动时以 `program_id + rank` 分配逻辑索引，以位序得到物理 `core_id`。Triton 端的拓扑能力声明与通用三维 grid 调度仍由本章完成。[队列校验](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queue.c) · [启动调用方](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queued_demo.c)

### 核心代码：`examples/ch10/dispatch.c` 的三维坐标拆解与核掩码轮转

控制面如何把任意三维 Triton Grid `(gx, gy, gz)` 映射到合法的 `core_mask`（`1..15` 的 4-bit 位图），同时绝不混淆逻辑 `program_id` 与物理 `core_id`？直接看 [examples/ch10/dispatch.c](../../examples/ch10/dispatch.c) 中的关键实现：

```c
/* 1. 计算三维总 program 数前做 RV32 32 位无符号乘法溢出检查，拒绝非法超大 Grid。 */
static int grid_size(CoralGrid grid, uint32_t *size) {
  if (!grid.x || !grid.y || !grid.z) { *size = 0; return 0; }
  if (grid.x > UINT32_MAX / grid.y) return NC_INVALID;
  uint32_t plane = grid.x * grid.y;
  if (plane > UINT32_MAX / grid.z) return NC_INVALID;
  *size = plane * grid.z;
  return 0;
}

/* 2. 线性 PID -> (pid_x, pid_y, pid_z)，填入目标核 ABI 参数帧的 program_id[0..2]。 */
int coral_grid_coord(CoralGrid grid, uint32_t linear, CoralGrid *coord) {
  uint32_t total;
  if (!coord || grid_size(grid, &total) || linear >= total) return NC_INVALID;
  coord->x = linear % grid.x;
  coord->y = (linear / grid.x) % grid.y;
  coord->z = (linear / grid.x) / grid.y;
  return 0;
}
```

分派主循环 `coral_dispatch_grid()` 先从 `core_mask` 提取有效核列表 `allowed[0..num_cores-1]`（支持非连续掩码如 `0b1010` → 仅使用 core1 与 core3），再按 `core = allowed[pid % num_cores]` 轮转分派；每个任务只设置单比特 `1u << core`，并先等待该核上一次的 `completed[core]` 事件完成后再复用该核 DTCM 参数帧，保证多核并发时**每核零重叠、每 PID 恰好执行一次**。

## 4. 测试与验证代码
用 [10.3 节](03-bounded-queue-isolation.md) 的宿主队列测试复查非法 mask 与 program 范围，再结合设备侧 [23 项多核 RVV 运行记录](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/docs/profiling_verification.md) 查看空分片和非均匀分片。Triton 端需再复跑 `S6.grid.*`。

```bash
"${CC:-cc}" -std=c11 -fsyntax-only \
  -I "$CORAL_TUTORIAL/ch10" \
  -I "${CORAL_WORKSPACE:-$HOME/work/coral}/coralnpu/experiments/multicore/die/firmware" \
  "$CORAL_TUTORIAL/ch10/dispatch.c"
```

预期：退出码 0（仅语法与类型检查）。队列行为、非法 mask 与 75 个 PID 的检查见 10.3 的宿主队列测试。

## 4.5 单核与多核的本质边界：以及 PyTorch 接入为何与之完全解耦

在动手从第 1–8 章单核扩展到第 10–11 章多核之前，必须把**计算核编译器**与**控制面多核调度**的边界彻底划清：

| 层次 | 单核模式（Ch01–08，core0） | 多核模式（Ch10–11，core0–core3） | 是否需要重编 Kernel ELF / 改模型？ |
| --- | --- | --- | --- |
| **PyTorch 模型 & `@triton.jit` 源码** | 同一份 Python 代码与逻辑 `tl.program_id` | **完全一致**，一行不改 | **不需要** |
| **单核编译产物（TTIR → LLVM → RV32 ELF）** | 核内局部链接脚本（ITCM `0x0`，DTCM `0x10000`） | **复用同一份 ELF**，分别装载到各核私有 ITCM | **不需要** |
| **Grid 切分策略（`CoralExecutionPolicy`）** | 可用较大 tile 降低循环开销 | 自动收窄 tile，使总 program 数 `>= num_cores` 避免核空转 | 仅切换运行期 `policy` |
| **宿主/控制面运行时（`driver` / `controller`）** | 顺序向 core0 提交每个 PID | 按 `core_mask` 轮转分派给 1/2/4 核并追踪每核事件槽 | **仅差异在这一层** |

对应到 [examples/ch08/torch_coral_backend.py](../../examples/ch08/torch_coral_backend.py)：通过 `make_coral_backend(CoralExecutionPolicy(num_cores=1, core_mask=1))` 与 `CoralExecutionPolicy(num_cores=4, core_mask=15, tiered_dma=True)` 即可在不改上层 PyTorch 代码的情况下无缝切换单核与四核执行。

## 5. 接入真正的队列分派

[dispatch.c](../../examples/ch10/dispatch.c) 按允许的 core 列表循环分配线性 PID，每提交一个任务只设置一位 `core_mask`。计算 `gx * gy * gz` 前检查 RV32 溢出。长度为 0 时不产生任务。运行 `coral_grid_coord` 得到的 3 个坐标进入参数帧，`core_id` 另填。复用 [11.3](../ch11-multicore-memory/03-double-buffering-overlap.md) 的构建命令，检查 1、2、4 核，非连续 mask 以及 75 个逻辑 PID。

下一节落地 `coral_rt` 控制方言与串行依赖转换：[10.2 节：定义可验证的 coral_rt 启动与依赖计划](02-coral-rt-dialect.md)。
