# 11.3 节：接通有界队列、核内隔离及回收

## 1. 这节课做什么
- **功能目标**：接通有界队列、核内隔离及回收。
- **支持语法**：`长 Grid 任务队列与每核参数隔离`
- **涉及方言**：控制固件调度协议
- **所属章节**：第 11 章（CLI 门禁参数：`--stage S6`）
- **实现注意**：每核参数、scratch、ELF 身份和提交序号独立。等待完成后才回收。

## 2. 核心代码实现
控制核队列的任务描述符来自 `experiments/multicore/die/firmware/queue.h`。当前实现使用 32 个队列项和 64 个事件槽。[完整头文件](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queue.h) · [完整实现](https://github.com/Learn-Compiler/coralnpu/blob/f9ab975c/experiments/multicore/die/firmware/queue.c)

```c
typedef struct {
  uint32_t kind, core_mask, wait[2], signal;
  uint32_t src, dst, bytes;
  uint32_t kernel_id, program_id, grid, args[4];
} NcTask;
```

入口是 `nc_event_reserve()`、`nc_submit()`、`nc_pump()`、`nc_event_release()`。控制核使用 `NcBackend.start/poll` 分派 DMA 或启动核。

## 3. 解释说明与注释
每个任务最多两个前驱事件。描述符使用带 generation 的 token，旧 token 和仍被引用的事件有各自的错误返回。扫描就绪任务时检查 `cores_busy` 和 `dma_busy`，等待中的任务不会阻止可独立启动的后续任务，完成记录按 FIFO 回收。COPY 的资源掩码根据两端地址推导。前驱错误传播成 `NC_DEPENDENCY`。共享地址依赖由提交方声明。

### 有界队列事件生命周期与每核隔离规则

当 Triton Grid 规模（如 `5×3×5 = 75` 个 program）远超队列深度（32 槽）与事件表容量（64 槽）时，调度器绝不能无界入队或覆盖尚未完成的事件。完整实现见 [examples/ch11/dispatch.c](../../examples/ch11/dispatch.c) 的 `coral_wait_event()`：

```c
/* 轮询事件状态并受 pump_budget 步数上限保护：
 * - NC_SUCCESS -> 立即 nc_event_release() 回收槽位，供后续 PID 复用；
 * - NC_ERROR   -> 回收槽位并向上传播设备错误码，停止提交新任务；
 * - NC_PENDING -> 扣减 pump_budget 并推进一次 nc_pump()；预算耗尽返回 NC_EXHAUSTED 防止死锁。 */
int coral_wait_event(NcQueue *queue, const NcBackend *backend, uint32_t token,
                     uint32_t *pump_budget) {
  for (;;) {
    int32_t error;
    int state = nc_event_status(queue, token, &error);
    if (state == NC_SUCCESS) return nc_event_release(queue, token);
    if (state == NC_ERROR) {
      int released = nc_event_release(queue, token);
      return released ? released : error;
    }
    if (state != NC_PENDING) return state < 0 ? state : NC_INVALID;
    if (!*pump_budget) return NC_EXHAUSTED;
    --*pump_budget;
    int pumped = nc_pump(queue, backend);
    if (pumped < 0) return pumped;
  }
}
```

四条核间隔离硬约束：
1. **私有地址窗口隔离**：核 `i` 的 ABI 参数帧与 DTCM 位于独立总线窗口 `0x40010000 + i * 0x100000`，共享 SRAM 完成槽位于 `0x20000C00 + i * 4`，互不踩踏。
2. **每核独立事件槽**：`completed[core]` 只在 `coral_wait_event` 返回成功后才允许向同一核提交下一个 PID。
3. **跨会话代际号（Generation）防误回收**：队列槽位与事件句柄带有会话代际号，故障复位后旧句柄自动失效。
4. **故障隔离与静默排空**：任一任务返回 `NC_ERROR` 后立即停止提交新任务，等待在途 DMA 与计算核全部停止后再整体回收。

### 完整源码：`dispatch.h` 与 `dispatch.c`

```c
// examples/ch11/dispatch.h
#ifndef CORAL_TUTORIAL_DISPATCH_H
#define CORAL_TUTORIAL_DISPATCH_H

#include "queue.h"

typedef struct {
  uint32_t x, y, z;
} CoralGrid;

// Queue descriptors keep a linear program ID. The backend uses this helper
// when it fills the three program_id fields in the device argument frame.
typedef struct {
  CoralGrid grid;
  uint32_t kernel;
} CoralLaunchContext;

NcBackend coral_mmio_backend(CoralLaunchContext *context);

int coral_grid_coord(CoralGrid grid, uint32_t linear, CoralGrid *coord);

// Single producer owns an initially empty queue until the call returns.
// A failure can leave live tasks. Quiesce the backend before freeing buffers
// or resetting the queue.
int coral_dispatch_grid(NcQueue *queue, const NcBackend *backend, CoralGrid grid,
                        uint32_t mask, uint32_t kernel, const uint32_t args[4],
                        uint32_t pump_budget);
int coral_wait_event(NcQueue *queue, const NcBackend *backend, uint32_t token,
                     uint32_t *pump_budget);
#endif
```

```c
// examples/ch11/dispatch.c
#include "dispatch.h"
#include <stddef.h>

static int grid_size(CoralGrid grid, uint32_t *size) {
  if (!grid.x || !grid.y || !grid.z) {
    *size = 0;
    return 0;
  }
  if (grid.x > UINT32_MAX / grid.y)
    return NC_INVALID;
  uint32_t plane = grid.x * grid.y;
  if (plane > UINT32_MAX / grid.z)
    return NC_INVALID;
  *size = plane * grid.z;
  return 0;
}

int coral_grid_coord(CoralGrid grid, uint32_t linear, CoralGrid *coord) {
  uint32_t total;
  if (!coord || grid_size(grid, &total) || linear >= total)
    return NC_INVALID;
  coord->x = linear % grid.x;
  coord->y = (linear / grid.x) % grid.y;
  coord->z = (linear / grid.x) / grid.y;
  return 0;
}

int coral_wait_event(NcQueue *queue, const NcBackend *backend, uint32_t token,
                     uint32_t *pump_budget) {
  for (;;) {
    int32_t error;
    int state = nc_event_status(queue, token, &error);
    if (state == NC_SUCCESS)
      return nc_event_release(queue, token);
    if (state == NC_ERROR) {
      int released = nc_event_release(queue, token);
      return released ? released : error;
    }
    if (state != NC_PENDING)
      return state < 0 ? state : NC_INVALID;
    if (!*pump_budget)
      return NC_EXHAUSTED;
    --*pump_budget;
    int pumped = nc_pump(queue, backend);
    if (pumped < 0)
      return pumped;
  }
}

int coral_dispatch_grid(NcQueue *queue, const NcBackend *backend, CoralGrid grid,
                        uint32_t mask, uint32_t kernel, const uint32_t args[4],
                        uint32_t pump_budget) {
  uint32_t total;
  if (!queue || !backend || !backend->start || !backend->poll || !args ||
      !mask || mask > 15 || !kernel || queue->count || grid_size(grid, &total))
    return NC_INVALID;
  uint32_t completed[4] = {0};
  unsigned allowed[4], num_cores = 0;
  for (unsigned core = 0; core < 4; ++core)
    if (mask & (1u << core))
      allowed[num_cores++] = core;

  for (uint32_t pid = 0; pid < total; ++pid) {
    unsigned core = allowed[pid % num_cores];
    if (completed[core]) {
      int error = coral_wait_event(queue, backend, completed[core], &pump_budget);
      if (error)
        return error;
    }
    uint32_t token;
    int error = nc_event_reserve(queue, &token);
    if (error)
      return error;
    NcTask task = {.kind = NC_KERNEL, .core_mask = 1u << core, .signal = token,
                   .kernel_id = kernel, .program_id = pid, .grid = total};
    for (unsigned arg = 0; arg < 4; ++arg)
      task.args[arg] = args[arg];
    error = nc_submit(queue, &task);
    if (error) {
      nc_event_release(queue, token);
      return error;
    }
    completed[core] = token;
  }
  for (unsigned core = 0; core < 4; ++core)
    if (completed[core]) {
      int error = coral_wait_event(queue, backend, completed[core], &pump_budget);
      if (error)
        return error;
    }
  return 0;
}
```

## 4. 测试与验证代码
在本地 `coralnpu` 仓库独立运行宿主队列测试。

```bash
workspace="${CORAL_WORKSPACE:-$HOME/work/coral}"
cd "$workspace/coralnpu"
d=experiments/multicore/die
out=$(mktemp -d /tmp/coral-queue-XXXXXX)
gcc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -g \
  -c "$d/firmware/queue.c" -o "$out/queue.o"
g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -g \
  "$d/queue_test.cc" "$out/queue.o" -o "$out/queue-test"
"$out/queue-test"
```

2026-11-20 复跑通过，覆盖依赖顺序、环形队列回绕、generation、资源互斥、重叠、失败传播、死锁和容量。四核队列与独立 DMA 的 RTL 用例见 [10.3 节](../ch10-single-core-memory/03-dma-ordering-visibility.md)。

## 4.5 四核物理地址隔离映射与队列背压处理

四核并发执行绝对不允许共用同一块参数帧或栈。控制核按物理 `core_id`（0..3）把每核的 ELF 镜像、ABI 参数帧、完成字与私有 scratch 严格映射到互不重叠的片上总线窗口：

| 物理核 | 系统总线 ITCM（8 KiB） | 系统总线 DTCM ABI 帧（256 B） | DTCM 数据与栈（31.75 KiB） | 队列独立状态 |
| --- | --- | --- | --- | --- |
| `core0` | `0x40000000` | `0x40010000` | `0x40010100..0x40018000` | `completed[0]` + 独立 `session_seq` |
| `core1` | `0x40100000` | `0x40110000` | `0x40110100..0x40118000` | `completed[1]` + 独立 `session_seq` |
| `core2` | `0x40200000` | `0x40210000` | `0x40210100..0x40218000` | `completed[2]` + 独立 `session_seq` |
| `core3` | `0x40300000` | `0x40310000` | `0x40310100..0x40318000` | `completed[3]` + 独立 `session_seq` |

**有界队列背压规则（32 槽环形队列支持 75+ program）**：
1. 当 `nc_submit()` 因 32 槽已满返回 `NC_FULL` 时，[dispatch.c](../../examples/ch11/dispatch.c) 不得丢弃任务或覆写未回收槽位，而是调用 `nc_pump()` 推进硬件完成轮询；
2. 每当某核 `completed[core]` 就绪，释放其旧事件槽并立刻向该核提交下一个线性 PID；
3. [mmio_backend.c](../../examples/ch11/mmio_backend.c) 仅负责把抽象队列表单翻译成真实集群 CSR/DMA MMIO 寄存器读写，与 [control_abi.c](../../examples/ch11/control_abi.c) 的 ABI 参数打包完全解耦。

## 5. 测试教程的提交方

[check_dispatch.c](../../examples/ch12/check_dispatch.c) 实际链接同一份 `queue.c`，用 `dispatch.c` 连续提交 75 个 program，超过队列的 32 个槽。在每个 core 的上一任务完成后才提交它的下一次启动。检查掩码、PID 去重和队列清空。执行命令见 [12.3](../ch12-multicore-memory/03-double-buffering-overlap.md)。

下一节验证多核并行调度保持 Triton program 语义：[11.4 节：验证多核调度保持 Triton program 语义](04-multicore-semantics.md)。

### 关联验证脚本

运行 [check_dialects.py](../../examples/ch11/check_dialects.py) 验证 `CoralMem` / `CoralRT` 方言约束与有界队列模型检查；固件队列 C 源码核验见 [examples/ch12/check_firmware.py](../../examples/ch12/check_firmware.py)。
