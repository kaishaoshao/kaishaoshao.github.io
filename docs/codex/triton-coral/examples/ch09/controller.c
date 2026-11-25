#include "platform.h"

enum { TASK_COPY = 1, TASK_KERNEL = 2 };
enum { DMA_BASE = 0x50000100u };
enum { CTRL=0, STATUS=4, SRC=8, DST=12, BYTES=16, TAG=20, DONE_TAG=24, PROGRESS=32 };

typedef struct {
  uint32_t kind, src, dst, bytes, wait, signal, pid;
} PlanTask;

static uint32_t copy_sync(const PlanTask *task, uint32_t timeout) {
  if (read32(DMA_BASE + STATUS) & 1u)
    return DIE_BAD_CONFIG;
  write32(DMA_BASE + SRC, task->src);
  write32(DMA_BASE + DST, task->dst);
  write32(DMA_BASE + BYTES, task->bytes);
  write32(DMA_BASE + TAG, task->signal);
  memory_fence();
  write32(DMA_BASE + CTRL, 1);
  uint32_t begin = read32(SYSTEM_BASE + SYS_CYCLES);
  uint32_t status;
  while ((status = read32(DMA_BASE + STATUS)) & 1u)
    if (read32(SYSTEM_BASE + SYS_CYCLES) - begin >= timeout)
      return DIE_WAIT_TIMEOUT;
  if ((status & 6u) != 2u || read32(DMA_BASE + DONE_TAG) != task->signal ||
      read32(DMA_BASE + PROGRESS) != task->bytes)
    return DIE_BAD_RESULT;
  memory_fence();  // Success is published only after the writes complete.
  return 0;
}

static uint32_t launch_sync(const PlanTask *task, uint32_t entry, uint32_t n,
                            uint32_t grid, uint32_t timeout) {
  uint32_t csr = coral_address(0, CLUSTER_CSR_ADDRESS);
  uint32_t done = SHARED_BASE + 0xc00u;
  // Use the bases of full-size private views. The kernel computes pid*BLOCK.
  const uint32_t words[] = {2u, 68u, task->pid, 0u, 0u, grid, 1u, 1u, 0u,
                            0x10100u, 0x11000u, 0u, n, 0u, 0u, 0u, done};
  write32(csr, 3);
  write32(csr + 4, entry);
  write32(done, 0);
  for (unsigned i = 0; i < sizeof(words)/sizeof(words[0]); ++i)
    write32(coral_address(0, 0x10000u + 4u*i), words[i]);
  coral_start_mask(1);
  uint32_t result = coral_wait_mask(1, timeout);
  if (result)
    write32(csr, 3);
  return result;
}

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
