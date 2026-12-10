// Build in the PicoRV32 control firmware against the pinned platform header.
#include "dispatch.h"
#include "platform.h"
#include "../../device/task_abi.h"

enum { DMA_BASE = 0x50000100u };
enum { CTRL = 0, STATUS = 4, SRC = 8, DST = 12, BYTES = 16,
       TAG = 20, DONE_TAG = 24, PROGRESS = 32 };
enum { DMA_BUSY = 1, DMA_DONE = 2, DMA_FAILED = 4 };
enum { CORAL_DMA_ERROR = -20, CORAL_CORE_ERROR = -21 };

// The context lives in the dispatcher for its entire submission. Grid and
// kernel ID describe the one device image already loaded on each chosen core.
static int start_task(void *opaque, const NcTask *task) {
  const CoralLaunchContext *context = opaque;
  if (task->kind == NC_COPY) {
    if (read32(DMA_BASE + STATUS) & DMA_BUSY)
      return 1;
    write32(DMA_BASE + SRC, task->src);
    write32(DMA_BASE + DST, task->dst);
    write32(DMA_BASE + BYTES, task->bytes);
    write32(DMA_BASE + TAG, task->signal);
    memory_fence();
    write32(DMA_BASE + CTRL, 1);
    return 0;
  }

  if (!task->core_mask || (task->core_mask & (task->core_mask - 1)) ||
      task->kernel_id != context->kernel)
    return NC_INVALID;
  unsigned core = (unsigned)__builtin_ctz(task->core_mask);
  CoralGrid coord;
  if (coral_grid_coord(context->grid, task->program_id, &coord))
    return NC_INVALID;
  uint32_t done = SHARED_BASE + 0xc00u + 4u * core;
  write32(coral_address(core, CLUSTER_CSR_ADDRESS), 3);
  write32(done, 0);
  // This lesson's frame maps args[0:2] to pointers, args[2:4] to i32 scalars.
  const uint32_t frame[] = {
      2, sizeof(NcKernelArgs),
      coord.x, coord.y, coord.z, context->grid.x, context->grid.y, context->grid.z,
      core, task->args[0], task->args[1], 0,
      task->args[2], task->args[3], 0, 0, done,
  };
  _Static_assert(sizeof(frame) == sizeof(NcKernelArgs), "unexpected v2 frame layout");
  for (unsigned i = 0; i < sizeof(frame) / sizeof(frame[0]); ++i)
    write32(coral_address(core, NC_ARGS_ADDRESS + 4u * i), frame[i]);
  coral_start_mask(task->core_mask);
  return 0;
}

static int poll_task(void *opaque, const NcTask *task) {
  (void)opaque;
  if (task->kind == NC_COPY) {
    unsigned status = read32(DMA_BASE + STATUS);
    if (status & DMA_BUSY)
      return 0;
    if (!(status & DMA_DONE) || (status & DMA_FAILED) ||
        read32(DMA_BASE + DONE_TAG) != task->signal ||
        read32(DMA_BASE + PROGRESS) != task->bytes)
      return CORAL_DMA_ERROR;
  } else {
    unsigned core = (unsigned)__builtin_ctz(task->core_mask);
    if ((read32(SYSTEM_BASE + SYS_FAULT) & task->core_mask) ||
        read32(coral_address(core, CLUSTER_CSR_ADDRESS + 0x10c)))
      return CORAL_CORE_ERROR;
    if (read32(SHARED_BASE + 0xc00u + 4u * core) != 1 ||
        !(read32(SYSTEM_BASE + SYS_WFI) & task->core_mask))
      return 0;
  }
  memory_fence();
  return 1; // nc_pump publishes the event after this return.
}

NcBackend coral_mmio_backend(CoralLaunchContext *context) {
  return (NcBackend){.context = context, .start = start_task, .poll = poll_task};
}
