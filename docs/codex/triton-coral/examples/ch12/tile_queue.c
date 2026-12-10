#include "tile_queue.h"

// Four events per lane: input in DRAM, input in DTCM, kernel, result in DRAM.
enum { COPIES_AND_KERNEL = 4 };

static int submit_tile(NcQueue *queue, uint32_t pid, uint32_t grid,
                       uint32_t first, uint32_t count, uint32_t lane,
                       uint32_t n, uint32_t kernel, uint32_t *events) {
  uint32_t bytes = count * 4;
  uint32_t offset = first * 4;

  // Unlike the serial Chapter 9 reference, scratch no longer grows with pid.
  // Use two disjoint DRAM staging intervals and one DTCM pair per core.
  uint32_t staging = 0x60010000u + 0x1000u * lane;
  uint32_t private_in = 0x40010100u + 0x100000u * lane;
  uint32_t private_out = 0x40011000u + 0x100000u * lane;
  NcTask tasks[COPIES_AND_KERNEL] = {
      {.kind = NC_COPY, .src = CORAL_TIER_INPUT + offset, .dst = staging, .bytes = bytes},
      {.kind = NC_COPY, .src = staging, .dst = private_in, .bytes = bytes},
      {.kind = NC_KERNEL, .core_mask = 1u << lane, .kernel_id = kernel,
       .program_id = pid, .grid = grid,
       // This device leaf uses local tile indexes. Global pid is still retained
       // in the frame and in the execution trace.
       .args = {0x10100u, 0x11000u, count, n}},
      {.kind = NC_COPY, .src = private_out, .dst = CORAL_TIER_OUTPUT + offset, .bytes = bytes},
  };

  for (unsigned i = 0; i < COPIES_AND_KERNEL; ++i) {
    int result = nc_event_reserve(queue, &events[i]);
    if (result) {
      for (unsigned reserved = 0; reserved < i; ++reserved)
        nc_event_release(queue, events[reserved]);
      return result;
    }
  }
  for (unsigned i = 0; i < COPIES_AND_KERNEL; ++i) {
    tasks[i].wait[0] = i ? events[i - 1] : 0;
    tasks[i].signal = events[i];
    int result = nc_submit(queue, &tasks[i]);
    if (result) {
      // Submitted tasks are owned by the queue. The caller must quiesce
      // the backend before clearing them and reusing memory.
      for (unsigned unsubmitted = i; unsubmitted < COPIES_AND_KERNEL; ++unsubmitted)
        nc_event_release(queue, events[unsubmitted]);
      return result;
    }
  }
  return 0;
}

static int retire_tile(NcQueue *queue, const NcBackend *backend, uint32_t *events,
                       uint32_t *pump_budget) {
  // Wait for copy-out, which also drops references to predecessor events.
  int result = coral_wait_event(queue, backend, events[3], pump_budget);
  if (result)
    return result;
  for (unsigned i = 0; i < COPIES_AND_KERNEL - 1; ++i) {
    result = nc_event_release(queue, events[i]);
    if (result)
      return result;
  }
  events[3] = 0;
  return 0;
}

int coral_run_i32_tiles(NcQueue *queue, const NcBackend *backend,
                        uint32_t n, uint32_t block, uint32_t lanes,
                        uint32_t kernel, uint32_t pump_budget) {
  // Fixture reservation: each private input span starts 0xf00 before output.
  // 512 i32s fit, and <= 960 outputs fit the allocated staging/output ranges.
  if (!queue || !backend || !backend->start || !backend->poll || queue->count ||
      !n || n > 960 || !block || block > 512 || (block & (block - 1)) ||
      !lanes || lanes > 2 || !kernel)
    return NC_INVALID;
  uint32_t events[2][COPIES_AND_KERNEL] = {{0}};
  uint32_t grid = (n + block - 1) / block;
  for (uint32_t pid = 0; pid < grid; ++pid) {
    uint32_t lane = pid % lanes;
    if (events[lane][3]) {
      int result = retire_tile(queue, backend, events[lane], &pump_budget);
      if (result)
        return result;
    }
    uint32_t first = pid * block;
    uint32_t count = n - first < block ? n - first : block;
    int result = submit_tile(queue, pid, grid, first, count, lane, n, kernel,
                             events[lane]);
    if (result)
      return result;
  }
  for (uint32_t lane = 0; lane < lanes; ++lane)
    if (events[lane][3]) {
      int result = retire_tile(queue, backend, events[lane], &pump_budget);
      if (result)
        return result;
    }
  return 0;
}
