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
