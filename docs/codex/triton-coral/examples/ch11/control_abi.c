#include "control_abi.h"

static int in_span(uint32_t address, uint32_t size, uint32_t lo, uint32_t hi) {
  return size && size <= hi - lo && address >= lo && address <= hi - size;
}

static int in_region(uint32_t address, uint32_t bytes, uint32_t region,
                     uint32_t owner) {
  switch (region) {
    case CORAL_MEMORY_HBF:
      return in_span(address, bytes, 0x80000000u, 0xc0000000u);
    case CORAL_MEMORY_DRAM:
      return in_span(address, bytes, 0x60000000u, 0x70000000u);
    case CORAL_MEMORY_DTCM: {
      if (owner > 3)
        return 0;
      uint32_t core = owner << 20;
      return in_span(address, bytes, 0x40010100u + core, 0x40017000u + core);
    }
    default:
      return 0;
  }
}

void coral_plan_copy(uint32_t handle, uint32_t src, uint32_t dst, uint32_t bytes,
                     uint32_t from, uint32_t to, uint32_t owner) {
  CoralControl *control = (CoralControl *)(uintptr_t)handle;
  if (!control || !control->queue || control->queue->count ||
      ((src | dst | bytes) & 3u) ||
      !((from == CORAL_MEMORY_HBF && to == CORAL_MEMORY_DRAM) ||
        (from == CORAL_MEMORY_DRAM && to == CORAL_MEMORY_DTCM) ||
        (from == CORAL_MEMORY_DTCM && to == CORAL_MEMORY_DRAM)) ||
      !in_region(src, bytes, from, owner) || !in_region(dst, bytes, to, owner))
    __builtin_trap();

  uint32_t token;
  if (nc_event_reserve(control->queue, &token))
    __builtin_trap();
  NcTask task = {.kind = NC_COPY, .src = src, .dst = dst, .bytes = bytes, .signal = token};
  NcBackend backend = coral_mmio_backend(&control->launch);
  if (nc_submit(control->queue, &task)) {
    nc_event_release(control->queue, token);
    __builtin_trap();
  }
  uint32_t budget = control->pump_budget;
  if (coral_wait_event(control->queue, &backend, token, &budget))
    __builtin_trap();
}

void coral_plan_launch(uint32_t handle, uint32_t kernel, uint32_t gx, uint32_t gy,
                       uint32_t gz, uint32_t mask, uint32_t x, uint32_t y,
                       uint32_t n, uint32_t delta) {
  CoralControl *control = (CoralControl *)(uintptr_t)handle;
  if (!control || kernel != control->launch.kernel)
    __builtin_trap();
  control->launch.grid = (CoralGrid){gx, gy, gz};
  NcBackend backend = coral_mmio_backend(&control->launch);
  const uint32_t args[] = {x, y, n, delta};
  if (coral_dispatch_grid(control->queue, &backend, control->launch.grid, mask,
                          kernel, args, control->pump_budget))
    __builtin_trap();
}
