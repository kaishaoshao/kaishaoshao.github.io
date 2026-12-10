#include "tile_queue.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { COUNT = 257, GRID_KERNEL = 1, TILE_KERNEL = 2, INJECTED_DMA_ERROR = -25 };
typedef struct {
  CoralGrid grid;
  uint32_t ids[75], core_starts[4];
  uint32_t input[COUNT], output[COUNT + 1], staging[2][512];
  uint32_t private_in[2][512], private_out[2][512];
  unsigned dma, kernel_ticks[4], dma_ticks;
  unsigned overlap, final_bytes, partial_failure, failed_copy;
} Fixture;

static unsigned task_core(const NcTask *task) {
  for (unsigned core = 0; core < 4; ++core)
    if (task->core_mask == 1u << core)
      return core;
  assert(!"kernel requires exactly one core");
  return 0;
}

static uint32_t *view(Fixture *state, uint32_t address, unsigned words) {
  const struct {
    uint32_t base;
    unsigned count;
    uint32_t *data;
  } views[] = {
      {CORAL_TIER_INPUT, COUNT, state->input},
      {CORAL_TIER_OUTPUT, COUNT, state->output},
      {0x60010000u, 512, state->staging[0]},
      {0x60011000u, 512, state->staging[1]},
      {0x40010100u, 512, state->private_in[0]},
      {0x40110100u, 512, state->private_in[1]},
      {0x40011000u, 512, state->private_out[0]},
      {0x40111000u, 512, state->private_out[1]},
  };
  assert((address & 3) == 0);
  for (unsigned i = 0; i < sizeof(views) / sizeof(views[0]); ++i) {
    if (address < views[i].base || words > views[i].count)
      continue;
    unsigned start = (address - views[i].base) / 4;
    if (start <= views[i].count - words)
      return views[i].data + start;
  }
  assert(!"DMA outside fixture");
  return NULL;
}

static void mark_overlap(Fixture *state, unsigned dma_core_mask) {
  for (unsigned core = 0; core < 4; ++core)
    if (state->kernel_ticks[core]) {
      assert(!(dma_core_mask & (1u << core)));
      state->overlap++;
    }
}

static int start(void *opaque, const NcTask *task) {
  Fixture *state = opaque;
  if (task->kind == NC_COPY) {
    assert(!state->dma);
    state->dma = task->signal;
    state->dma_ticks = 2;
    mark_overlap(state, task->core_mask);
  } else {
    unsigned core = task_core(task);
    assert(!state->kernel_ticks[core]);
    state->kernel_ticks[core] = 5;
    state->core_starts[core]++;
  }
  return 0;
}

static int poll(void *opaque, const NcTask *task) {
  Fixture *state = opaque;
  if (task->kind == NC_COPY) {
    assert(state->dma == task->signal);
    mark_overlap(state, task->core_mask);
    if (--state->dma_ticks)
      return 0;
    state->dma = 0;
    unsigned words = task->bytes / 4;
    uint32_t *dst = view(state, task->dst, words);
    const uint32_t *src = view(state, task->src, words);
    if (state->partial_failure && task->dst == CORAL_TIER_OUTPUT) {
      assert(words > 1);
      dst[0] = src[0];
      state->failed_copy = task->signal;
      return INJECTED_DMA_ERROR;
    }
    memcpy(dst, src, task->bytes);
    if (task->dst + task->bytes == CORAL_TIER_OUTPUT + COUNT * 4)
      state->final_bytes = task->bytes;
  } else {
    unsigned core = task_core(task);
    assert(state->kernel_ticks[core]);
    if (--state->kernel_ticks[core])
      return 0;
    if (task->kernel_id == GRID_KERNEL) {
      CoralGrid xyz;
      assert(coral_grid_coord(state->grid, task->program_id, &xyz) == 0);
      unsigned id = xyz.x + state->grid.x * (xyz.y + state->grid.y * xyz.z);
      assert(id == task->program_id && !state->ids[id]);
      state->ids[id] = id + 1;
    } else {
      assert(task->kernel_id == TILE_KERNEL && core < 2);
      for (unsigned i = 0; i < task->args[2]; ++i)
        state->private_out[core][i] = state->private_in[core][i] + 7u;
    }
  }
  return 1;
}

static void check_grid(unsigned mask) {
  NcQueue queue;
  nc_queue_init(&queue);
  Fixture state = {.grid = {5, 3, 5}};
  NcBackend backend = {&state, start, poll};
  const uint32_t args[4] = {0};
  assert(coral_dispatch_grid(&queue, &backend, state.grid, mask, GRID_KERNEL, args, 1000) == 0);
  assert(queue.count == 0 && queue.completed == 75);
  for (unsigned i = 0; i < 75; ++i)
    assert(state.ids[i] == i + 1);
  for (unsigned core = 0; core < 4; ++core)
    assert((state.core_starts[core] != 0) == ((mask & (1u << core)) != 0));
  assert(coral_dispatch_grid(&queue, &backend, (CoralGrid){2, 0, 3}, mask,
                             GRID_KERNEL, args, 0) == 0);
  assert(coral_dispatch_grid(&queue, &backend, (CoralGrid){UINT32_MAX, 2, 1}, mask,
                             GRID_KERNEL, args, 0) == NC_INVALID);
  assert(queue.submitted == 75);
}

static void check_tiles(unsigned lanes) {
  NcQueue queue;
  nc_queue_init(&queue);
  Fixture state = {0};
  NcBackend backend = {&state, start, poll};
  state.output[COUNT] = 0xabcddcbau;
  for (unsigned i = 0; i < COUNT; ++i)
    state.input[i] = UINT32_MAX - 3 * i;
  assert(coral_run_i32_tiles(&queue, &backend, COUNT, 16, lanes, TILE_KERNEL, 1000) == 0);
  assert(queue.count == 0 && queue.completed == 68 && queue.high_water <= 8);
  assert(state.final_bytes == 4 && state.output[COUNT] == 0xabcddcbau);
  assert((state.overlap > 0) == (lanes == 2));
  for (unsigned i = 0; i < COUNT; ++i)
    assert(state.input[i] == UINT32_MAX - 3 * i && state.output[i] == state.input[i] + 7u);
}

static void check_recovery(void) {
  NcQueue queue;
  nc_queue_init(&queue);
  Fixture state = {.partial_failure = 1, .input = {42}};
  NcBackend backend = {&state, start, poll};
  assert(coral_run_i32_tiles(&queue, &backend, COUNT, 16, 1, TILE_KERNEL, 1000) ==
         INJECTED_DMA_ERROR);
  assert(queue.failed == 1 && queue.submitted == 4);
  assert(state.output[0] == 49 && state.output[1] == 0); // no published tile
  assert(nc_event_status(&queue, state.failed_copy, NULL) == NC_STALE);
  assert(queue.count == 0 && !state.dma && !state.kernel_ticks[0]);
  // The host fixture is now quiescent; free the retired predecessor tokens.
  for (unsigned i = 0; i < NC_EVENT_CAPACITY; ++i)
    if (queue.events[i].state != NC_FREE)
      assert(nc_event_release(&queue, queue.events[i].token) == 0);
  state.partial_failure = 0;
  assert(coral_run_i32_tiles(&queue, &backend, COUNT, 16, 2, TILE_KERNEL, 1000) == 0);
  assert(nc_event_status(&queue, state.failed_copy, NULL) == NC_STALE);
  assert(state.output[0] == 49 && state.final_bytes == 4);
  assert(coral_run_i32_tiles(&queue, &backend, COUNT, 16, 1, TILE_KERNEL, 0) == NC_EXHAUSTED);
  assert(queue.count == 4); // timeout does not clear queue or free active buffers
}

int main(void) {
  check_grid(1);
  check_grid(5);
  check_grid(15);
  check_tiles(1);
  check_tiles(2);
  check_recovery();
  puts("PASS firmware queue host test: grid, tiles, overlap, partial failure and timeout");
  return 0;
}
