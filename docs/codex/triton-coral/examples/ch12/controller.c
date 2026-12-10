#include "platform.h"
#include "tile_queue.h"
#include "tile_image.h"

enum { COUNT = 257, BLOCK = 16, KERNEL = 1 };
#ifndef CORAL_LANES
#define CORAL_LANES 2
#endif

static NcQueue queue;

void control_main(void) {
  if (read32(SYSTEM_BASE + SYS_ID) != 0x434f5241u)
    die_finish(DIE_BAD_CONFIG);
  // The loader must seed HBF with the words from hbf-input.bin before boot.
  const uint32_t guard = 0x5aa55aa5u;
  write32(CORAL_TIER_OUTPUT - 4u, guard);
  write32(CORAL_TIER_OUTPUT + 4u * COUNT, guard);
  for (unsigned i = 0; i < COUNT; ++i)
    write32(CORAL_TIER_OUTPUT + 4u * i, 0xdeadbeefu);
  coral_load(tile_image, sizeof(tile_image) / sizeof(tile_image[0]), TILE_ENTRY);
  CoralLaunchContext context = {.grid = {(COUNT + BLOCK - 1) / BLOCK, 1, 1},
                                .kernel = KERNEL};
  NcBackend backend = coral_mmio_backend(&context);
  nc_queue_init(&queue);
  unsigned before = read32(SYSTEM_BASE + SYS_LAUNCHES);
  int error = coral_run_i32_tiles(&queue, &backend, COUNT, BLOCK, CORAL_LANES, KERNEL, 100000);
  if (error) {
    write32(SYSTEM_BASE + SYS_PHASE, (uint32_t)error);
    die_finish(DIE_BAD_RESULT);
  }
  if (read32(SYSTEM_BASE + SYS_LAUNCHES) - before != context.grid.x ||
      read32(CORAL_TIER_OUTPUT - 4u) != guard ||
      read32(CORAL_TIER_OUTPUT + 4u * COUNT) != guard)
    die_finish(DIE_BAD_RESULT);
  for (unsigned i = 0; i < COUNT; ++i)
    if (read32(CORAL_TIER_OUTPUT + 4u * i) != 3u * i + 8u)
      die_finish(DIE_BAD_RESULT);
  die_finish(DIE_PASS);
}
