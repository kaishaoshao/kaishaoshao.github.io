#ifndef CORAL_TUTORIAL_TILE_QUEUE_H
#define CORAL_TUTORIAL_TILE_QUEUE_H

#include "dispatch.h"

// Pinned fixture data: input in HBF, bytes materialized in a separate DRAM
// output allocation. One or two lanes on independent scratchpad cores.
enum { CORAL_TIER_INPUT = 0x80008000u, CORAL_TIER_OUTPUT = 0x60020000u };

int coral_run_i32_tiles(NcQueue *queue, const NcBackend *backend,
                        uint32_t n, uint32_t block, uint32_t lanes,
                        uint32_t kernel, uint32_t pump_budget);
#endif
