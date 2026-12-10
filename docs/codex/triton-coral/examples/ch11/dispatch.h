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
