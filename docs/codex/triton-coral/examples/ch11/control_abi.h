#ifndef CORAL_TUTORIAL_CONTROL_ABI_H
#define CORAL_TUTORIAL_CONTROL_ABI_H
#include "dispatch.h"

typedef struct {
  NcQueue *queue;
  CoralLaunchContext launch;
  uint32_t pump_budget;
} CoralControl;
enum { CORAL_MEMORY_HBF=1, CORAL_MEMORY_DRAM=2, CORAL_MEMORY_DTCM=3 };

// Parameters in the generated RV32 control program are all i32 words.
void coral_plan_copy(uint32_t handle, uint32_t src, uint32_t dst, uint32_t bytes,
                     uint32_t from, uint32_t to, uint32_t owner);
void coral_plan_launch(uint32_t handle, uint32_t kernel, uint32_t gx, uint32_t gy,
                       uint32_t gz, uint32_t mask, uint32_t x, uint32_t y,
                       uint32_t n, uint32_t delta);
#endif
