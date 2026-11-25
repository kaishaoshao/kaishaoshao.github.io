#include <stdint.h>
#include "task_abi.h"

enum { FP32, BF16, GATHER, SCATTER, TENSOR_GATHER, SORT, SERIAL_ADD,
       JOIN_CAT, MAX_SCAN, HISTOGRAM, DESCRIPTOR_TAIL, SERIAL_CAS };

static float from_bits(uint32_t bits) {
  union { uint32_t u; float f; } word = {.u = bits};
  return word.f;
}

static int indexed_copy(const int32_t *x, const int32_t *indices, int32_t *y,
                        uint32_t n, int scatter) {
  // This lesson validates in-range indices and unique scatter destinations.
  for (uint32_t i = 0; i < n; ++i) {
    if ((uint32_t)indices[i] >= n)
      return 1;
    if (scatter)
      for (uint32_t j = 0; j < i; ++j)
        if (indices[j] == indices[i])
          return 1;
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (scatter)
      y[indices[i]] = x[i];
    else
      y[i] = x[indices[i]];
  }
  return 0;
}

static int tensor_gather(const int32_t *x, const int32_t *indices, int32_t *y,
                         uint32_t rows, uint32_t cols, uint32_t ir, uint32_t ic,
                         uint32_t axis) {
  if (axis > 1 || (axis == 0 && ic != cols) || (axis == 1 && ir != rows))
    return 1;
  uint32_t extent = axis == 0 ? rows : cols;
  for (uint32_t i = 0; i < ir * ic; ++i)
    if ((uint32_t)indices[i] >= extent)
      return 1;
  for (uint32_t r = 0; r < ir; ++r)
    for (uint32_t c = 0; c < ic; ++c) {
      uint32_t i = r * ic + c;
      uint32_t index = (uint32_t)indices[i];
      y[i] = axis == 0 ? x[index * cols + c] : x[r * cols + index];
    }
  return 0;
}

// Scalar expansion of the two orderings of the masked input halves.
static void join_cat(const int32_t *x, int32_t *y, uint32_t n, uint32_t block) {
  for (uint32_t lane = 0; lane < block; ++lane) {
    int32_t left = lane < n ? x[lane] : 0;
    int32_t right = lane < n ? x[n + lane] : 0;
    y[2 * lane] = left;
    y[2 * lane + 1] = right;
    y[2 * block + lane] = right;
    y[3 * block + lane] = left;
  }
}

static void max_scan(const int32_t *x, int32_t *y, uint32_t n, int reverse) {
  int32_t maximum = INT32_MIN;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t lane = reverse ? n - i - 1 : i;
    if (x[lane] > maximum)
      maximum = x[lane];
    y[lane] = maximum;
  }
}

static void masked_histogram(const int32_t *x, int32_t *y, uint32_t n, uint32_t bins) {
  for (uint32_t bin = 0; bin < bins; ++bin)
    y[bin] = 0;
  for (uint32_t lane = 0; lane < n; ++lane) {
    uint32_t bin = (uint32_t)x[lane];
    if (bin < bins)
      ++y[bin];
  }
}

static void descriptor_tail(const int32_t *x, int32_t *y, uint32_t rows) {
  for (uint32_t row = 0; row < 2; ++row) {
    uint32_t source_row = 2 + row;
    for (uint32_t col = 0; col < 8; ++col)
      y[row * 8 + col] = source_row < rows ? x[source_row * 12 + col] : 0;
  }
}

void kernel_entry(const void *frame) {
  const NcKernelArgsV3 *args = frame;
  if (args->abi != 3 || args->size != sizeof(*args) || args->binding_count != 3 ||
      args->scalar_count != 6)
    return;
  const uint32_t *s = args->scalars;
  void *x = (void *)(uintptr_t)args->bindings[0];
  const int32_t *indices = (const int32_t *)(uintptr_t)args->bindings[1];
  void *y = (void *)(uintptr_t)args->bindings[2];
  switch (s[0]) {
    case FP32:
      for (uint32_t i = 0; i < s[1]; ++i)
        ((float *)y)[i] = ((const float *)x)[i] + from_bits(s[2]);
      break;
    case BF16:
      for (uint32_t i = 0; i < s[1]; ++i)
        ((float *)y)[i] = from_bits((uint32_t)((const uint16_t *)x)[i] << 16) + 0.5f;
      break;
    case GATHER:
    case SCATTER:
      if (indexed_copy(x, indices, y, s[1], s[0] == SCATTER))
        return;
      break;
    case TENSOR_GATHER:
      if (tensor_gather(x, indices, y, s[1], s[2], s[3], s[4], s[5]))
        return;
      break;
    case SORT: {
      int32_t *output = y;
      const int32_t *input = x;
      for (uint32_t i = 0; i < s[1]; ++i) {
        uint32_t j = i;
        int32_t value = input[i];
        while (j && output[j - 1] < value) {
          output[j] = output[j - 1];
          --j;
        }
        output[j] = value;
      }
      break;
    }
    case SERIAL_ADD: {
      // Single-program reference for (old, new). Concurrent atomicity requires
      // a target implementation and a different regression with competition.
      uint32_t old = *(uint32_t *)x;
      *(uint32_t *)x = old + s[1];
      *(uint32_t *)y = old;
      break;
    }
    case JOIN_CAT:
      join_cat(x, y, s[1], s[2]);
      break;
    case MAX_SCAN:
      if (s[2] != 0)
        return;
      max_scan(x, y, s[1], s[3]);
      break;
    case HISTOGRAM:
      masked_histogram(x, y, s[1], s[2]);
      break;
    case DESCRIPTOR_TAIL:
      if (s[2] != 1)
        return;
      descriptor_tail(x, y, s[1]);
      break;
    case SERIAL_CAS: {
      // Numerical reference for one isolated caller. No hardware atomicity
      // or barrier behavior is inferred from this fixture.
      uint32_t old = *(uint32_t *)x;
      if (old == s[1])
        *(uint32_t *)x = s[2];
      *(uint32_t *)y = old;
      break;
    }
    default: return;
  }
  __asm__ volatile("fence rw,rw" ::: "memory");
  *(volatile uint32_t *)(uintptr_t)args->done = 1;
}
