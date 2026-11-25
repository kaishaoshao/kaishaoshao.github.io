#include <stdint.h>

static float from_bits(uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}

static uint32_t to_bits(float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Contract: x <= 0 after subtracting the row maximum. Masked lanes are skipped.
static float exp_nonpositive(float x) {
  if (x <= -104.0f)
    return 0.0f;
  int32_t k = (int32_t)(x * 0x1.715476p+0f);
  float r = (x - k * 0x1.62e400p-1f) - k * 0x1.7f7d1cp-20f;
  float p = 1.0f / 40320.0f;
  p = 1.0f / 5040.0f + r * p;
  p = 1.0f / 720.0f + r * p;
  p = 1.0f / 120.0f + r * p;
  p = 1.0f / 24.0f + r * p;
  p = 1.0f / 6.0f + r * p;
  p = 0.5f + r * p;
  p = 1.0f + r * p;
  p = 1.0f + r * p;
  if (k >= -126)
    return p * from_bits((uint32_t)(k + 127) << 23);
  // Keep the first product normal. The final multiply rounds the subnormal once.
  return (p * from_bits((uint32_t)(k + 253) << 23)) * 0x1p-126f;
}

int coral_softmax_row_f32(const float *x, float *y, uint32_t cols) {
  if (cols == 0)
    return 0;
  float maximum = x[0];
  for (uint32_t c = 0; c < cols; ++c) {
    if ((to_bits(x[c]) & 0x7f800000u) == 0x7f800000u)
      return -1;  // This device leaf accepts finite input rows.
    if (x[c] > maximum)
      maximum = x[c];
  }
  float sum = 0.0f;
  for (uint32_t c = 0; c < cols; ++c) {
    float value = exp_nonpositive(x[c] - maximum);
    y[c] = value;
    sum += value;
  }
  for (uint32_t c = 0; c < cols; ++c)
    y[c] /= sum;
  return 0;
}

uint32_t coral_philox_u32(uint64_t seed, uint32_t offset) {
  uint32_t key0 = (uint32_t)seed, key1 = (uint32_t)(seed >> 32);
  uint32_t c0 = offset, c1 = 0, c2 = 0, c3 = 0;
  for (unsigned round = 0; round < 10; ++round) {
    // Preserve both halves. RV32M implements the high halves with mulhu.
    uint64_t a = (uint64_t)0xd2511f53u * c0;
    uint64_t b = (uint64_t)0xcd9e8d57u * c2;
    c0 = (uint32_t)(b >> 32) ^ c1 ^ key0;
    c2 = (uint32_t)(a >> 32) ^ c3 ^ key1;
    c1 = (uint32_t)b;
    c3 = (uint32_t)a;
    key0 += 0x9e3779b9u;
    key1 += 0xbb67ae85u;
  }
  return c0;
}

int coral_seeded_dropout_f32(const float *x, float *y, uint32_t n,
                             uint32_t offset, uint64_t seed, float p) {
  if (!(p >= 0.0f && p < 1.0f))
    return -1;
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t bits = coral_philox_u32(seed, offset + i);
    uint32_t folded = (bits & 0x80000000u) ? ~bits : bits;
    float random = (float)folded * 4.6566127342e-10f;
    y[i] = random > p ? x[i] / (1.0f - p) : 0.0f;
  }
  return 0;
}

// One row of the forward kernel. The launcher owns the input/layout bounds.
int coral_layer_norm_row_f32(const float *x, const float *weight, const float *bias,
                              float *y, float *stats, uint32_t cols, float eps) {
  if (cols == 0 || !(eps > 0.0f) || (to_bits(eps) & 0x7f800000u) == 0x7f800000u)
    return -1;
  float sum = 0.0f;
  for (uint32_t c = 0; c < cols; ++c)
    sum += x[c];
  float mean = sum / (float)cols;
  float squares = 0.0f;
  for (uint32_t c = 0; c < cols; ++c) {
    float delta = x[c] - mean;
    squares += delta * delta;
  }
  float rstd = 1.0f / __builtin_sqrtf(squares / (float)cols + eps);
  for (uint32_t c = 0; c < cols; ++c)
    y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
  stats[0] = mean;
  stats[1] = rstd;
  return 0;
}

float coral_half_to_float(uint16_t bits) {
  uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
  unsigned exp = (bits >> 10) & 31u;
  uint32_t mantissa = bits & 0x3ffu;
  if (exp == 31)
    return from_bits(sign | 0x7f800000u | (mantissa << 13));
  if (exp != 0)
    return from_bits(sign | ((exp + 112u) << 23) | (mantissa << 13));
  if (mantissa == 0)
    return from_bits(sign);
  // Normalize the binary16 subnormal before constructing binary32 fields.
  int32_t exponent = 113;
  while ((mantissa & 0x400u) == 0) {
    mantissa <<= 1;
    --exponent;
  }
  return from_bits(sign | ((uint32_t)exponent << 23) | ((mantissa & 0x3ffu) << 13));
}

void coral_dot_f16_f32(const uint16_t *a, const uint16_t *b, float *c,
                       uint32_t m, uint32_t n, uint32_t k,
                       uint32_t sa, uint32_t sb, uint32_t sc) {
  // C contains the incoming accumulator. Call again with the next K slice.
  for (uint32_t row = 0; row < m; ++row) {
    for (uint32_t col = 0; col < n; ++col) {
      float acc = c[row * sc + col];
      for (uint32_t step = 0; step < k; ++step)
        acc += coral_half_to_float(a[row * sa + step]) *
               coral_half_to_float(b[step * sb + col]);
      c[row * sc + col] = acc;
    }
  }
}
