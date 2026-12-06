// L09.1 Probe 2 (Stage 3): Five-control-flow SIMT stress suite.
// Exercises: single-arm if, if/else, multiple early returns, nested shared IPDOM LIFO join,
// FP select (Zicond bitcast), and -O0 non-inlined __device__ helper divergence.
#include <hip/hip_runtime.h>
#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
#include <cmath>
#include <cstdio>
#include <vector>
#endif  // !__HIP_DEVICE_COMPILE__

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    hipError_t err = (call);                                                   \
    if (err != hipSuccess) {                                                   \
      std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err));  \
      return 1;                                                                \
    }                                                                          \
  } while (false)
#endif  // !__HIP_DEVICE_COMPILE__

__device__ __attribute__((noinline)) float branchy_helper(float x, int idx) {
  if (idx & 1)
    return x * 2.0f + 1.0f;
  return x - 0.5f;
}

__global__ void control_flow_probe(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return; // Early exit 1 -> %UnifiedReturnBlock

  float v = in[i];
  if (v < 0.0f) { // Outer divergence
    if ((i % 3) == 0) { // Inner divergence sharing %UnifiedReturnBlock IPDOM
      out[i] = branchy_helper(-v, i);
      return; // Early exit 2
    }
    v = -v * 0.5f;
  } else {
    // Pure FP select -> exercises L05.3 bitcast + Zicond (no unprotected beq!)
    v = (v > 10.0f) ? (v * 0.25f) : (v + 3.0f);
  }
  out[i] = v;
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
static float ref_eval(float v, int i) {
  if (v < 0.0f) {
    if ((i % 3) == 0) {
      float x = -v;
      return (i & 1) ? (x * 2.0f + 1.0f) : (x - 0.5f);
    }
    return -v * 0.5f;
  }
  return (v > 10.0f) ? (v * 0.25f) : (v + 3.0f);
}

int main() {
  constexpr int kPad = 16;
  constexpr float kSentinel = -1234.0f;

  for (int n : {32, 36, 37, 40}) {
    std::vector<float> in(n), out(n + kPad, kSentinel);
    for (int i = 0; i < n; ++i)
      in[i] = ((i % 2) == 0 ? -1.0f : 1.0f) * float((i * 5) % 19 - 2);

    float *din = nullptr, *dout = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&din), n * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dout), (n + kPad) * sizeof(float)));
    HIP_CHECK(hipMemcpy(din, in.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dout, out.data(), (n + kPad) * sizeof(float), hipMemcpyHostToDevice));

    constexpr int block = 8;
    control_flow_probe<<<(n + block - 1) / block, block>>>(din, dout, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(out.data(), dout, (n + kPad) * sizeof(float), hipMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
      float ref = ref_eval(in[i], i);
      if (std::fabs(out[i] - ref) > 1e-4f) {
        std::fprintf(stderr, "control_flow mismatch n=%d i=%d got=%f ref=%f\n",
                     n, i, out[i], ref);
        return 1;
      }
    }
    for (int i = n; i < n + kPad; ++i) {
      if (out[i] != kSentinel) {
        std::fprintf(stderr, "sentinel corrupted n=%d i=%d\n", n, i);
        return 1;
      }
    }
    HIP_CHECK(hipFree(din));
    HIP_CHECK(hipFree(dout));
  }
  std::puts("PASS: control_flow_suite");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
