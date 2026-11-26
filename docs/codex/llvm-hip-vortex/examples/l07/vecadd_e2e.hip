// Canonical Chapter 7 end-to-end target program (L07.3).
// 37 elements, block=8 (last warp is 1-active / 3-inactive mixed-lane divergence).
// Target command: clang++ -mcpu=vortex vecadd_e2e.hip -o vecadd && ./vecadd
#include <hip/hip_runtime.h>
#include <cstdio>

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t error = (call);                                           \
    if (error != hipSuccess) {                                                 \
      std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error));       \
      return 1;                                                                \
    }                                                                          \
  } while (false)

__global__ void vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    c[i] = a[i] + b[i];
}

int main() {
  constexpr int n = 37;
  constexpr int pad = 16; // tail sentinel slots to catch out-of-bounds lane stores
  constexpr float kSentinel = -1234.0f;

  float a[n], b[n], c[n + pad];
  for (int i = 0; i < n; ++i) {
    a[i] = float(i);
    b[i] = float(2 * i);
  }
  for (int i = 0; i < n + pad; ++i)
    c[i] = kSentinel;

  float *da = nullptr, *db = nullptr, *dc = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&da), sizeof(a)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&db), sizeof(b)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dc), sizeof(c)));
  HIP_CHECK(hipMemcpy(da, a, sizeof(a), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(db, b, sizeof(b), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dc, c, sizeof(c), hipMemcpyHostToDevice));

  constexpr int block = 8; // <= maxThreadsPerBlock (16)
  vecadd<<<(n + block - 1) / block, block>>>(da, db, dc, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(c, dc, sizeof(c), hipMemcpyDeviceToHost));

  bool ok = true;
  for (int i = 0; i < n; ++i)
    ok = ok && (c[i] == a[i] + b[i]);
  for (int i = n; i < n + pad; ++i)
    ok = ok && (c[i] == kSentinel);

  HIP_CHECK(hipFree(da));
  HIP_CHECK(hipFree(db));
  HIP_CHECK(hipFree(dc));
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
