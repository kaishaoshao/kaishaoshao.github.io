// L09.1 Probe 1 (Stage 2): 1D/2D coordinate enumeration + vecadd with tail sentinels.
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

__global__ void vecadd_1d(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    c[i] = a[i] + b[i];
}

__global__ void coords_2d(int* out, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < height)
    out[y * width + x] = y * 1000 + x;
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
int main() {
  constexpr int kPad = 16;
  constexpr float kSentinel = -1234.0f;
  for (int n : {1, 8, 32, 37}) {
    std::vector<float> a(n), b(n), c(n + kPad, kSentinel);
    for (int i = 0; i < n; ++i) {
      a[i] = float(i) * 1.25f;
      b[i] = float(n - i) * 0.5f;
    }
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&da), n * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&db), n * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dc), (n + kPad) * sizeof(float)));
    HIP_CHECK(hipMemcpy(da, a.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, b.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dc, c.data(), (n + kPad) * sizeof(float), hipMemcpyHostToDevice));

    constexpr int block = 8; // 2 warps (<= maxThreadsPerBlock 16)
    vecadd_1d<<<(n + block - 1) / block, block>>>(da, db, dc, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(c.data(), dc, (n + kPad) * sizeof(float), hipMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
      if (std::fabs(c[i] - (a[i] + b[i])) > 1e-5f) {
        std::fprintf(stderr, "vecadd mismatch at n=%d idx=%d\n", n, i);
        return 1;
      }
    }
    for (int i = n; i < n + kPad; ++i) {
      if (c[i] != kSentinel) {
        std::fprintf(stderr, "tail sentinel corrupted at n=%d idx=%d\n", n, i);
        return 1;
      }
    }
    HIP_CHECK(hipFree(da));
    HIP_CHECK(hipFree(db));
    HIP_CHECK(hipFree(dc));
  }

  // 2D grid/block coordinate test: block=(2,4)=8 threads <= 16
  constexpr int W = 7, H = 9;
  std::vector<int> grid2d(W * H, -1);
  int* dg = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dg), grid2d.size() * sizeof(int)));
  dim3 blk2(2, 4, 1);
  dim3 grd2((W + blk2.x - 1) / blk2.x, (H + blk2.y - 1) / blk2.y, 1);
  coords_2d<<<grd2, blk2>>>(dg, W, H);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(grid2d.data(), dg, grid2d.size() * sizeof(int), hipMemcpyDeviceToHost));
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      if (grid2d[y * W + x] != y * 1000 + x) {
        std::fprintf(stderr, "coords_2d mismatch at (%d,%d)\n", x, y);
        return 1;
      }
    }
  }
  HIP_CHECK(hipFree(dg));
  std::puts("PASS: vecadd + coords_2d");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
