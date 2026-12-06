// L09.1 Probe 5a (Stage 6a): Contended histogram (requires A-enabled build: -mattr=+a).
// Compile with -DNON_ATOMIC for the mandatory negative test proving contention catches data races.
#include <hip/hip_runtime.h>
#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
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

__global__ void hist_contended(const int* keys, int* bins, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int b = keys[i];
#ifdef NON_ATOMIC
    bins[b] = bins[b] + 1;
#else
    atomicAdd(&bins[b], 1);
#endif
  }
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
int main() {
  constexpr int kN = 4096;
  constexpr int kBins = 4;
  std::vector<int> keys(kN);
  int ref[kBins] = {};
  for (int i = 0; i < kN; ++i) {
    keys[i] = i % kBins;
    ref[keys[i]]++;
  }

  int *dkeys = nullptr, *dbins = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dkeys), kN * sizeof(int)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dbins), kBins * sizeof(int)));
  HIP_CHECK(hipMemcpy(dkeys, keys.data(), kN * sizeof(int), hipMemcpyHostToDevice));

  constexpr int block = 16;
  for (int round = 0; round < 10; ++round) {
    int zeros[kBins] = {};
    HIP_CHECK(hipMemcpy(dbins, zeros, sizeof(zeros), hipMemcpyHostToDevice));
    hist_contended<<<(kN + block - 1) / block, block>>>(dkeys, dbins, kN);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    int got[kBins] = {};
    HIP_CHECK(hipMemcpy(got, dbins, sizeof(got), hipMemcpyDeviceToHost));
    for (int b = 0; b < kBins; ++b) {
      if (got[b] != ref[b]) {
        std::fprintf(stderr, "histogram mismatch round=%d bin=%d got=%d ref=%d\n",
                     round, b, got[b], ref[b]);
        return 1;
      }
    }
  }
  HIP_CHECK(hipFree(dkeys));
  HIP_CHECK(hipFree(dbins));
  std::puts("PASS: histogram");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
