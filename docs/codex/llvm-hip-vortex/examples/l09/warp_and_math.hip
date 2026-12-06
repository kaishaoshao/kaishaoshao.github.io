// L09.1 Probe 6 (Stage 6b): Warp Vote/Shuffle (4-lane baseline) + device math (sqrtf / expf).
// Exercises L06.4: pred != 0 normalization (pred=2), 4-lane __shfl_down reduction,
// hardware fsqrt.s (-fno-math-errno), and baremetal libm expf linking.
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

__global__ void warp_and_math_probe(const float* in, float* math_out,
                                    int* vote_out, int* shfl_out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  // 1) Vote with non-0/1 truthy integer (2) to catch missing (pred != 0) normalization!
  int pred = ((threadIdx.x % 2) == 0) ? 2 : 0;
  int any_res = __any(pred);
  int all_res = __all(pred);
  uint64_t bal = __ballot(pred);
  if ((threadIdx.x % warpSize) == 0)
    vote_out[i / warpSize] = (any_res << 8) | (all_res << 4) | int(bal & 0xFu);

  // 2) 4-lane warp reduction via VX_SHFL_DOWN (zero LMEM, zero __syncthreads)
  int v = int(threadIdx.x % warpSize) + 1; // lanes hold 1, 2, 3, 4 -> sum = 10
  for (int offset = warpSize >> 1; offset > 0; offset >>= 1)
    v += __shfl_down(v, offset);
  if ((threadIdx.x % warpSize) == 0)
    shfl_out[i / warpSize] = v;

  // 3) Device math: hardware fsqrt.s + SIMT libm expf (via __device__ wrappers in header)
  float x = in[i];
  math_out[i] = vx_sqrtf(x + 1.0f) + vx_expf(-0.25f * x);
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
int main() {
  constexpr int n = 16; // 4 warps * 4 lanes
  constexpr int warps = n / 4;
  std::vector<float> in(n), mout(n, 0.0f);
  std::vector<int> vout(warps, 0), sout(warps, 0);
  for (int i = 0; i < n; ++i)
    in[i] = float(i) * 0.5f;

  float *din = nullptr, *dmout = nullptr;
  int *dvout = nullptr, *dsout = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&din), n * sizeof(float)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dmout), n * sizeof(float)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dvout), warps * sizeof(int)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dsout), warps * sizeof(int)));
  HIP_CHECK(hipMemcpy(din, in.data(), n * sizeof(float), hipMemcpyHostToDevice));

  warp_and_math_probe<<<1, 16>>>(din, dmout, dvout, dsout, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(mout.data(), dmout, n * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(vout.data(), dvout, warps * sizeof(int), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(sout.data(), dsout, warps * sizeof(int), hipMemcpyDeviceToHost));

  for (int w = 0; w < warps; ++w) {
    // Expected: any=1 (<<8), all=0 (<<4), ballot=0b0101 (5) -> 0x105; shfl sum = 10
    if (vout[w] != 0x105) {
      std::fprintf(stderr, "vote mismatch warp=%d got=0x%x ref=0x105\n", w, vout[w]);
      return 1;
    }
    if (sout[w] != 10) {
      std::fprintf(stderr, "shfl sum mismatch warp=%d got=%d ref=10\n", w, sout[w]);
      return 1;
    }
  }
  for (int i = 0; i < n; ++i) {
    float ref = std::sqrt(in[i] + 1.0f) + std::exp(-0.25f * in[i]);
    if (std::fabs(mout[i] - ref) > 1e-4f + 1e-4f * std::fabs(ref)) {
      std::fprintf(stderr, "math mismatch i=%d got=%f ref=%f\n", i, mout[i], ref);
      return 1;
    }
  }
  HIP_CHECK(hipFree(din));
  HIP_CHECK(hipFree(dmout));
  HIP_CHECK(hipFree(dvout));
  HIP_CHECK(hipFree(dsout));
  std::puts("PASS: warp_and_math");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
