// L09.1 Probe 3 (Stage 4): Cross-warp shared-memory tree reduction (BLOCK=16 = 4 warps).
// Compile with -DNO_BARRIER to construct the mandatory negative test.
#include <hip/hip_runtime.h>
#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
#include <cstdio>
#include <vector>
#endif  // !__HIP_DEVICE_COMPILE__

#define BLOCK 16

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

__global__ void reduce_sum(const int* in, int* block_out, int n) {
  __shared__ int buf[BLOCK];
  int t = threadIdx.x;
  int i = blockIdx.x * BLOCK + t;
  buf[t] = (i < n) ? in[i] : 0; // Pad out-of-bounds lanes with 0
#ifndef NO_BARRIER
  __syncthreads();
#endif
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (t < stride)
      buf[t] += buf[t + stride]; // stride < 4 stresses mixed-lane divergence
#ifndef NO_BARRIER
    __syncthreads();
#endif
  }
  if (t == 0)
    block_out[blockIdx.x] = buf[0];
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
int main() {
  for (int n : {16, 17, 31, 250, 256, 1000, 1024}) {
    std::vector<int> in(n);
    int ref = 0;
    for (int i = 0; i < n; ++i) {
      in[i] = (i % 7) - 3;
      ref += in[i];
    }
    int grid = (n + BLOCK - 1) / BLOCK;
    std::vector<int> partial(grid, -9999);

    int *din = nullptr, *dpart = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&din), n * sizeof(int)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dpart), grid * sizeof(int)));
    HIP_CHECK(hipMemcpy(din, in.data(), n * sizeof(int), hipMemcpyHostToDevice));

    reduce_sum<<<grid, BLOCK>>>(din, dpart, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(partial.data(), dpart, grid * sizeof(int), hipMemcpyDeviceToHost));

    int got = 0;
    for (int v : partial)
      got += v;
    if (got != ref) {
      std::fprintf(stderr, "reduction mismatch n=%d got=%d ref=%d\n", n, got, ref);
      return 1;
    }
    HIP_CHECK(hipFree(din));
    HIP_CHECK(hipFree(dpart));
  }
  std::puts("PASS: reduction");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
