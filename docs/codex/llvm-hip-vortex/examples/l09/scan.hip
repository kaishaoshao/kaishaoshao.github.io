// L09.1 Probe 5b (Stage 6a): Block-level Hillis-Steele inclusive scan (BLOCK=16 = 4 warps).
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

__global__ void block_inclusive_scan(const int* in, int* out, int* block_sums,
                                     int n) {
  __shared__ int tmp[BLOCK];
  int t = threadIdx.x;
  int i = blockIdx.x * BLOCK + t;
  tmp[t] = (i < n) ? in[i] : 0;
  __syncthreads();

  for (int offset = 1; offset < BLOCK; offset <<= 1) {
    int val = (t >= offset) ? tmp[t - offset] : 0;
    __syncthreads(); // Barrier 1: all reads finish before any write
    tmp[t] += val;
    __syncthreads(); // Barrier 2: all writes finish before next stride
  }

  if (i < n)
    out[i] = tmp[t];
  if (t == BLOCK - 1)
    block_sums[blockIdx.x] = tmp[t];
}

__global__ void add_block_offsets(int* out, const int* block_offsets, int n) {
  int i = blockIdx.x * BLOCK + threadIdx.x;
  if (i < n && blockIdx.x > 0)
    out[i] += block_offsets[blockIdx.x - 1];
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
int main() {
  for (int n : {16, 37, 256}) {
    std::vector<int> in(n), out(n, 0);
    for (int i = 0; i < n; ++i)
      in[i] = (i % 5) + 1;
    int grid = (n + BLOCK - 1) / BLOCK;
    std::vector<int> block_sums(grid, 0);

    int *din = nullptr, *dout = nullptr, *dbs = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&din), n * sizeof(int)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dout), n * sizeof(int)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dbs), grid * sizeof(int)));
    HIP_CHECK(hipMemcpy(din, in.data(), n * sizeof(int), hipMemcpyHostToDevice));

    block_inclusive_scan<<<grid, BLOCK>>>(din, dout, dbs, n);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(block_sums.data(), dbs, grid * sizeof(int), hipMemcpyDeviceToHost));
    for (int b = 1; b < grid; ++b)
      block_sums[b] += block_sums[b - 1];
    HIP_CHECK(hipMemcpy(dbs, block_sums.data(), grid * sizeof(int), hipMemcpyHostToDevice));

    add_block_offsets<<<grid, BLOCK>>>(dout, dbs, n);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(out.data(), dout, n * sizeof(int), hipMemcpyDeviceToHost));

    int acc = 0;
    for (int i = 0; i < n; ++i) {
      acc += in[i];
      if (out[i] != acc) {
        std::fprintf(stderr, "scan mismatch n=%d i=%d got=%d ref=%d\n", n, i, out[i], acc);
        return 1;
      }
    }
    HIP_CHECK(hipFree(din));
    HIP_CHECK(hipFree(dout));
    HIP_CHECK(hipFree(dbs));
  }
  std::puts("PASS: scan");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
