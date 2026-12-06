// L09.1 Probe 7 (Stage 7): Two-kernel async stream/event pipeline (producer -> event -> consumer).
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

__global__ void produce_scale(const int* in, int* mid, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    mid[i] = in[i] * 3;
}

__global__ void consume_bias(const int* mid, int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = mid[i] + 7;
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
int main() {
  constexpr int n = 37;
  constexpr int block = 8;
  std::vector<int> h_in(n), h_out(n, -1);
  for (int i = 0; i < n; ++i)
    h_in[i] = i + 1;

  int *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_in), n * sizeof(int)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mid), n * sizeof(int)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_out), n * sizeof(int)));

  hipStream_t s_prod = nullptr, s_cons = nullptr;
  hipEvent_t ev_ready = nullptr;
  HIP_CHECK(hipStreamCreate(&s_prod));
  HIP_CHECK(hipStreamCreate(&s_cons));
  HIP_CHECK(hipEventCreate(&ev_ready));

  // Stream A: H2D -> producer -> record event
  HIP_CHECK(hipMemcpyAsync(d_in, h_in.data(), n * sizeof(int),
                           hipMemcpyHostToDevice, s_prod));
  produce_scale<<<(n + block - 1) / block, block, 0, s_prod>>>(d_in, d_mid, n);
  HIP_CHECK(hipEventRecord(ev_ready, s_prod));

  // Stream B: wait event -> consumer -> D2H
#ifndef SKIP_EVENT_WAIT
  HIP_CHECK(hipStreamWaitEvent(s_cons, ev_ready, 0));
#endif
  consume_bias<<<(n + block - 1) / block, block, 0, s_cons>>>(d_mid, d_out, n);
  HIP_CHECK(hipMemcpyAsync(h_out.data(), d_out, n * sizeof(int),
                           hipMemcpyDeviceToHost, s_cons));

  HIP_CHECK(hipStreamSynchronize(s_cons));
  HIP_CHECK(hipStreamSynchronize(s_prod));

  for (int i = 0; i < n; ++i) {
    int ref = h_in[i] * 3 + 7;
    if (h_out[i] != ref) {
      std::fprintf(stderr, "async_pipeline mismatch i=%d got=%d ref=%d\n", i, h_out[i], ref);
      return 1;
    }
  }

  HIP_CHECK(hipEventDestroy(ev_ready));
  HIP_CHECK(hipStreamDestroy(s_prod));
  HIP_CHECK(hipStreamDestroy(s_cons));
  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_mid));
  HIP_CHECK(hipFree(d_out));
  std::puts("PASS: async_pipeline");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
