// L09.1 Probe 4 (Stage 5): Tiled SGEMM adapted for maxThreadsPerBlock=16 (T=4, 4x4=16 threads).
// Uses +1 column padding on shared tiles to avoid LMEM bank conflicts (L08.3).
// Compile with -DNO_SECOND_BARRIER for the mandatory negative test.
#include <hip/hip_runtime.h>
#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
#include <cmath>
#include <cstdio>
#include <vector>
#endif  // !__HIP_DEVICE_COMPILE__

#define T 4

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

__global__ void tiled_sgemm(const float* A, const float* B, float* C, int M,
                            int N, int K) {
  __shared__ float As[T][T + 1];
  __shared__ float Bs[T][T + 1];

  int row = blockIdx.y * T + threadIdx.y;
  int col = blockIdx.x * T + threadIdx.x;
  float acc = 0.0f;

  for (int k0 = 0; k0 < K; k0 += T) {
    int tx = static_cast<int>(threadIdx.x);
    int ty = static_cast<int>(threadIdx.y);
    As[ty][tx] = (row < M && (k0 + tx) < K) ? A[row * K + k0 + tx] : 0.0f;
    Bs[ty][tx] = ((k0 + ty) < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
    __syncthreads(); // Barrier 1: tile loaded
#pragma unroll
    for (int k = 0; k < T; ++k)
      acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
#ifndef NO_SECOND_BARRIER
    __syncthreads(); // Barrier 2: tile consumed before overwrite
#endif
  }

  if (row < M && col < N)
    C[row * N + col] = acc;
}

#ifndef __HIP_DEVICE_COMPILE__  // host-only section (stdlib / checks / main)
static bool test_case(int M, int N, int K) {
  std::vector<float> A(M * K), B(K * N), C(M * N, -1.0f);
  for (int i = 0; i < M * K; ++i)
    A[i] = float((i % 7) - 3) * 0.25f;
  for (int i = 0; i < K * N; ++i)
    B[i] = float((i % 5) - 2) * 0.5f;

  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&dA), A.size() * sizeof(float)) != hipSuccess) return false;
  if (hipMalloc(reinterpret_cast<void**>(&dB), B.size() * sizeof(float)) != hipSuccess) return false;
  if (hipMalloc(reinterpret_cast<void**>(&dC), C.size() * sizeof(float)) != hipSuccess) return false;
  hipMemcpy(dA, A.data(), A.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size() * sizeof(float), hipMemcpyHostToDevice);

  dim3 blk(T, T, 1);
  dim3 grd((N + T - 1) / T, (M + T - 1) / T, 1);
  tiled_sgemm<<<grd, blk>>>(dA, dB, dC, M, N, K);
  hipDeviceSynchronize();
  hipMemcpy(C.data(), dC, C.size() * sizeof(float), hipMemcpyDeviceToHost);

  bool ok = true;
  for (int r = 0; r < M && ok; ++r) {
    for (int c = 0; c < N && ok; ++c) {
      float ref = 0.0f;
      for (int k = 0; k < K; ++k)
        ref += A[r * K + k] * B[k * N + c];
      float diff = std::fabs(C[r * N + c] - ref);
      if (diff > 1e-4f + 1e-4f * std::fabs(ref)) {
        std::fprintf(stderr, "sgemm(%d,%d,%d) mismatch at (%d,%d): got=%f ref=%f\n",
                     M, N, K, r, c, C[r * N + c], ref);
        ok = false;
      }
    }
  }
  hipFree(dA);
  hipFree(dB);
  hipFree(dC);
  return ok;
}

int main() {
  const int cases[][3] = {{3, 3, 3}, {16, 16, 16}, {13, 17, 15}};
  for (const auto& c : cases) {
    if (!test_case(c[0], c[1], c[2]))
      return 1;
  }
  std::puts("PASS: tiled_sgemm");
  return 0;
}
#endif  // !__HIP_DEVICE_COMPILE__
