// L01.3 (§四) device-side HIP syntax probe: every construct the tutorial relies on,
// compiled for the RV64 Vortex target without a host libstdc++/sysroot.
//
// Build (device-only):
//   clang -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
//     -target-feature +m -target-feature +f -target-feature +d \
//     -target-feature +zicsr -target-feature +zifencei \
//     -target-feature +zicond -target-feature +xvortex \
//     -target-abi lp64d -x hip -fcuda-is-device -emit-llvm -O2 \
//     -isystem examples/include/vortex-device-cxx -I examples/include \
//     examples/l01/device_syntax_probe.hip -o /tmp/probe.ll
#include <hip/hip_runtime.h>

__device__ float scale_by_two(float v) { return v * 2.0f; }

__global__ void syntax_probe(float* out, const float* in, int* hits, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  __shared__ float tile[16];
  tile[threadIdx.x] = (i < n) ? in[i] : 0.0f;
  __syncthreads();

  const float v = fabsf(sqrtf(tile[threadIdx.x])) + scale_by_two(tile[0]);
  const bool any_valid = __any(i < n);

  if (i < n && any_valid) {
    out[i] = v;
    atomicAdd(&hits[i], 1);  // 设备头只保证 32 位整数 atomicAdd
  }
}
