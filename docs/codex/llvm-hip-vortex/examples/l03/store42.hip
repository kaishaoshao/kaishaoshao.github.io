#define __global__ __attribute__((global))

__global__ void store42(int* out) {
  *out = 42;
}
