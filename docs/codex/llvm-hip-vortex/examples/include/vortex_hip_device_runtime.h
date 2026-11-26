// Device-side Vortex HIP builtins, CTA coordinates, barrier, atomics, and warp primitives.
// Included automatically when __HIP_DEVICE_COMPILE__ is defined.
#pragma once

#include <cstdint>

// Hardware baseline (vortex/VX_config.toml): VX_CFG_NUM_THREADS = 4
inline constexpr int warpSize = 4;

// ---- 1. CTA Coordinates (mapped to Vortex CSRs 0xCD3..0xCDE via Clang builtins) ----
namespace __vx_detail {
struct __tid_proxy {
  __device__ __attribute__((always_inline)) uint32_t get_x() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_tid_x());
  }
  __device__ __attribute__((always_inline)) uint32_t get_y() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_tid_y());
  }
  __device__ __attribute__((always_inline)) uint32_t get_z() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_tid_z());
  }
  __declspec(property(get = get_x)) uint32_t x;
  __declspec(property(get = get_y)) uint32_t y;
  __declspec(property(get = get_z)) uint32_t z;
};

struct __bid_proxy {
  __device__ __attribute__((always_inline)) uint32_t get_x() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_bid_x());
  }
  __device__ __attribute__((always_inline)) uint32_t get_y() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_bid_y());
  }
  __device__ __attribute__((always_inline)) uint32_t get_z() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_bid_z());
  }
  __declspec(property(get = get_x)) uint32_t x;
  __declspec(property(get = get_y)) uint32_t y;
  __declspec(property(get = get_z)) uint32_t z;
};

struct __bdim_proxy {
  __device__ __attribute__((always_inline)) uint32_t get_x() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_bdim_x());
  }
  __device__ __attribute__((always_inline)) uint32_t get_y() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_bdim_y());
  }
  __device__ __attribute__((always_inline)) uint32_t get_z() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_bdim_z());
  }
  __declspec(property(get = get_x)) uint32_t x;
  __declspec(property(get = get_y)) uint32_t y;
  __declspec(property(get = get_z)) uint32_t z;
};

struct __gdim_proxy {
  __device__ __attribute__((always_inline)) uint32_t get_x() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_gdim_x());
  }
  __device__ __attribute__((always_inline)) uint32_t get_y() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_gdim_y());
  }
  __device__ __attribute__((always_inline)) uint32_t get_z() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_gdim_z());
  }
  __declspec(property(get = get_x)) uint32_t x;
  __declspec(property(get = get_y)) uint32_t y;
  __declspec(property(get = get_z)) uint32_t z;
};
} // namespace __vx_detail

extern const __device__ __vx_detail::__tid_proxy threadIdx;
extern const __device__ __vx_detail::__bid_proxy blockIdx;
extern const __device__ __vx_detail::__bdim_proxy blockDim;
extern const __device__ __vx_detail::__gdim_proxy gridDim;

// ---- 2. Block Barrier & Memory Fences (L06.2) ----
__device__ __attribute__((always_inline)) inline void __threadfence_block() {
  __atomic_thread_fence(__ATOMIC_ACQ_REL);
}

__device__ __attribute__((always_inline)) inline void __threadfence() {
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

__device__ __attribute__((always_inline)) inline void __syncthreads() {
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  __builtin_riscv_vortex_barrier(__builtin_riscv_vortex_cta_id(),
                                 __builtin_riscv_vortex_cta_size());
}

// ---- 3. Atomic Operations (L06.3: requires A-enabled build: -mattr=+a) ----
__device__ __attribute__((always_inline)) inline int atomicAdd(int* addr, int val) {
  return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}

__device__ __attribute__((always_inline)) inline unsigned int atomicAdd(unsigned int* addr,
                                                                        unsigned int val) {
  return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}

__device__ __attribute__((always_inline)) inline int atomicExch(int* addr, int val) {
  return __atomic_exchange_n(addr, val, __ATOMIC_RELAXED);
}

__device__ __attribute__((always_inline)) inline int atomicMin(int* addr, int val) {
  return __atomic_fetch_min(addr, val, __ATOMIC_RELAXED);
}

__device__ __attribute__((always_inline)) inline int atomicMax(int* addr, int val) {
  return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED);
}

__device__ __attribute__((always_inline)) inline int atomicCAS(int* addr, int cmp, int val) {
  __atomic_compare_exchange_n(addr, &cmp, val, false, __ATOMIC_ACQ_REL,
                              __ATOMIC_RELAXED);
  return cmp;
}

// ---- 4. Warp Vote & Shuffle Primitives (L06.4: funct7=1, funct3=0..7) ----
// Note: hardware checks (rs1 & 0x1), so normalize pred != 0 before voting.
__device__ __attribute__((always_inline)) inline int __all(int pred) {
  return static_cast<int>(__builtin_riscv_vortex_vote_all(pred != 0 ? 1ULL : 0ULL));
}

__device__ __attribute__((always_inline)) inline int __any(int pred) {
  return static_cast<int>(__builtin_riscv_vortex_vote_any(pred != 0 ? 1ULL : 0ULL));
}

__device__ __attribute__((always_inline)) inline uint64_t __ballot(int pred) {
  return __builtin_riscv_vortex_vote_ballot(pred != 0 ? 1ULL : 0ULL);
}

__device__ __attribute__((always_inline)) inline int __shfl_down(int var,
                                                                 unsigned int delta,
                                                                 int width = warpSize) {
  uint64_t cval = static_cast<uint64_t>(width - 1);
  uint64_t mask = static_cast<uint64_t>(warpSize - width);
  uint64_t bc = (mask << 12) | (cval << 6) | (delta & 0x3Fu);
  return static_cast<int>(__builtin_riscv_vortex_shfl_down(
      static_cast<uint64_t>(static_cast<uint32_t>(var)), bc));
}

__device__ __attribute__((always_inline)) inline int __shfl_xor(int var,
                                                                int laneMask,
                                                                int width = warpSize) {
  uint64_t cval = static_cast<uint64_t>(width - 1);
  uint64_t mask = static_cast<uint64_t>(warpSize - width);
  uint64_t bc = (mask << 12) | (cval << 6) | (static_cast<uint64_t>(laneMask) & 0x3Fu);
  return static_cast<int>(__builtin_riscv_vortex_shfl_bfly(
      static_cast<uint64_t>(static_cast<uint32_t>(var)), bc));
}

// ---- 5. Branchless SIMT-Safe Device Fast Math (L06.4: zero calls, zero vx_split) ----
__device__ __attribute__((always_inline)) inline float __vx_fast_expf(float x) {
  x = (x < -88.0f) ? -88.0f : ((x > 88.0f) ? 88.0f : x);
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  float kf = __builtin_rintf(x * kLog2E);
  int ki = static_cast<int>(kf);
  float r = x - kf * kLn2;
  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
            r * (0.04166667f + r * 0.00833333f))));
  uint32_t scale_bits = static_cast<uint32_t>(ki + 127) << 23;
  float scale;
  __builtin_memcpy(&scale, &scale_bits, sizeof(scale));
  return p * scale;
}
