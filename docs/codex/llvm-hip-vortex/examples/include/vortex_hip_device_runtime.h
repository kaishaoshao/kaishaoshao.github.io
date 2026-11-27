// Device-side Vortex HIP builtins, CTA coordinates, barrier, atomics, warp primitives, and math.
// Included automatically when __HIP_DEVICE_COMPILE__ is defined.
// Uses standard C++17 proxy sub-objects (no MSVC __declspec required on riscv64-unknown-elf!).
#pragma once

#include <cstdint>

// Hardware baseline (vortex/VX_config.toml): VX_CFG_NUM_THREADS = 4
inline constexpr int warpSize = 4;

// ---- Fallback extern declarations when compiling with stock Clang before L02.3 builtins land ----
#if !__has_builtin(__builtin_riscv_vortex_cta_tid_x)
extern "C" {
__device__ uint64_t __vx_builtin_cta_tid_x(void);
__device__ uint64_t __vx_builtin_cta_tid_y(void);
__device__ uint64_t __vx_builtin_cta_tid_z(void);
__device__ uint64_t __vx_builtin_cta_bid_x(void);
__device__ uint64_t __vx_builtin_cta_bid_y(void);
__device__ uint64_t __vx_builtin_cta_bid_z(void);
__device__ uint64_t __vx_builtin_cta_bdim_x(void);
__device__ uint64_t __vx_builtin_cta_bdim_y(void);
__device__ uint64_t __vx_builtin_cta_bdim_z(void);
__device__ uint64_t __vx_builtin_cta_gdim_x(void);
__device__ uint64_t __vx_builtin_cta_gdim_y(void);
__device__ uint64_t __vx_builtin_cta_gdim_z(void);
__device__ uint64_t __vx_builtin_cta_id(void);
__device__ uint64_t __vx_builtin_cta_size(void);
__device__ void __vx_builtin_barrier(uint64_t bar_id, uint64_t num_warps);
__device__ uint64_t __vx_builtin_vote_all(uint64_t pred);
__device__ uint64_t __vx_builtin_vote_any(uint64_t pred);
__device__ uint64_t __vx_builtin_vote_ballot(uint64_t pred);
__device__ uint64_t __vx_builtin_shfl_down(uint64_t val, uint64_t bc);
__device__ uint64_t __vx_builtin_shfl_bfly(uint64_t val, uint64_t bc);
}
#define __VX_CALL_CTA_TID_X() __vx_builtin_cta_tid_x()
#define __VX_CALL_CTA_TID_Y() __vx_builtin_cta_tid_y()
#define __VX_CALL_CTA_TID_Z() __vx_builtin_cta_tid_z()
#define __VX_CALL_CTA_BID_X() __vx_builtin_cta_bid_x()
#define __VX_CALL_CTA_BID_Y() __vx_builtin_cta_bid_y()
#define __VX_CALL_CTA_BID_Z() __vx_builtin_cta_bid_z()
#define __VX_CALL_CTA_BDIM_X() __vx_builtin_cta_bdim_x()
#define __VX_CALL_CTA_BDIM_Y() __vx_builtin_cta_bdim_y()
#define __VX_CALL_CTA_BDIM_Z() __vx_builtin_cta_bdim_z()
#define __VX_CALL_CTA_GDIM_X() __vx_builtin_cta_gdim_x()
#define __VX_CALL_CTA_GDIM_Y() __vx_builtin_cta_gdim_y()
#define __VX_CALL_CTA_GDIM_Z() __vx_builtin_cta_gdim_z()
#define __VX_CALL_CTA_ID() __vx_builtin_cta_id()
#define __VX_CALL_CTA_SIZE() __vx_builtin_cta_size()
#define __VX_CALL_BARRIER(id, sz) __vx_builtin_barrier((id), (sz))
#define __VX_CALL_VOTE_ALL(p) __vx_builtin_vote_all((p))
#define __VX_CALL_VOTE_ANY(p) __vx_builtin_vote_any((p))
#define __VX_CALL_VOTE_BALLOT(p) __vx_builtin_vote_ballot((p))
#define __VX_CALL_SHFL_DOWN(v, bc) __vx_builtin_shfl_down((v), (bc))
#define __VX_CALL_SHFL_BFLY(v, bc) __vx_builtin_shfl_bfly((v), (bc))
#else
#define __VX_CALL_CTA_TID_X() __builtin_riscv_vortex_cta_tid_x()
#define __VX_CALL_CTA_TID_Y() __builtin_riscv_vortex_cta_tid_y()
#define __VX_CALL_CTA_TID_Z() __builtin_riscv_vortex_cta_tid_z()
#define __VX_CALL_CTA_BID_X() __builtin_riscv_vortex_cta_bid_x()
#define __VX_CALL_CTA_BID_Y() __builtin_riscv_vortex_cta_bid_y()
#define __VX_CALL_CTA_BID_Z() __builtin_riscv_vortex_cta_bid_z()
#define __VX_CALL_CTA_BDIM_X() __builtin_riscv_vortex_cta_bdim_x()
#define __VX_CALL_CTA_BDIM_Y() __builtin_riscv_vortex_cta_bdim_y()
#define __VX_CALL_CTA_BDIM_Z() __builtin_riscv_vortex_cta_bdim_z()
#define __VX_CALL_CTA_GDIM_X() __builtin_riscv_vortex_cta_gdim_x()
#define __VX_CALL_CTA_GDIM_Y() __builtin_riscv_vortex_cta_gdim_y()
#define __VX_CALL_CTA_GDIM_Z() __builtin_riscv_vortex_cta_gdim_z()
#define __VX_CALL_CTA_ID() __builtin_riscv_vortex_cta_id()
#define __VX_CALL_CTA_SIZE() __builtin_riscv_vortex_cta_size()
#define __VX_CALL_BARRIER(id, sz) __builtin_riscv_vortex_barrier((id), (sz))
#define __VX_CALL_VOTE_ALL(p) __builtin_riscv_vortex_vote_all((p))
#define __VX_CALL_VOTE_ANY(p) __builtin_riscv_vortex_vote_any((p))
#define __VX_CALL_VOTE_BALLOT(p) __builtin_riscv_vortex_vote_ballot((p))
#define __VX_CALL_SHFL_DOWN(v, bc) __builtin_riscv_vortex_shfl_down((v), (bc))
#define __VX_CALL_SHFL_BFLY(v, bc) __builtin_riscv_vortex_shfl_bfly((v), (bc))
#endif

// ---- 1. CTA Coordinates (pure C++17 zero-overhead proxies, no -fdeclspec needed) ----
namespace __vx_detail {
#define __VX_COORD_FIELD(Name, CallExpr)                                       \
  struct Name {                                                                \
    __device__ __attribute__((always_inline)) operator uint32_t() const {      \
      return static_cast<uint32_t>(CallExpr);                                  \
    }                                                                          \
  }

__VX_COORD_FIELD(__tid_x, __VX_CALL_CTA_TID_X());
__VX_COORD_FIELD(__tid_y, __VX_CALL_CTA_TID_Y());
__VX_COORD_FIELD(__tid_z, __VX_CALL_CTA_TID_Z());
__VX_COORD_FIELD(__bid_x, __VX_CALL_CTA_BID_X());
__VX_COORD_FIELD(__bid_y, __VX_CALL_CTA_BID_Y());
__VX_COORD_FIELD(__bid_z, __VX_CALL_CTA_BID_Z());
__VX_COORD_FIELD(__bdim_x, __VX_CALL_CTA_BDIM_X());
__VX_COORD_FIELD(__bdim_y, __VX_CALL_CTA_BDIM_Y());
__VX_COORD_FIELD(__bdim_z, __VX_CALL_CTA_BDIM_Z());
__VX_COORD_FIELD(__gdim_x, __VX_CALL_CTA_GDIM_X());
__VX_COORD_FIELD(__gdim_y, __VX_CALL_CTA_GDIM_Y());
__VX_COORD_FIELD(__gdim_z, __VX_CALL_CTA_GDIM_Z());

#undef __VX_COORD_FIELD

struct __tid_proxy { __tid_x x; __tid_y y; __tid_z z; };
struct __bid_proxy { __bid_x x; __bid_y y; __bid_z z; };
struct __bdim_proxy { __bdim_x x; __bdim_y y; __bdim_z z; };
struct __gdim_proxy { __gdim_x x; __gdim_y y; __gdim_z z; };
} // namespace __vx_detail

inline constexpr __vx_detail::__tid_proxy threadIdx{};
inline constexpr __vx_detail::__bid_proxy blockIdx{};
inline constexpr __vx_detail::__bdim_proxy blockDim{};
inline constexpr __vx_detail::__gdim_proxy gridDim{};

// ---- 2. Block Barrier & Memory Fences (L06.2) ----
__device__ __attribute__((always_inline)) inline void __threadfence_block() {
  __atomic_thread_fence(__ATOMIC_ACQ_REL);
}

__device__ __attribute__((always_inline)) inline void __threadfence() {
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

__device__ __attribute__((always_inline)) inline void __syncthreads() {
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  __VX_CALL_BARRIER(__VX_CALL_CTA_ID(), __VX_CALL_CTA_SIZE());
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
  return static_cast<int>(__VX_CALL_VOTE_ALL(pred != 0 ? 1ULL : 0ULL));
}

__device__ __attribute__((always_inline)) inline int __any(int pred) {
  return static_cast<int>(__VX_CALL_VOTE_ANY(pred != 0 ? 1ULL : 0ULL));
}

__device__ __attribute__((always_inline)) inline uint64_t __ballot(int pred) {
  return __VX_CALL_VOTE_BALLOT(pred != 0 ? 1ULL : 0ULL);
}

__device__ __attribute__((always_inline)) inline int __shfl_down(int var,
                                                                 unsigned int delta,
                                                                 int width = warpSize) {
  uint64_t cval = static_cast<uint64_t>(width - 1);
  uint64_t mask = static_cast<uint64_t>(warpSize - width);
  uint64_t bc = (mask << 12) | (cval << 6) | (delta & 0x3Fu);
  return static_cast<int>(__VX_CALL_SHFL_DOWN(
      static_cast<uint64_t>(static_cast<uint32_t>(var)), bc));
}

__device__ __attribute__((always_inline)) inline int __shfl_xor(int var,
                                                                int laneMask,
                                                                int width = warpSize) {
  uint64_t cval = static_cast<uint64_t>(width - 1);
  uint64_t mask = static_cast<uint64_t>(warpSize - width);
  uint64_t bc = (mask << 12) | (cval << 6) | (static_cast<uint64_t>(laneMask) & 0x3Fu);
  return static_cast<int>(__VX_CALL_SHFL_BFLY(
      static_cast<uint64_t>(static_cast<uint32_t>(var)), bc));
}

// ---- 5. Device Math Wrappers & Branchless SIMT Fast Math (L06.4) ----
// Guarded by __HIP_DEVICE_COMPILE__ so host <cmath> declarations never collide with
// __device__ extern "C" prototypes, while device __global__ kernels resolve cleanly.
#ifdef __HIP_DEVICE_COMPILE__
extern "C" {
__device__ float expf(float x);
__device__ float logf(float x);
__device__ float sinf(float x);
__device__ float cosf(float x);
__device__ float tanhf(float x);
__device__ float sqrtf(float x);
__device__ float fabsf(float x);
}
#else
// During host pass, provide __device__ overloads so __global__ bodies calling sqrtf/expf
// pass Clang HIP Sema without colliding with glibc's host C prototypes.
__device__ inline float __vx_dev_sqrtf(float x) { return __builtin_sqrtf(x); }
__device__ inline float __vx_dev_expf(float x) { (void)x; return 0.0f; }
__device__ inline float __vx_dev_logf(float x) { (void)x; return 0.0f; }
__device__ inline float __vx_dev_sinf(float x) { (void)x; return 0.0f; }
__device__ inline float __vx_dev_cosf(float x) { (void)x; return 0.0f; }
__device__ inline float __vx_dev_tanhf(float x) { (void)x; return 0.0f; }
__device__ inline float __vx_dev_fabsf(float x) { return __builtin_fabsf(x); }
#endif

__device__ __attribute__((always_inline)) inline float vx_sqrtf(float x) {
  return __builtin_sqrtf(x); // With -fno-math-errno lowers directly to hardware fsqrt.s
}

__device__ __attribute__((always_inline)) inline float vx_expf(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  return expf(x);
#else
  return __vx_dev_expf(x);
#endif
}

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
