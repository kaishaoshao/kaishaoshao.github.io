// Dual-mode minimal HIP runtime header for LLVM 23 RISCV (-mcpu=vortex) backend.
// Reference template for Chapter 1 (L01.3) and Chapter 7 (L07.2).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIP__) || defined(__CUDA__)
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#else
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#endif

struct dim3 {
  uint32_t x;
  uint32_t y;
  uint32_t z;
  __host__ __device__ constexpr dim3(uint32_t vx = 1, uint32_t vy = 1,
                                     uint32_t vz = 1)
      : x(vx), y(vy), z(vz) {}
};

#if defined(__HIP__) || defined(__CUDA__)
// In HIP single-source compilation, Clang parses __global__/__device__ bodies during
// BOTH host and device passes! Device API declarations must be visible in both passes;
// only target-specific RV64 builtin bodies are guarded by __HIP_DEVICE_COMPILE__.
#include "../vortex_hip_device_runtime.h"
#endif

// Host runtime API declarations (also visible during device parse so host main() parses cleanly)
typedef enum hipError_t {
  hipSuccess = 0,
  hipErrorInvalidValue = 1,
  hipErrorMemoryAllocation = 2,
  hipErrorInitializationError = 3,
  hipErrorInvalidDeviceFunction = 98,
  hipErrorInvalidDevice = 101,
  hipErrorInvalidSymbol = 13,
  hipErrorNotReady = 600,
  hipErrorNotSupported = 801,
  hipErrorUnknown = 999
} hipError_t;

typedef enum hipMemcpyKind {
  hipMemcpyHostToHost = 0,
  hipMemcpyHostToDevice = 1,
  hipMemcpyDeviceToHost = 2,
  hipMemcpyDeviceToDevice = 3,
  hipMemcpyDefault = 4
} hipMemcpyKind;

typedef struct ihipStream_t* hipStream_t;
typedef struct ihipEvent_t* hipEvent_t;

struct hipDeviceProp_t {
  char name[256];
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int multiProcessorCount;
};

#ifdef __cplusplus
extern "C" {
#endif

// Standard HIP Runtime API subset (implemented by libhipvortex)
const char* hipGetErrorString(hipError_t error);
hipError_t hipGetLastError(void);
hipError_t hipGetDeviceCount(int* count);
hipError_t hipGetDevice(int* deviceId);
hipError_t hipSetDevice(int deviceId);
hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int deviceId);

hipError_t hipMalloc(void** ptr, size_t size);
hipError_t hipFree(void* ptr);
hipError_t hipMemset(void* dst, int value, size_t sizeBytes);
hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes,
                     hipMemcpyKind kind);
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                          hipMemcpyKind kind, hipStream_t stream = nullptr);

hipError_t hipDeviceSynchronize(void);
hipError_t hipStreamCreate(hipStream_t* stream);
hipError_t hipStreamDestroy(hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t stream);
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event,
                              unsigned int flags = 0);

hipError_t hipEventCreate(hipEvent_t* event);
hipError_t hipEventDestroy(hipEvent_t event);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream = nullptr);
hipError_t hipEventSynchronize(hipEvent_t event);
hipError_t hipEventQuery(hipEvent_t event);
hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop);

// Hidden launch ABI symbols emitted by Clang CGCUDANV.cpp for <<<grid, block>>>
// Declare both legacy hipConfigureCall (-cc1 default) and new-launch-api __hipPushCallConfiguration.
hipError_t hipConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0,
                            hipStream_t stream = nullptr);
unsigned __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                    size_t sharedMem = 0,
                                    hipStream_t stream = nullptr);
hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim,
                                     size_t* sharedMem, hipStream_t* stream);
hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks,
                           dim3 dimBlocks, void** args, size_t sharedMemBytes,
                           hipStream_t stream);
hipError_t hipLaunchKernel_spt(const void* function_address, dim3 numBlocks,
                               dim3 dimBlocks, void** args,
                               size_t sharedMemBytes, hipStream_t stream);

#ifdef __cplusplus
} // extern "C"
#endif
