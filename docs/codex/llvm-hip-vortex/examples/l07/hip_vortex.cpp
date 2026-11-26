// Native libhipvortex Runtime Core Skeleton (Chapter 7 / L07.2 & L07.3).
// Bridges Clang CGCUDANV.cpp hidden launch ABI + HIP Runtime API onto Vortex vortex2.h.
// Note: This is the tutorial reference skeleton matching L07.2; link against libvortex.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef HAVE_VORTEX2_H
#include <vortex2.h>
#else
// Minimal opaque declarations so this reference skeleton compiles standalone for syntax checks.
using vx_device_h = void*;
using vx_buffer_h = void*;
using vx_queue_h = void*;
using vx_event_h = void*;
using vx_module_h = void*;
using vx_kernel_h = void*;
struct vx_dim3_t { uint32_t x, y, z; };
#endif

namespace {

struct KernelArgDesc {
  uint32_t offset;
  uint32_t size;
  uint32_t align;
  uint32_t kind; // 0 = scalar, 1 = device pointer
};

struct RegisteredKernel {
  void* fatbin_handle = nullptr;
  std::string device_name;
  uint32_t total_arg_bytes = 0;
  std::vector<KernelArgDesc> arg_descs;
};

struct RegisteredFatbin {
  const uint8_t* raw_bytes = nullptr;
  size_t raw_size = 0;
  vx_module_h module = nullptr;
};

struct DeviceBuffer {
  uint64_t dev_addr = 0;
  size_t size = 0;
  vx_buffer_h vx_buf = nullptr;
};

struct CallConfig {
  dim3 grid;
  dim3 block;
  size_t shared_mem;
  hipStream_t stream;
};

struct RuntimeState {
  std::mutex mu;
  bool initialized = false;
  vx_device_h device = nullptr;
  vx_queue_h default_queue = nullptr;
  hipError_t last_error = hipSuccess;

  // Baseline device properties queried from Vortex SDK (default 1 core, 4 warps, 4 lanes).
  hipDeviceProp_t prop{};

  std::vector<std::unique_ptr<RegisteredFatbin>> fatbins;
  std::unordered_map<const void*, RegisteredKernel> host_fn_map;
  std::unordered_map<uint64_t, DeviceBuffer> buffers;

  hipError_t ensure_init_locked() {
    if (initialized)
      return hipSuccess;
    std::snprintf(prop.name, sizeof(prop.name), "Vortex RISC-V SIMT (SimX)");
    prop.totalGlobalMem = 256ULL * 1024 * 1024;
    prop.sharedMemPerBlock = 16ULL * 1024;
    prop.regsPerBlock = 32 * 16;
    prop.warpSize = 4;            // VX_CFG_NUM_THREADS
    prop.maxThreadsPerBlock = 16; // VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS
    prop.maxThreadsDim[0] = 16;
    prop.maxThreadsDim[1] = 16;
    prop.maxThreadsDim[2] = 16;
    prop.maxGridSize[0] = 65535;
    prop.maxGridSize[1] = 65535;
    prop.maxGridSize[2] = 65535;
    prop.multiProcessorCount = 1;
    // In full build (-DHAVE_VORTEX2_H): call vx_device_open(&device),
    // vx_queue_create(device, &default_queue), and populate prop via vx_dev_caps().
    initialized = true;
    return hipSuccess;
  }

  // Locate owning DeviceBuffer for any interior pointer [ptr, ptr + len) with overflow check.
  bool find_buffer_locked(uint64_t addr, size_t len, DeviceBuffer** out_buf,
                          size_t* out_offset) {
    for (auto& kv : buffers) {
      DeviceBuffer& b = kv.second;
      if (addr >= b.dev_addr) {
        size_t off = static_cast<size_t>(addr - b.dev_addr);
        if (off <= b.size && len <= b.size - off) {
          *out_buf = &b;
          *out_offset = off;
          return true;
        }
      }
    }
    return false;
  }
};

RuntimeState& runtime() {
  static RuntimeState state;
  return state;
}

thread_local std::vector<CallConfig> g_call_stack;

// Serialize void** args into a device-endian RV64 parameter blob using KernelArgDesc.
std::vector<uint8_t> pack_kernel_args(const RegisteredKernel& rk, void** args) {
  std::vector<uint8_t> blob(rk.total_arg_bytes, 0);
  if (!args)
    return blob;
  for (size_t i = 0; i < rk.arg_descs.size(); ++i) {
    const auto& d = rk.arg_descs[i];
    if (d.offset + d.size <= blob.size() && args[i]) {
      std::memcpy(blob.data() + d.offset, args[i], d.size);
    }
  }
  return blob;
}

} // namespace

struct ihipStream_t {
  vx_queue_h queue = nullptr;
  vx_event_h last_event = nullptr;
};

struct ihipEvent_t {
  vx_event_h event = nullptr;
  bool recorded = false;
};

extern "C" {

// ---- Clang CGCUDANV.cpp hidden registration symbols (MUST NOT open device in ctor!) ----
void** __hipRegisterFatBinary(const void* data) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  auto fb = std::make_unique<RegisteredFatbin>();
  // FatbinWrapper layout: { uint32_t magic (0x48495046), uint32_t version, const void* binary, void* unused }
  struct FatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const uint8_t* binary;
    void* unused;
  };
  const auto* wrap = static_cast<const FatbinWrapper*>(data);
  if (wrap && wrap->magic == 0x48495046u) {
    fb->raw_bytes = wrap->binary;
  }
  void* handle = fb.get();
  rt.fatbins.push_back(std::move(fb));
  return reinterpret_cast<void**>(handle);
}

void __hipUnregisterFatBinary(void** fatbin_handle) {
  (void)fatbin_handle;
}

void __hipRegisterFunction(void** fatbin_handle, const void* host_fun,
                           char* device_fun, const char* device_name,
                           int thread_limit, void* tid, void* bid,
                           dim3* bdim, dim3* gdim, int* wsize) {
  (void)device_fun;
  (void)thread_limit;
  (void)tid;
  (void)bid;
  (void)bdim;
  (void)gdim;
  (void)wsize;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  RegisteredKernel rk;
  rk.fatbin_handle = fatbin_handle;
  rk.device_name = device_name ? device_name : "";
  rt.host_fn_map[host_fun] = std::move(rk);
}

unsigned __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                    size_t sharedMem, hipStream_t stream) {
  g_call_stack.push_back({gridDim, blockDim, sharedMem, stream});
  return 0;
}

hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim,
                                     size_t* sharedMem, hipStream_t* stream) {
  if (g_call_stack.empty())
    return hipErrorInvalidValue;
  CallConfig cfg = g_call_stack.back();
  g_call_stack.pop_back();
  if (gridDim) *gridDim = cfg.grid;
  if (blockDim) *blockDim = cfg.block;
  if (sharedMem) *sharedMem = cfg.shared_mem;
  if (stream) *stream = cfg.stream;
  return hipSuccess;
}

// ---- Public HIP Runtime API ----
const char* hipGetErrorString(hipError_t error) {
  switch (error) {
  case hipSuccess: return "hipSuccess";
  case hipErrorInvalidValue: return "hipErrorInvalidValue";
  case hipErrorMemoryAllocation: return "hipErrorMemoryAllocation";
  case hipErrorInvalidDeviceFunction: return "hipErrorInvalidDeviceFunction";
  case hipErrorInvalidSymbol: return "hipErrorInvalidSymbol";
  case hipErrorNotReady: return "hipErrorNotReady";
  case hipErrorNotSupported: return "hipErrorNotSupported";
  default: return "hipErrorUnknown";
  }
}

hipError_t hipGetLastError(void) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t err = rt.last_error;
  rt.last_error = hipSuccess;
  return err;
}

hipError_t hipGetDeviceCount(int* count) {
  if (!count) return hipErrorInvalidValue;
  *count = 1;
  return hipSuccess;
}

hipError_t hipGetDevice(int* deviceId) {
  if (!deviceId) return hipErrorInvalidValue;
  *deviceId = 0;
  return hipSuccess;
}

hipError_t hipSetDevice(int deviceId) {
  return (deviceId == 0) ? hipSuccess : hipErrorInvalidDevice;
}

hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int deviceId) {
  if (!prop || deviceId != 0)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  rt.ensure_init_locked();
  *prop = rt.prop;
  return hipSuccess;
}

hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks,
                           dim3 dimBlocks, void** args, size_t sharedMemBytes,
                           hipStream_t stream) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  rt.ensure_init_locked();

  uint64_t threads_per_block =
      uint64_t(dimBlocks.x) * uint64_t(dimBlocks.y) * uint64_t(dimBlocks.z);
  if (threads_per_block == 0 ||
      threads_per_block > static_cast<uint64_t>(rt.prop.maxThreadsPerBlock)) {
    rt.last_error = hipErrorInvalidValue;
    return hipErrorInvalidValue;
  }
  if (sharedMemBytes > rt.prop.sharedMemPerBlock) {
    rt.last_error = hipErrorInvalidValue;
    return hipErrorInvalidValue;
  }

  auto it = rt.host_fn_map.find(function_address);
  if (it == rt.host_fn_map.end()) {
    rt.last_error = hipErrorInvalidDeviceFunction;
    return hipErrorInvalidDeviceFunction;
  }

  std::vector<uint8_t> arg_blob = pack_kernel_args(it->second, args);
  (void)numBlocks;
  (void)stream;
  (void)arg_blob;
  // In full build (-DHAVE_VORTEX2_H): upload fatbin module lazily if needed,
  // copy arg_blob into a staging vx_buffer_h, and call vx_enqueue_launch().
  rt.last_error = hipSuccess;
  return hipSuccess;
}

hipError_t hipLaunchKernel_spt(const void*, dim3, dim3, void**, size_t,
                               hipStream_t) {
  // Explicitly reject per-thread default stream instead of silently aliasing legacy stream.
  return hipErrorNotSupported;
}

} // extern "C"
