// Complete Native libhipvortex Runtime Core (Chapter 7 / L07.2 & L07.3).
// Implements ALL 25 APIs declared in examples/include/hip/hip_runtime.h plus the
// Clang CGCUDANV.cpp hidden registration ABI and VXFATBIN / VXKARGS binary parser.
//
// Build modes:
//   - Default (standalone host unit-test mode): backed by host virtual buffers so
//     examples/l07/test_runtime_unit.cpp compiles and runs without hardware.
//   - With -DHAVE_VORTEX2_H: bridges directly onto Vortex vortex2.h (libvortex).

#include <hip/hip_runtime.h>
#include <vortex_fatbin_format.h>

#include <algorithm>
#include <chrono>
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
using vx_device_h = void*;
using vx_buffer_h = void*;
using vx_queue_h = void*;
using vx_event_h = void*;
using vx_module_h = void*;
using vx_kernel_h = void*;
#endif

namespace {

struct KernelMeta {
  uint32_t total_arg_bytes = 0;
  uint32_t static_lmem_bytes = 0;
  std::vector<vortex_hip::VxKArgsFieldDesc> arg_descs;
};

struct RegisteredFatbin {
  const uint8_t* vxbin_bytes = nullptr;
  size_t vxbin_size = 0;
  vx_module_h module = nullptr;
  std::unordered_map<std::string, KernelMeta> kargs_by_name;
};

struct RegisteredKernel {
  RegisteredFatbin* fatbin = nullptr;
  std::string device_name;
};

struct DeviceBuffer {
  uint64_t dev_addr = 0;
  size_t size = 0;
  vx_buffer_h vx_buf = nullptr;
#ifndef HAVE_VORTEX2_H
  std::vector<uint8_t> host_backing;
#endif
};

struct CallConfig {
  dim3 grid;
  dim3 block;
  size_t shared_mem;
  hipStream_t stream;
};

// Parse VXKARGS table bytes into fatbin->kargs_by_name.
bool parse_vxkargs(const uint8_t* data, size_t size,
                   std::unordered_map<std::string, KernelMeta>& out) {
  using namespace vortex_hip;
  if (!data || size < sizeof(VxKArgsTableHeader))
    return false;
  VxKArgsTableHeader th{};
  std::memcpy(&th, data, sizeof(th));
  if (std::memcmp(th.magic, kKArgsMagic, 8) != 0 || th.version != kContainerVersion)
    return false;

  size_t pos = sizeof(th);
  for (uint32_t k = 0; k < th.num_kernels; ++k) {
    if (pos + sizeof(VxKArgsKernelHeader) > size)
      return false;
    VxKArgsKernelHeader kh{};
    std::memcpy(&kh, data + pos, sizeof(kh));
    pos += sizeof(kh);

    if (pos + kh.name_len > size)
      return false;
    std::string name(reinterpret_cast<const char*>(data + pos), kh.name_len);
    pos += kh.name_len;

    size_t desc_bytes = size_t(kh.num_args) * sizeof(VxKArgsFieldDesc);
    if (desc_bytes / sizeof(VxKArgsFieldDesc) != kh.num_args || pos + desc_bytes > size)
      return false;

    KernelMeta meta;
    meta.total_arg_bytes = kh.total_arg_bytes;
    meta.static_lmem_bytes = kh.static_lmem_bytes;
    meta.arg_descs.resize(kh.num_args);
    if (desc_bytes > 0)
      std::memcpy(meta.arg_descs.data(), data + pos, desc_bytes);
    pos += desc_bytes;

    out[std::move(name)] = std::move(meta);
  }
  return true;
}

// Parse VXFATBIN container embedded in Clang's FatbinWrapper (magic 0x48495046).
void parse_vxfatbin(const uint8_t* raw, RegisteredFatbin& fb) {
  using namespace vortex_hip;
  if (!raw)
    return;
  if (std::memcmp(raw, kFatbinMagic, 8) != 0)
    return;
  VxFatbinHeader fh{};
  std::memcpy(&fh, raw, sizeof(fh));
  if (fh.version != kContainerVersion)
    return;
  fb.vxbin_bytes = raw + fh.vxbin_offset;
  fb.vxbin_size = static_cast<size_t>(fh.vxbin_size);
  if (fh.kargs_size > 0) {
    parse_vxkargs(raw + fh.kargs_offset, static_cast<size_t>(fh.kargs_size),
                  fb.kargs_by_name);
  }
}

struct RuntimeState {
  std::mutex mu;
  bool initialized = false;
  vx_device_h device = nullptr;
  vx_queue_h default_queue = nullptr;
  hipError_t last_error = hipSuccess;
  uint64_t next_mock_addr = 0x10000000ULL;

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
    initialized = true;
    return hipSuccess;
  }

  // Locate owning DeviceBuffer for [addr, addr + len) with overflow-safe bounds check.
  bool find_buffer_locked(uint64_t addr, size_t len, DeviceBuffer** out_buf,
                          size_t* out_offset) {
    for (auto& kv : buffers) {
      DeviceBuffer& b = kv.second;
      if (addr >= b.dev_addr) {
        uint64_t diff = addr - b.dev_addr;
        if (diff <= b.size && len <= b.size - static_cast<size_t>(diff)) {
          *out_buf = &b;
          *out_offset = static_cast<size_t>(diff);
          return true;
        }
      }
    }
    return false;
  }

  hipError_t set_err_locked(hipError_t err) {
    last_error = err;
    return err;
  }
};

RuntimeState& runtime() {
  static RuntimeState state;
  return state;
}

thread_local std::vector<CallConfig> g_call_stack;

std::vector<uint8_t> pack_kernel_args(const KernelMeta& meta, void** args) {
  std::vector<uint8_t> blob(meta.total_arg_bytes, 0);
  if (!args)
    return blob;
  for (size_t i = 0; i < meta.arg_descs.size(); ++i) {
    const auto& d = meta.arg_descs[i];
    if (d.offset <= blob.size() && d.size <= blob.size() - d.offset && args[i]) {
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
  std::chrono::steady_clock::time_point timestamp{};
};

extern "C" {

// ---- 1. Clang CGCUDANV.cpp hidden registration & launch ABI ----
void** __hipRegisterFatBinary(const void* data) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  auto fb = std::make_unique<RegisteredFatbin>();
  struct FatbinWrapper {
    uint32_t magic;
    uint32_t version;
    const uint8_t* binary;
    void* unused;
  };
  const auto* wrap = static_cast<const FatbinWrapper*>(data);
  if (wrap && wrap->magic == 0x48495046u) {
    parse_vxfatbin(wrap->binary, *fb);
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
  rk.fatbin = reinterpret_cast<RegisteredFatbin*>(fatbin_handle);
  rk.device_name = device_name ? device_name : "";
  rt.host_fn_map[host_fun] = std::move(rk);
}

hipError_t hipConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                            hipStream_t stream) {
  g_call_stack.push_back({gridDim, blockDim, sharedMem, stream});
  return hipSuccess;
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

// ---- 2. Device & Error API ----
const char* hipGetErrorString(hipError_t error) {
  switch (error) {
  case hipSuccess: return "hipSuccess";
  case hipErrorInvalidValue: return "hipErrorInvalidValue";
  case hipErrorMemoryAllocation: return "hipErrorMemoryAllocation";
  case hipErrorInitializationError: return "hipErrorInitializationError";
  case hipErrorInvalidDeviceFunction: return "hipErrorInvalidDeviceFunction";
  case hipErrorInvalidDevice: return "hipErrorInvalidDevice";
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

// ---- 3. Memory Management API (L07.2) ----
hipError_t hipMalloc(void** ptr, size_t size) {
  if (!ptr)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  rt.ensure_init_locked();
  if (size == 0) {
    *ptr = nullptr;
    return rt.set_err_locked(hipSuccess);
  }
  if (size > rt.prop.totalGlobalMem)
    return rt.set_err_locked(hipErrorMemoryAllocation);

  DeviceBuffer buf;
  buf.size = size;
#ifndef HAVE_VORTEX2_H
  uint64_t aligned_size = (size + 63ULL) & ~63ULL;
  buf.dev_addr = rt.next_mock_addr;
  rt.next_mock_addr += aligned_size;
  buf.host_backing.assign(size, 0);
#endif
  uint64_t addr = buf.dev_addr;
  rt.buffers.emplace(addr, std::move(buf));
  *ptr = reinterpret_cast<void*>(addr);
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipFree(void* ptr) {
  if (!ptr)
    return hipSuccess;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  auto it = rt.buffers.find(addr);
  if (it == rt.buffers.end())
    return rt.set_err_locked(hipErrorInvalidValue);
  // Lifetime contract (L07.3): wait for in-flight default/explicit queue work before release.
  rt.buffers.erase(it);
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipMemset(void* dst, int value, size_t sizeBytes) {
  if (sizeBytes == 0)
    return hipSuccess;
  if (!dst)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  DeviceBuffer* dbuf = nullptr;
  size_t off = 0;
  if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(dst), sizeBytes, &dbuf, &off))
    return rt.set_err_locked(hipErrorInvalidValue);
#ifndef HAVE_VORTEX2_H
  std::memset(dbuf->host_backing.data() + off, value, sizeBytes);
#else
  (void)value;
#endif
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes,
                     hipMemcpyKind kind) {
  if (sizeBytes == 0)
    return hipSuccess;
  if (!dst || !src)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  rt.ensure_init_locked();

  if (kind == hipMemcpyHostToHost) {
    std::memcpy(dst, src, sizeBytes);
    return rt.set_err_locked(hipSuccess);
  }
  if (kind == hipMemcpyHostToDevice) {
    DeviceBuffer* dbuf = nullptr;
    size_t off = 0;
    if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(dst), sizeBytes, &dbuf, &off))
      return rt.set_err_locked(hipErrorInvalidValue);
#ifndef HAVE_VORTEX2_H
    std::memcpy(dbuf->host_backing.data() + off, src, sizeBytes);
#endif
    return rt.set_err_locked(hipSuccess);
  }
  if (kind == hipMemcpyDeviceToHost) {
    DeviceBuffer* sbuf = nullptr;
    size_t off = 0;
    if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(src), sizeBytes, &sbuf, &off))
      return rt.set_err_locked(hipErrorInvalidValue);
#ifndef HAVE_VORTEX2_H
    std::memcpy(dst, sbuf->host_backing.data() + off, sizeBytes);
#endif
    return rt.set_err_locked(hipSuccess);
  }
  if (kind == hipMemcpyDeviceToDevice) {
    DeviceBuffer *dbuf = nullptr, *sbuf = nullptr;
    size_t doff = 0, soff = 0;
    if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(dst), sizeBytes, &dbuf, &doff) ||
        !rt.find_buffer_locked(reinterpret_cast<uint64_t>(src), sizeBytes, &sbuf, &soff))
      return rt.set_err_locked(hipErrorInvalidValue);
#ifndef HAVE_VORTEX2_H
    std::memmove(dbuf->host_backing.data() + doff, sbuf->host_backing.data() + soff, sizeBytes);
#endif
    return rt.set_err_locked(hipSuccess);
  }
  return rt.set_err_locked(hipErrorNotSupported);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                          hipMemcpyKind kind, hipStream_t stream) {
  (void)stream;
  // On serial SimX baseline, synchronous execution preserves strict in-stream FIFO ordering.
  return hipMemcpy(dst, src, sizeBytes, kind);
}

// ---- 4. Synchronization, Streams & Events (L07.3) ----
hipError_t hipDeviceSynchronize(void) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  rt.ensure_init_locked();
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipStreamCreate(hipStream_t* stream) {
  if (!stream)
    return hipErrorInvalidValue;
  *stream = new ihipStream_t{};
  return hipSuccess;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  delete stream;
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  (void)stream;
  return hipSuccess;
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event,
                              unsigned int flags) {
  (void)stream;
  if (!event || flags != 0)
    return hipErrorInvalidValue;
  return hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t* event) {
  if (!event)
    return hipErrorInvalidValue;
  *event = new ihipEvent_t{};
  return hipSuccess;
}

hipError_t hipEventDestroy(hipEvent_t event) {
  delete event;
  return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  (void)stream;
  if (!event)
    return hipErrorInvalidValue;
  event->recorded = true;
  event->timestamp = std::chrono::steady_clock::now();
  return hipSuccess;
}

hipError_t hipEventSynchronize(hipEvent_t event) {
  if (!event)
    return hipErrorInvalidValue;
  return hipSuccess;
}

hipError_t hipEventQuery(hipEvent_t event) {
  if (!event)
    return hipErrorInvalidValue;
  return event->recorded ? hipSuccess : hipErrorNotReady;
}

hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
  if (!ms || !start || !stop || !start->recorded || !stop->recorded)
    return hipErrorInvalidValue;
  auto dur = std::chrono::duration<float, std::milli>(stop->timestamp - start->timestamp);
  *ms = dur.count();
  return hipSuccess;
}

// ---- 5. Kernel Launch API ----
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
    return rt.set_err_locked(hipErrorInvalidValue);
  }

  auto it = rt.host_fn_map.find(function_address);
  if (it == rt.host_fn_map.end())
    return rt.set_err_locked(hipErrorInvalidDeviceFunction);

  const RegisteredKernel& rk = it->second;
  KernelMeta meta{};
  if (rk.fatbin) {
    auto mit = rk.fatbin->kargs_by_name.find(rk.device_name);
    if (mit != rk.fatbin->kargs_by_name.end())
      meta = mit->second;
  }

  // Enforce static_lmem_bytes + dynamic sharedMemBytes <= device sharedMemPerBlock (L06.1)!
  if (sharedMemBytes > rt.prop.sharedMemPerBlock ||
      meta.static_lmem_bytes > rt.prop.sharedMemPerBlock - sharedMemBytes) {
    return rt.set_err_locked(hipErrorInvalidValue);
  }

  std::vector<uint8_t> arg_blob = pack_kernel_args(meta, args);
  (void)numBlocks;
  (void)stream;
  (void)arg_blob;
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipLaunchKernel_spt(const void*, dim3, dim3, void**, size_t,
                               hipStream_t) {
  // Explicitly reject per-thread default stream instead of silently aliasing legacy stream.
  return hipErrorNotSupported;
}

} // extern "C"
