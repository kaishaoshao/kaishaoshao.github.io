// Complete Native libhipvortex Runtime Core (Chapter 7 / L07.2 & L07.3).
// Implements ALL 25 APIs declared in examples/include/hip/hip_runtime.h plus the
// Clang CGCUDANV.cpp hidden registration ABI and VXFATBIN / VXKARGS binary parser.
//
// Build modes:
//   - Default (standalone host unit-test mode): backed by host virtual buffers so
//     examples/l07/test_runtime_unit.cpp compiles and runs without hardware.
//   - With -DHAVE_VORTEX2_H: wired directly to real Vortex sw/runtime/include/vortex2.h
//     (vx_device_open(0, &dev), vx_device_query, vx_module_load_bytes, vx_enqueue_launch,
//      timeline vx_event_*).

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
  std::unordered_map<std::string, vx_kernel_h> kernels_by_name;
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

#ifdef HAVE_VORTEX2_H
static constexpr uint64_t kInfiniteTimeout = std::numeric_limits<uint64_t>::max();
#endif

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
#ifdef HAVE_VORTEX2_H
    if (vx_device_open(0, &device) != VX_SUCCESS)
      return set_err_locked(hipErrorInitializationError);
    vx_queue_info_t qinfo{};
    qinfo.struct_size = sizeof(qinfo);
    qinfo.priority = VX_QUEUE_PRIORITY_NORMAL;
    if (vx_queue_create(device, &qinfo, &default_queue) != VX_SUCCESS)
      return set_err_locked(hipErrorInitializationError);

    uint64_t num_threads = 4, num_warps = 4, num_cores = 1;
    uint64_t gmem = 256ULL * 1024 * 1024, lmem = 16ULL * 1024;
    vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads);
    vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps);
    vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores);
    vx_device_query(device, VX_CAPS_GLOBAL_MEM_SIZE, &gmem);
    vx_device_query(device, VX_CAPS_LOCAL_MEM_SIZE, &lmem);

    prop.totalGlobalMem = static_cast<size_t>(gmem);
    prop.sharedMemPerBlock = static_cast<size_t>(lmem);
    prop.warpSize = static_cast<int>(num_threads);
    prop.maxThreadsPerBlock = static_cast<int>(num_threads * num_warps);
    prop.regsPerBlock = 32 * prop.maxThreadsPerBlock;
    prop.multiProcessorCount = static_cast<int>(num_cores);
#else
    prop.totalGlobalMem = 256ULL * 1024 * 1024;
    prop.sharedMemPerBlock = 16ULL * 1024;
    prop.regsPerBlock = 32 * 16;
    prop.warpSize = 4;            // VX_CFG_NUM_THREADS
    prop.maxThreadsPerBlock = 16; // VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS
    prop.multiProcessorCount = 1;
#endif
    prop.maxThreadsDim[0] = prop.maxThreadsPerBlock;
    prop.maxThreadsDim[1] = prop.maxThreadsPerBlock;
    prop.maxThreadsDim[2] = prop.maxThreadsPerBlock;
    prop.maxGridSize[0] = 65535;
    prop.maxGridSize[1] = 65535;
    prop.maxGridSize[2] = 65535;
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
};

struct ihipEvent_t {
  vx_event_h event = nullptr;
  uint64_t signal_value = 0;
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
#ifdef HAVE_VORTEX2_H
  uint32_t n = 0;
  if (vx_device_count(&n) != VX_SUCCESS)
    return hipErrorInitializationError;
  *count = static_cast<int>(n);
#else
  *count = 1;
#endif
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
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
  *prop = rt.prop;
  return hipSuccess;
}

// ---- 3. Memory Management API (L07.2) ----
hipError_t hipMalloc(void** ptr, size_t size) {
  if (!ptr)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
  if (size == 0) {
    *ptr = nullptr;
    return rt.set_err_locked(hipSuccess);
  }
  if (size > rt.prop.totalGlobalMem)
    return rt.set_err_locked(hipErrorMemoryAllocation);

  DeviceBuffer buf;
  buf.size = size;
#ifdef HAVE_VORTEX2_H
  if (vx_buffer_create(rt.device, size, VX_MEM_READ_WRITE, &buf.vx_buf) != VX_SUCCESS)
    return rt.set_err_locked(hipErrorMemoryAllocation);
  if (vx_buffer_address(buf.vx_buf, &buf.dev_addr) != VX_SUCCESS) {
    vx_buffer_release(buf.vx_buf);
    return rt.set_err_locked(hipErrorMemoryAllocation);
  }
#else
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
#ifdef HAVE_VORTEX2_H
  // Lifetime contract (L07.3): drain in-flight queue before releasing backing buffer.
  if (rt.default_queue)
    vx_queue_finish(rt.default_queue, kInfiniteTimeout);
  if (it->second.vx_buf)
    vx_buffer_release(it->second.vx_buf);
#endif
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
#ifdef HAVE_VORTEX2_H
  uint8_t pattern = static_cast<uint8_t>(value & 0xFF);
  vx_event_h ev = nullptr;
  if (vx_enqueue_fill_buffer(rt.default_queue, dbuf->vx_buf, off, sizeBytes,
                             &pattern, 1, 0, nullptr, &ev) != VX_SUCCESS)
    return rt.set_err_locked(hipErrorUnknown);
  if (ev) {
    vx_event_wait_value(ev, 1, kInfiniteTimeout);
    vx_event_release(ev);
  }
#else
  std::memset(dbuf->host_backing.data() + off, value, sizeBytes);
#endif
  return rt.set_err_locked(hipSuccess);
}

static hipError_t memcpy_impl(void* dst, const void* src, size_t sizeBytes,
                              hipMemcpyKind kind, hipStream_t stream, bool sync) {
  if (sizeBytes == 0)
    return hipSuccess;
  if (!dst || !src)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;

  if (kind == hipMemcpyHostToHost) {
    std::memcpy(dst, src, sizeBytes);
    return rt.set_err_locked(hipSuccess);
  }

#ifdef HAVE_VORTEX2_H
  vx_queue_h q = (stream && stream->queue) ? stream->queue : rt.default_queue;
  vx_event_h ev = nullptr;
#else
  (void)stream;
  (void)sync;
#endif

  if (kind == hipMemcpyHostToDevice) {
    DeviceBuffer* dbuf = nullptr;
    size_t off = 0;
    if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(dst), sizeBytes, &dbuf, &off))
      return rt.set_err_locked(hipErrorInvalidValue);
#ifdef HAVE_VORTEX2_H
    if (vx_enqueue_write(q, dbuf->vx_buf, off, src, sizeBytes, 0, nullptr, &ev) != VX_SUCCESS)
      return rt.set_err_locked(hipErrorUnknown);
#else
    std::memcpy(dbuf->host_backing.data() + off, src, sizeBytes);
#endif
  } else if (kind == hipMemcpyDeviceToHost) {
    DeviceBuffer* sbuf = nullptr;
    size_t off = 0;
    if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(src), sizeBytes, &sbuf, &off))
      return rt.set_err_locked(hipErrorInvalidValue);
#ifdef HAVE_VORTEX2_H
    if (vx_enqueue_read(q, dst, sbuf->vx_buf, off, sizeBytes, 0, nullptr, &ev) != VX_SUCCESS)
      return rt.set_err_locked(hipErrorUnknown);
#else
    std::memcpy(dst, sbuf->host_backing.data() + off, sizeBytes);
#endif
  } else if (kind == hipMemcpyDeviceToDevice) {
    DeviceBuffer *dbuf = nullptr, *sbuf = nullptr;
    size_t doff = 0, soff = 0;
    if (!rt.find_buffer_locked(reinterpret_cast<uint64_t>(dst), sizeBytes, &dbuf, &doff) ||
        !rt.find_buffer_locked(reinterpret_cast<uint64_t>(src), sizeBytes, &sbuf, &soff))
      return rt.set_err_locked(hipErrorInvalidValue);
#ifdef HAVE_VORTEX2_H
    if (vx_enqueue_copy(q, dbuf->vx_buf, doff, sbuf->vx_buf, soff, sizeBytes,
                        0, nullptr, &ev) != VX_SUCCESS)
      return rt.set_err_locked(hipErrorUnknown);
#else
    std::memmove(dbuf->host_backing.data() + doff, sbuf->host_backing.data() + soff, sizeBytes);
#endif
  } else {
    return rt.set_err_locked(hipErrorNotSupported);
  }

#ifdef HAVE_VORTEX2_H
  if (ev) {
    if (sync)
      vx_event_wait_value(ev, 1, kInfiniteTimeout);
    vx_event_release(ev);
  }
#endif
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes,
                     hipMemcpyKind kind) {
  return memcpy_impl(dst, src, sizeBytes, kind, nullptr, /*sync=*/true);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                          hipMemcpyKind kind, hipStream_t stream) {
  return memcpy_impl(dst, src, sizeBytes, kind, stream, /*sync=*/false);
}

// ---- 4. Synchronization, Streams & Events (L07.3) ----
hipError_t hipDeviceSynchronize(void) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
#ifdef HAVE_VORTEX2_H
  if (rt.default_queue && vx_queue_finish(rt.default_queue, kInfiniteTimeout) != VX_SUCCESS)
    return rt.set_err_locked(hipErrorUnknown);
#endif
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipStreamCreate(hipStream_t* stream) {
  if (!stream)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
  auto* s = new ihipStream_t{};
#ifdef HAVE_VORTEX2_H
  vx_queue_info_t qinfo{};
  qinfo.struct_size = sizeof(qinfo);
  qinfo.priority = VX_QUEUE_PRIORITY_NORMAL;
  if (vx_queue_create(rt.device, &qinfo, &s->queue) != VX_SUCCESS) {
    delete s;
    return rt.set_err_locked(hipErrorUnknown);
  }
#endif
  *stream = s;
  return hipSuccess;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  if (!stream)
    return hipSuccess;
#ifdef HAVE_VORTEX2_H
  if (stream->queue) {
    vx_queue_finish(stream->queue, kInfiniteTimeout);
    vx_queue_release(stream->queue);
  }
#endif
  delete stream;
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
#ifdef HAVE_VORTEX2_H
  vx_queue_h q = (stream && stream->queue) ? stream->queue : rt.default_queue;
  if (q && vx_queue_finish(q, kInfiniteTimeout) != VX_SUCCESS)
    return rt.set_err_locked(hipErrorUnknown);
#else
  (void)stream;
#endif
  return hipSuccess;
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event,
                              unsigned int flags) {
  if (!event || flags != 0)
    return hipErrorInvalidValue;
#ifdef HAVE_VORTEX2_H
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  vx_queue_h q = (stream && stream->queue) ? stream->queue : rt.default_queue;
  if (event->event && event->recorded) {
    if (vx_enqueue_wait_value(q, event->event, event->signal_value,
                              0, nullptr, nullptr) != VX_SUCCESS)
      return rt.set_err_locked(hipErrorUnknown);
  }
#else
  (void)stream;
#endif
  return hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t* event) {
  if (!event)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
  auto* e = new ihipEvent_t{};
#ifdef HAVE_VORTEX2_H
  if (vx_event_create(rt.device, &e->event) != VX_SUCCESS) {
    delete e;
    return rt.set_err_locked(hipErrorUnknown);
  }
#endif
  *event = e;
  return hipSuccess;
}

hipError_t hipEventDestroy(hipEvent_t event) {
  if (!event)
    return hipSuccess;
#ifdef HAVE_VORTEX2_H
  if (event->event)
    vx_event_release(event->event);
#endif
  delete event;
  return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  if (!event)
    return hipErrorInvalidValue;
  auto& rt = runtime();
  std::lock_guard<std::mutex> lk(rt.mu);
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;
  event->signal_value += 1;
#ifdef HAVE_VORTEX2_H
  vx_queue_h q = (stream && stream->queue) ? stream->queue : rt.default_queue;
  if (vx_enqueue_signal(q, event->event, event->signal_value,
                        0, nullptr, nullptr) != VX_SUCCESS)
    return rt.set_err_locked(hipErrorUnknown);
#else
  (void)stream;
#endif
  event->recorded = true;
  event->timestamp = std::chrono::steady_clock::now();
  return hipSuccess;
}

hipError_t hipEventSynchronize(hipEvent_t event) {
  if (!event)
    return hipErrorInvalidValue;
#ifdef HAVE_VORTEX2_H
  if (event->event && event->recorded) {
    if (vx_event_wait_value(event->event, event->signal_value, kInfiniteTimeout) != VX_SUCCESS)
      return hipErrorUnknown;
  }
#endif
  return hipSuccess;
}

hipError_t hipEventQuery(hipEvent_t event) {
  if (!event)
    return hipErrorInvalidValue;
  if (!event->recorded)
    return hipErrorNotReady;
#ifdef HAVE_VORTEX2_H
  uint64_t val = 0;
  if (vx_event_get_value(event->event, &val) != VX_SUCCESS)
    return hipErrorUnknown;
  return (val >= event->signal_value) ? hipSuccess : hipErrorNotReady;
#else
  return hipSuccess;
#endif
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
  hipError_t init = rt.ensure_init_locked();
  if (init != hipSuccess)
    return init;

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
  uint32_t total_lmem = static_cast<uint32_t>(meta.static_lmem_bytes + sharedMemBytes);
  std::vector<uint8_t> arg_blob = pack_kernel_args(meta, args);

#ifdef HAVE_VORTEX2_H
  if (!rk.fatbin || !rk.fatbin->vxbin_bytes || rk.fatbin->vxbin_size == 0)
    return rt.set_err_locked(hipErrorInvalidDeviceFunction);
  if (!rk.fatbin->module) {
    if (vx_module_load_bytes(rt.device, rk.fatbin->vxbin_bytes,
                             rk.fatbin->vxbin_size, &rk.fatbin->module) != VX_SUCCESS)
      return rt.set_err_locked(hipErrorInitializationError);
  }
  vx_kernel_h k = nullptr;
  auto kit = rk.fatbin->kernels_by_name.find(rk.device_name);
  if (kit != rk.fatbin->kernels_by_name.end()) {
    k = kit->second;
  } else {
    if (vx_module_get_kernel(rk.fatbin->module, rk.device_name.c_str(), &k) != VX_SUCCESS)
      return rt.set_err_locked(hipErrorInvalidDeviceFunction);
    rk.fatbin->kernels_by_name[rk.device_name] = k;
  }

  vx_launch_info_t linfo{};
  linfo.struct_size = sizeof(linfo);
  linfo.kernel = k;
  linfo.args_host = arg_blob.empty() ? nullptr : arg_blob.data();
  linfo.args_size = arg_blob.size();
  linfo.ndim = 3;
  linfo.grid_dim[0] = numBlocks.x;
  linfo.grid_dim[1] = numBlocks.y;
  linfo.grid_dim[2] = numBlocks.z;
  linfo.block_dim[0] = dimBlocks.x;
  linfo.block_dim[1] = dimBlocks.y;
  linfo.block_dim[2] = dimBlocks.z;
  linfo.lmem_size = total_lmem;

  vx_queue_h q = (stream && stream->queue) ? stream->queue : rt.default_queue;
  if (vx_enqueue_launch(q, &linfo, 0, nullptr, nullptr) != VX_SUCCESS)
    return rt.set_err_locked(hipErrorUnknown);
#else
  (void)numBlocks;
  (void)stream;
  (void)total_lmem;
  (void)arg_blob;
#endif
  return rt.set_err_locked(hipSuccess);
}

hipError_t hipLaunchKernel_spt(const void*, dim3, dim3, void**, size_t,
                               hipStream_t) {
  // Explicitly reject per-thread default stream instead of silently aliasing legacy stream.
  return hipErrorNotSupported;
}

} // extern "C"
