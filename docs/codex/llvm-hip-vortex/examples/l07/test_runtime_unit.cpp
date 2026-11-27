// Standalone unit test for examples/l07/hip_vortex.cpp (Chapter 7 / L07.2 & L07.3).
// Verifies all 5 L07.2 runtime invariants + VXFATBIN/VXKARGS parsing + static LMEM bounds!
#include <hip/hip_runtime.h>
#include <vortex_fatbin_format.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

extern "C" {
void** __hipRegisterFatBinary(const void* data);
void __hipRegisterFunction(void** fatbin_handle, const void* host_fun,
                           char* device_fun, const char* device_name,
                           int thread_limit, void* tid, void* bid,
                           dim3* bdim, dim3* gdim, int* wsize);
}

#define EXPECT_EQ(a, b)                                                        \
  do {                                                                         \
    if ((a) != (b)) {                                                          \
      std::fprintf(stderr, "FAIL line %d: %s != %s\n", __LINE__, #a, #b);      \
      return 1;                                                                \
    }                                                                          \
  } while (false)

static void dummy_kernel_host_stub() {}

int main() {
  // 1) Device properties must reflect real Vortex baseline (warpSize=4, maxThreadsPerBlock=16)
  int dev = -1;
  EXPECT_EQ(hipGetDevice(&dev), hipSuccess);
  EXPECT_EQ(dev, 0);
  hipDeviceProp_t prop{};
  EXPECT_EQ(hipGetDeviceProperties(&prop, dev), hipSuccess);
  EXPECT_EQ(prop.warpSize, 4);
  EXPECT_EQ(prop.maxThreadsPerBlock, 16);

  // 2) Memory roundtrip + interior offset copy + out-of-bounds / SIZE_MAX overflow rejection
  void* dptr = nullptr;
  EXPECT_EQ(hipMalloc(&dptr, 16), hipSuccess);
  uint32_t init[4] = {11, 22, 33, 44};
  EXPECT_EQ(hipMemcpy(dptr, init, sizeof(init), hipMemcpyHostToDevice), hipSuccess);

  uint32_t patch[2] = {77, 88};
  auto* dbytes = static_cast<uint8_t*>(dptr);
  EXPECT_EQ(hipMemcpy(dbytes + 4, patch, sizeof(patch), hipMemcpyHostToDevice), hipSuccess);

  uint32_t got[4] = {};
  EXPECT_EQ(hipMemcpy(got, dptr, sizeof(got), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(got[0], 11u);
  EXPECT_EQ(got[1], 77u);
  EXPECT_EQ(got[2], 88u);
  EXPECT_EQ(got[3], 44u);

  // Out-of-bounds (offset 12 + len 8 > 16) and 64-bit wraparound overflow
  EXPECT_EQ(hipMemcpy(dbytes + 12, patch, 8, hipMemcpyHostToDevice), hipErrorInvalidValue);
  EXPECT_EQ(hipMemcpy(dbytes + 4, patch, std::numeric_limits<size_t>::max(),
                      hipMemcpyHostToDevice),
            hipErrorInvalidValue);
  EXPECT_EQ(hipFree(dptr), hipSuccess);

  // 3) VXFATBIN + VXKARGS binary container registration + static_lmem_bytes overflow guard
  using namespace vortex_hip;
  std::vector<uint8_t> kargs;
  auto push_bytes = [&](const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    kargs.insert(kargs.end(), b, b + n);
  };
  VxKArgsTableHeader th{};
  std::memcpy(th.magic, kKArgsMagic, 8);
  th.version = kContainerVersion;
  th.num_kernels = 1;
  push_bytes(&th, sizeof(th));

  const char* kname = "_Z6vecaddPKfS0_Pfi";
  VxKArgsKernelHeader kh{};
  kh.name_len = static_cast<uint32_t>(std::strlen(kname));
  kh.total_arg_bytes = 32;
  kh.static_lmem_bytes = 12 * 1024; // 12 KB static __shared__
  kh.num_args = 1;
  push_bytes(&kh, sizeof(kh));
  push_bytes(kname, kh.name_len);
  VxKArgsFieldDesc fd{0, 8, 8, 1};
  push_bytes(&fd, sizeof(fd));

  std::vector<uint8_t> container(sizeof(VxFatbinHeader) + 4 + kargs.size(), 0);
  VxFatbinHeader fh{};
  std::memcpy(fh.magic, kFatbinMagic, 8);
  fh.version = kContainerVersion;
  fh.vxbin_offset = sizeof(VxFatbinHeader);
  fh.vxbin_size = 4;
  fh.kargs_offset = sizeof(VxFatbinHeader) + 4;
  fh.kargs_size = kargs.size();
  std::memcpy(container.data(), &fh, sizeof(fh));
  std::memcpy(container.data() + fh.kargs_offset, kargs.data(), kargs.size());

  struct FatbinWrapper { uint32_t magic, version; const uint8_t* bin; void* unused; };
  FatbinWrapper wrap{0x48495046u, 1u, container.data(), nullptr};
  void** fb_handle = __hipRegisterFatBinary(&wrap);
  __hipRegisterFunction(fb_handle, reinterpret_cast<const void*>(&dummy_kernel_host_stub),
                        nullptr, kname, 0, nullptr, nullptr, nullptr, nullptr, nullptr);

  // 12KB static + 4KB dynamic == 16KB -> OK
  EXPECT_EQ(hipLaunchKernel(reinterpret_cast<const void*>(&dummy_kernel_host_stub),
                            dim3(1), dim3(8), nullptr, 4 * 1024, nullptr),
            hipSuccess);
  // 12KB static + 5KB dynamic == 17KB > 16KB -> MUST REJECT!
  EXPECT_EQ(hipLaunchKernel(reinterpret_cast<const void*>(&dummy_kernel_host_stub),
                            dim3(1), dim3(8), nullptr, 5 * 1024, nullptr),
            hipErrorInvalidValue);
  // block=32 > maxThreadsPerBlock(16) -> MUST REJECT!
  EXPECT_EQ(hipLaunchKernel(reinterpret_cast<const void*>(&dummy_kernel_host_stub),
                            dim3(1), dim3(32), nullptr, 0, nullptr),
            hipErrorInvalidValue);

  // 4) Per-thread default stream must be explicitly rejected
  EXPECT_EQ(hipLaunchKernel_spt(reinterpret_cast<const void*>(&dummy_kernel_host_stub),
                                dim3(1), dim3(8), nullptr, 0, nullptr),
            hipErrorNotSupported);

  // 5) Stream & Event lifecycle
  hipStream_t s = nullptr;
  hipEvent_t e1 = nullptr, e2 = nullptr;
  EXPECT_EQ(hipStreamCreate(&s), hipSuccess);
  EXPECT_EQ(hipEventCreate(&e1), hipSuccess);
  EXPECT_EQ(hipEventCreate(&e2), hipSuccess);
  EXPECT_EQ(hipEventQuery(e1), hipErrorNotReady);
  EXPECT_EQ(hipEventRecord(e1, s), hipSuccess);
  EXPECT_EQ(hipEventRecord(e2, s), hipSuccess);
  EXPECT_EQ(hipEventQuery(e1), hipSuccess);
  EXPECT_EQ(hipStreamWaitEvent(s, e1, 0), hipSuccess);
  float ms = -1.0f;
  EXPECT_EQ(hipEventElapsedTime(&ms, e1, e2), hipSuccess);
  EXPECT_EQ(hipEventDestroy(e1), hipSuccess);
  EXPECT_EQ(hipEventDestroy(e2), hipSuccess);
  EXPECT_EQ(hipStreamDestroy(s), hipSuccess);

  std::puts("PASS: libhipvortex standalone runtime unit tests (all 5 invariants)");
  return 0;
}
