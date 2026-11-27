// Shared binary container layout between:
//   - Compiler (L03.2 RISCVVortexKEntryPass + L06.1 RISCVVortexLowerSharedMemPass)
//   - Offload Packager (L07.1 VortexHIPToolChain -> -fcuda-include-gpubinary)
//   - Native Runtime (L07.2 libhipvortex)
//
// Container layout ("VXFATBIN" little-endian):
//   [VxFatbinHeader]
//   [vxbin payload bytes   @ vxbin_offset, length vxbin_size]
//   [VXKARGS table bytes   @ kargs_offset, length kargs_size]
//
// VXKARGS table layout ("VXKARGS\0" little-endian):
//   [VxKArgsTableHeader]
//   Repeated num_kernels times:
//     [VxKArgsKernelHeader]
//     [name bytes (name_len bytes, NOT null-terminated)]
//     [VxKArgsFieldDesc * num_args]
#pragma once

#include <cstdint>

namespace vortex_hip {

inline constexpr char kFatbinMagic[8] = {'V', 'X', 'F', 'A', 'T', 'B', 'I', 'N'};
inline constexpr char kKArgsMagic[8]  = {'V', 'X', 'K', 'A', 'R', 'G', 'S', '\0'};
inline constexpr uint32_t kContainerVersion = 1;

struct VxFatbinHeader {
  char magic[8];
  uint32_t version;
  uint32_t flags;
  uint64_t vxbin_offset;
  uint64_t vxbin_size;
  uint64_t kargs_offset;
  uint64_t kargs_size;
};

struct VxKArgsTableHeader {
  char magic[8];
  uint32_t version;
  uint32_t num_kernels;
};

struct VxKArgsKernelHeader {
  uint32_t name_len;
  uint32_t total_arg_bytes;
  uint32_t static_lmem_bytes; // Populated by L06.1 RISCVVortexLowerSharedMemPass
  uint32_t num_args;
};

struct VxKArgsFieldDesc {
  uint32_t offset;
  uint32_t size;
  uint32_t align;
  uint32_t kind; // 0 = scalar, 1 = device pointer, 2 = byval struct
};

} // namespace vortex_hip
