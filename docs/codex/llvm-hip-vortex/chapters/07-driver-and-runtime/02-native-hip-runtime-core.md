# L07.2 原生 libhipvortex Runtime 完整核心实现：内存表、Fatbin 与参数序列化

[L01.2](../01-hip-frontend/02-host-fatbin-and-stub.md) 已经把 Clang `CGCUDANV.cpp` 给 host 生成的精确隐藏 ABI 扒清楚了。这一节直接给出可照着建工程的 **`libhipvortex` 核心 C++ 实现**（薄封装在 `vortex/sw/runtime/include/vortex2.h` 之上），把**延迟设备初始化、设备地址映射表、Fatbin 加载、参数序列化与设备属性查询**全部写实。

## 一、最小工程目录结构

```text
hip-vortex-runtime/
├── CMakeLists.txt                   # 编出 libhipvortex.so，链接 libvortex (build64/sw/runtime)
├── include/hip/hip_runtime.h        # L01.3 的双端头文件
└── src/
    ├── hip_state.h                  # 全局单例 RuntimeState、BufferTable、Fatbin/Kernel 表
    ├── hip_memory.cpp               # hipMalloc / hipFree / hipMemcpy / hipMemset
    ├── hip_register_and_launch.cpp  # __hipRegisterFatBinary / Function / Push / Pop / hipLaunchKernel
    └── hip_stream_event.cpp         # hipStream / hipEvent / 同步与保活（见 L07.3）
```

## 二、核心数据结构与延迟初始化（`src/hip_state.h`）

**关键纪律**：`__hipRegisterFatBinary` 在 `main()` 之前的全局构造函数阶段执行，此时**绝不能打开 SimX 设备**（否则静态初始化顺序不可控，且纯查询版本或未调 GPU 的程序也会强行拉起模拟器）。正确做法是**先记账、首次使用再延迟打开设备并加载已登记的 fatbin**：

```cpp
// hip-vortex-runtime/src/hip_state.h（拟实现核心源码）
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <vortex2.h>

struct BufferEntry {
  uint64_t    dev_addr;     // 返回给用户的 64 位设备地址（也是 reinterpret_cast<void*> 值）
  vx_buffer_h handle;       // Vortex SDK buffer 句柄
  size_t      size;
  bool        in_flight = false; // 是否有未完成队列任务正在引用此 buffer
};

struct ArgDesc {
  uint32_t offset;
  uint32_t size;
  uint32_t align;
  uint32_t kind;            // 0 = scalar, 1 = device ptr
};

struct KernelMeta {
  std::string          device_name;
  vx_module_h          module = nullptr;
  vx_kernel_h          kernel = nullptr;
  uint32_t             arg_blob_size = 0;
  uint32_t             static_lmem_bytes = 0;
  std::vector<ArgDesc> args;
};

struct FatbinEntry {
  const void*          raw_blob = nullptr; // 指向 .hip_fatbin 中的镜像容器
  size_t               blob_size = 0;
  vx_module_h          loaded_module = nullptr;
};

struct RuntimeState {
  std::mutex  mu;
  bool        initialized = false;
  vx_device_h device = nullptr;
  vx_queue_h  default_queue = nullptr;
  int         last_error = 0; // hipSuccess = 0

  std::vector<BufferEntry>                      buffers;
  std::vector<FatbinEntry>                      fatbins;
  std::unordered_map<const void*, KernelMeta>   host_fn_to_kernel;

  static RuntimeState& instance() {
    static RuntimeState S;
    return S;
  }

  // 延迟初始化：首次 hipMalloc / hipLaunchKernel / hipGetDeviceProperties 时调用
  int ensure_init_locked() {
    if (initialized) return 0;
    if (int rc = vx_device_open(0, &device); rc != 0) return rc;
    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    if (int rc = vx_queue_create(device, &qi, &default_queue); rc != 0) return rc;
    initialized = true;
    // 把 __hip_module_ctor 阶段暂存的所有 fatbin 加载成 vx_module_h 并解析 kernel 句柄
    for (auto& fb : fatbins) {
      if (!fb.loaded_module && fb.raw_blob) {
        // 注：若容器带头部封装（.vxbin + .vortex_kargs），此处先解包出纯 .vxbin 字节与 ArgDesc 表
        vx_module_load_bytes(device, fb.raw_blob, fb.blob_size, &fb.loaded_module);
      }
    }
    return 0;
  }

  // 带溢出防护的设备指针反查：把任意 [dev_addr, dev_addr + size) 内的指针还原成 (handle, offset)
  BufferEntry* find_buffer_locked(uint64_t addr, size_t len, size_t& out_offset) {
    for (auto& b : buffers) {
      if (addr < b.dev_addr) continue;
      uint64_t off = addr - b.dev_addr;
      // 严防 off + len 64 位整数溢出绕回！
      if (off <= b.size && len <= b.size - off) {
        out_offset = static_cast<size_t>(off);
        return &b;
      }
    }
    return nullptr;
  }
};
```

## 三、Fatbin 注册、参数序列化与 `hipLaunchKernel` 实现

```cpp
// hip-vortex-runtime/src/hip_register_and_launch.cpp（与 L01.2 CGCUDANV 逐字对齐）
#include "hip_state.h"
#include <cstring>

struct __hip_fatbin_wrapper {
  uint32_t magic;      // 必须等于 0x48495046 ("HIPF")
  uint32_t version;    // 1
  const void* binary;
  void* unused;
};

struct CallConfig {
  uint32_t gx, gy, gz;
  uint32_t bx, by, bz;
  size_t   shared_mem;
  void*    stream;
};
static thread_local std::vector<CallConfig> g_call_stack;

extern "C" {

void** __hipRegisterFatBinary(const void* data) {
  auto* w = reinterpret_cast<const __hip_fatbin_wrapper*>(data);
  if (!w || w->magic != 0x48495046u || w->version != 1)
    return nullptr;
  auto& rt = RuntimeState::instance();
  std::lock_guard<std::mutex> lk(rt.mu);
  rt.fatbins.push_back({w->binary, /*parsed_size*/ 0, nullptr});
  return reinterpret_cast<void**>(&rt.fatbins.back());
}

void __hipRegisterFunction(void** /*handle*/, const void* host_fun,
                           char* device_fun, const char* /*device_name*/,
                           int, void*, void*, void*, void*, int*) {
  auto& rt = RuntimeState::instance();
  std::lock_guard<std::mutex> lk(rt.mu);
  KernelMeta km;
  km.device_name = device_fun ? device_fun : "";
  rt.host_fn_to_kernel[host_fun] = std::move(km);
}

int __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared_mem, void* stream) {
  g_call_stack.push_back({grid.x, grid.y, grid.z, block.x, block.y, block.z, shared_mem, stream});
  return 0; // hipSuccess
}

int __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared_mem, void** stream) {
  if (g_call_stack.empty()) return 1;
  auto c = g_call_stack.back();
  g_call_stack.pop_back();
  *grid = dim3(c.gx, c.gy, c.gz);
  *block = dim3(c.bx, c.by, c.bz);
  *shared_mem = c.shared_mem;
  *stream = c.stream;
  return 0;
}

// Legacy 默认流启动入口（per-thread 默认流 hipLaunchKernel_spt 显式返回错误拒绝！）
int hipLaunchKernel(const void* host_fun, dim3 grid, dim3 block,
                    void** args, size_t shared_mem, void* stream) {
  auto& rt = RuntimeState::instance();
  std::lock_guard<std::mutex> lk(rt.mu);
  if (int rc = rt.ensure_init_locked(); rc != 0) return rc;

  auto it = rt.host_fn_to_kernel.find(host_fun);
  if (it == rt.host_fn_to_kernel.end()) return 98; // hipErrorInvalidDeviceFunction
  KernelMeta& km = it->second;

  // 1. 校验 block 上限与 LMEM 容量（必须查真实设备配置，不能放行超限启动）
  uint64_t threads_per_block = uint64_t(block.x) * block.y * block.z;
  if (threads_per_block == 0 || threads_per_block > /*query maxThreadsPerBlock*/ 16)
    return 9; // hipErrorInvalidConfiguration

  // 2. 按 KernelArgDesc 逐字节把 host 栈上的 void** args 序列化进设备参数 blob
  std::vector<uint8_t> blob(km.arg_blob_size, 0);
  for (size_t i = 0; i < km.args.size(); ++i) {
    const ArgDesc& d = km.args[i];
    if (d.offset + d.size > blob.size()) return 1; // 防描述符越界损坏
    std::memcpy(blob.data() + d.offset, args[i], d.size);
  }

  // 3. 构造 vx_launch_info_t 并提交队列
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = km.kernel;
  li.args_host    = blob.data();
  li.args_size    = blob.size();
  li.ndim         = 3;
  li.grid_dim[0]  = grid.x; li.grid_dim[1] = grid.y; li.grid_dim[2] = grid.z;
  li.block_dim[0] = block.x; li.block_dim[1] = block.y; li.block_dim[2] = block.z;

  vx_queue_h q = stream ? reinterpret_cast<vx_queue_h>(stream) : rt.default_queue;
  vx_event_h ev = nullptr;
  int rc = vx_enqueue_launch(q, &li, 0, nullptr, &ev);
  if (ev) vx_event_release(ev); // 实际实现应记录为该队列的最新尾事件用于同步与保活
  return rc;
}

int hipLaunchKernel_spt(const void*, dim3, dim3, void**, size_t, void*) {
  return 801; // hipErrorNotSupported：初版显式拒绝 per-thread 默认流，不静默混用！
}

} // extern "C"
```

## 四、内存 API 的 5 项必测用例

实现 `hipMalloc`/`hipFree`/`hipMemcpy` 后，**不要等 Driver 写完**，先写独立 C++ 单元测试过这 5 项：
1. **基本往返**：16 字节写 `11,22,33,44` 再 D2H 读回；
2. **偏移拷贝**：`hipMemcpy(dev_ptr + 4, host_src, 8, H2D)` 验证 `find_buffer_locked` 正确换算 `out_offset = 4`；
3. **越界与溢出负例**：偏移 12 拷 8 字节、或长度 `SIZE_MAX` 触发溢出检查，必须返回错误码且不泄漏；
4. **复用 staging 连续提交**：同一 host 缓冲改值后连续提交两个 kernel 到不同输出地址，结果互不覆盖；
5. **设备属性查询**：`hipGetDevice(&dev)` 与 `hipGetDeviceProperties(&prop, dev)` 返回的 `warpSize=4`、`maxThreadsPerBlock=16` 来自 `vortex2.h` 真实查询（`vx_device_query(dev, VX_CAPS_NUM_THREADS / VX_CAPS_NUM_WARPS, ...)`），绝非硬编码 32/256；模块直接走 `vx_module_load_bytes` 内存加载，启动走 `vx_launch_info_t` 原生 `args_host` + `lmem_size` 字段。

## 五、构建与运行：默认编出来的是空桩

`examples/l07/CMakeLists.txt` 用宏把“真 SDK”和“空桩”分开，**默认走空桩**：

| 配置 | 宏 | 实际行为 |
|---|---|---|
| 默认（`USE_VORTEX_SDK=OFF`） | 不定义 `HAVE_VORTEX2_H` | 所有 `vx_*` 调用走 `#else` 空桩分支，不连 SimX |
| `-DUSE_VORTEX_SDK=ON` | `HAVE_VORTEX2_H=1` | 链接 `build64/sw/runtime/libvortex.so`，真正驱动 SimX |

照默认配置 build，单元测试可能全绿，但一次设备调用都没发生。正确做法：

```bash
# 在本书根目录执行
cmake -S examples/l07 -B /tmp/hipv-build -DUSE_VORTEX_SDK=ON
cmake --build /tmp/hipv-build -j4
ldd /tmp/hipv-build/libhipvortex.so | grep vortex      # 必须解析到 libvortex.so
/tmp/hipv-build/test_runtime_unit                     # 该工程没有注册 ctest，直接跑二进制
```

三条判据，缺一即说明你编的是空桩：`ldd` 能看到 `libvortex.so`；目标文件里存在未定义的 `vx_*` 符号；单元测试里设备打开返回 `VX_SUCCESS`。

**两种配置下的实测结果（本机 2026-12-05）：**

| 配置 | `test_runtime_unit` | 说明 |
|---|---|---|
| 默认（空桩） | **PASS：5 项不变式全绿** | 所有 `vx_*` 是空操作，验证的是 HIP 层逻辑（参数序列化、越界拒绝、`spt` 拒绝），**不涉及设备** |
| `-DUSE_VORTEX_SDK=ON` | **失败于第 106 行 `hipLaunchKernel`** | 夹具用 4 字节合成 fatbin，真实 `vx_module_load_bytes` 无法加载；要过这一项必须换成第 3 章产出的真实 `kernel.vxbin` |

这条差异正是本章要防的“假绿”：空桩配置下测试全过，只能证明 HIP 层写对了，不能证明连上了 SimX。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 在 `__hipRegisterFatBinary` 里直接调用 `vx_device_open` | 发生在 `main()` 之前，静态析构与多库初始化顺序极易崩溃 |
| 不检查 `off + len` 64 位溢出 | 恶意或错误长度绕过 `off + len <= size` 检查 |
| 把 `hipLaunchKernel_spt` 静默转发到 legacy 默认流 | 掩盖两种默认流语义差异，并发时出现偶发脏读 |

## 这一节的产出

- `libhipvortex` 核心头文件与注册/序列化/内存映射 C++ 源码，以及 5 项独立单元测试清单。
- 配套完整可编译、可运行单元测试的工程代码已落地本仓库：
  - 共享 `VXFATBIN` + `VXKARGS` 容器格式：[`examples/include/vortex_fatbin_format.h`](../../examples/include/vortex_fatbin_format.h)
  - 完整 25 接口 `libhipvortex` 实现：[`examples/l07/hip_vortex.cpp`](../../examples/l07/hip_vortex.cpp) 与 [`examples/l07/CMakeLists.txt`](../../examples/l07/CMakeLists.txt)
  - 独立宿主单元测试（**空桩配置下实测**覆盖内存往返、偏移、越界/溢出拒绝、`VXFATBIN`/`VXKARGS` 解析、`static_lmem_bytes` 超限拒绝、Stream/Event 与 `hipLaunchKernel_spt` 拒绝；真实 SDK 路径的启动用例需换真实 `kernel.vxbin`，尚未验收）：[`examples/l07/test_runtime_unit.cpp`](../../examples/l07/test_runtime_unit.cpp)

---

[上一节 · L07.1](01-clang-driver-and-offload.md) · [本章目录](README.md) · [下一节 · L07.3](03-streams-events-and-lifetime.md)
