# L07.3 队列、Stream/Event 依赖、保活契约与一键编译目标验收

有了核心内存与启动机制，最后补齐**多 kernel 流水线的顺序/依赖/保活契约**，并钉死整本书的最终验收目标程序 `vecadd.hip`。

## 一、Stream / Event 映射与在途资源保活契约

| HIP 概念 | 底层映射 | 契约边界 |
|---|---|---|
| `hipStream_t` | `vx_queue_h` + 记录该队列最新 `last_event` | 同流内 FIFO；`hipStreamSynchronize` 等待 `last_event` |
| Legacy 默认流（`nullptr`） | `RuntimeState::default_queue` | 与显式流交互策略显式写明（同步或隐式屏障） |
| Per-thread 默认流 | **拒绝**（`hipLaunchKernel_spt` 返回错误） | 避免两种默认流语义混用 |
| `hipEvent_t` | 包装可重绑定的 `vx_event_h` | 重记（`hipEventRecord`）必须释放旧 `vx_event_h` 并绑定新位置；未完成查询返回 `hipErrorNotReady` |

**最容易埋雷的异步保活反例**：

```cpp
// host_src 为宿主内存，dev_dst 为设备显存
hipMemcpyAsync(dev_dst, host_src, n, hipMemcpyHostToDevice, s);
hipLaunchKernel(k, ..., dev_dst, ..., s);
free(host_src);          // 危险 1：H2D 异步拷贝未完成就释放宿主缓冲！
hipFree(dev_dst);        // 危险 2：kernel 未完成就释放设备缓冲（SDK 参数快照不会保活 buffer！）
hipStreamSynchronize(s);
```

`hipFree` 与 `hipModuleUnload` 遇到在途任务时，契约只能三选一并写死在 `libhipvortex` 代码里：**① 同步等待在途任务完成后再释放（最稳妥推荐初版）**、② 返回忙错误拒绝、③ 挂入延迟释放队列在事件完成后回收。

## 二、串行模拟器（SimX）上构造有区分力的跨流依赖负例

```cpp
// 流 A：H2D → kernel1（生产）→ hipEventRecord(ready, A)
// 流 B：hipStreamWaitEvent(B, ready) → kernel2（消费）→ D2H
```

**陷阱**：在严格串行的 SimX 上，按先 A 后 B 提交，即使把 `hipStreamWaitEvent` 注释掉，测试也可能假绿！要让负例真正有效，必须采用两种手段之一：
1. 在 `libhipvortex` 的调度单元测试层注入可控乱序/延迟桩（或反序提交），证明**去掉 wait 必读到旧值、加上 wait 必读到新值**；
2. 在底层 `vx_enqueue_launch` 封装处断言传入的 `wait_events` 确含 `ready` 对应的 `vx_event_h`。

## 三、目标安装布局与最终一键编译验收

为了让 [L07.1](01-clang-driver-and-offload.md) 的 `VortexHIPToolChain` 与 `Linux::addOffloadRTLibs` 基于 `D.InstalledDir` 自动寻址，安装前缀 `<prefix>`（默认 `/home/kaikai/vortex-word/install/llvm`）必须按以下目录树组装：

```text
<prefix>/
├── bin/
│   ├── clang++                         # 带 VortexHIPToolChain 的 LLVM 23 Clang
│   ├── ld.lld                          # 设备端 RV64 静态链接器
│   └── llvm-objcopy                    # 供 pack_vxfatbin.py 剥离/导出 .vortex_kargs
├── include/vortex-hip/
│   ├── hip/hip_runtime.h               # 双端入口（examples/include/hip/hip_runtime.h）
│   ├── vortex_hip_device_runtime.h     # 设备内建/坐标/屏障/Warp/数学封装
│   └── vortex_fatbin_format.h          # VXFATBIN + VXKARGS 共享布局
├── lib/
│   ├── libhipvortex.so                 # 原生运行时（INSTALL_RPATH=$ORIGIN）
│   └── libvortex.so                    # 来自 vortex/build64/sw/runtime（与 libhipvortex 同目录）
└── share/vortex/
    ├── link64.ld                       # 来自 vortex/sw/kernel/scripts/link64.ld
    ├── vx_start.S.2.o                  # 来自 vortex/build64/sw/kernel/
    ├── libvortex2.a                    # 来自 vortex/build64/sw/kernel/
    ├── libm_vortex.a                   # L06.4 重编的 SIMT 安全版 libm（初版可暂链 libc64/lib/libm.a）
    ├── libc.a                          # 来自 tools/libc64/lib/libc.a
    ├── libclang_rt.builtins-riscv64.a  # 来自 tools/libcrt64/lib/baremetal/
    ├── vxbin.py                        # 来自 vortex/sw/kernel/scripts/vxbin.py
    └── pack_vxfatbin.py                # 来自 examples/l07/pack_vxfatbin.py
```

安装完成后，按以下步骤执行**空目录独立运行验收**：

```bash
test_dir=$(mktemp -d); mkdir "$test_dir/build" "$test_dir/run"
cp vecadd.hip "$test_dir/build/"; cd "$test_dir/build"

# 两条公开命令均需通过（-mcpu=vortex 与 --offload-arch=vortex 等价）
<prefix>/bin/clang++ -mcpu=vortex vecadd.hip -o vecadd
ldd ./vecadd | rg 'libhipvortex|libvortex'   # 确认 rpath 正确解析到 <prefix>/lib

cp vecadd "$test_dir/run/"; cd "$test_dir/run"
env -u VORTEX_DRIVER -u LD_LIBRARY_PATH timeout 30s ./vecadd
echo "exit=$?"
```

只复制**一个可执行文件**到空目录，且清掉 `VORTEX_DRIVER` 与 `LD_LIBRARY_PATH` 仍打印 `PASS` 退出 `0`，才算证明：**设备镜像真正嵌在 `.hip_fatbin` 里、参数表正确、安装布局 rpath 生效**。

<a id="target-hip-program"></a>

## 四、目标程序 `vecadd.hip`（配套源文件：[`examples/l07/vecadd_e2e.hip`](../../examples/l07/vecadd_e2e.hip)）

37 个元素、8 线程 block，最后一个 warp 为 1 真 3 假混合 lane——单程序同时压测参数序列化、CTA 坐标、SIMT 分歧汇合、镜像嵌入与原生 runtime：

```cpp
#include <hip/hip_runtime.h>
#include <cstdio>

#define HIP_CHECK(call) do {                                           \
  const hipError_t error = (call);                                     \
  if (error != hipSuccess) {                                           \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error)); \
    return 1;                                                          \
  }                                                                    \
} while (false)

__global__ void vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    c[i] = a[i] + b[i];
}

int main() {
  constexpr int n = 37;
  float a[n], b[n], c[n] = {};
  for (int i = 0; i < n; ++i) {
    a[i] = float(i);
    b[i] = float(2 * i);
  }
  float *da = nullptr, *db = nullptr, *dc = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&da), sizeof(a)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&db), sizeof(b)));
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dc), sizeof(c)));
  HIP_CHECK(hipMemcpy(da, a, sizeof(a), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(db, b, sizeof(b), hipMemcpyHostToDevice));
  constexpr int block = 8; // 符合当前基线（maxThreadsPerBlock=16）；正式程序先查设备属性
  vecadd<<<(n + block - 1) / block, block>>>(da, db, dc, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(c, dc, sizeof(c), hipMemcpyDeviceToHost));
  bool ok = true;
  for (int i = 0; i < n; ++i)
    ok = ok && (c[i] == a[i] + b[i]);
  HIP_CHECK(hipFree(da));
  HIP_CHECK(hipFree(db));
  HIP_CHECK(hipFree(dc));
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
```

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 对 H2D 的宿主源指针误调 `hipFree` | 地址空间混用；宿主缓冲用 `free`，设备缓冲用 `hipFree` |
| 仅凭开发目录有 `LD_LIBRARY_PATH` 跑通就宣称可交付 | 脱离环境变量即找不到 `libhipvortex.so` / `libvortex.so` |
| 用串行 SimX 异步耗时宣称“并发提速” | SimX 只能验证依赖关系，不能证明并发性能收益 |

## 这一节的产出

- Stream/Event 依赖与保活验收清单、`vecadd.hip` 空目录独立运行标准流程。

下一章 [L08.1 LLVM/Clang 编译器排错实战：print-changed、opt-bisect、MIR 截断与 llvm-reduce](../08-debugging-and-profiling/01-llvm-ir-mir-debugging.md)学会把失败定位到具体 Pass 与模拟器状态。

---

[上一节 · L07.2](02-native-hip-runtime-core.md) · [本章目录](README.md) · [下一节 · L08.1](../08-debugging-and-profiling/01-llvm-ir-mir-debugging.md)
