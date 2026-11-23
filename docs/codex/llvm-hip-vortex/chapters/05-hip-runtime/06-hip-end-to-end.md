# L05.6 验收普通 HIP 的端到端执行

用用户最终会写的 HIP 源码完成编译、注册、launch 和结果回读。

> 本节是实验提纲。通过标准用于实现后的验收。

<a id="target-hip-program"></a>

## 目标程序

把下面的普通 HIP 源码保存为 `vecadd.hip`。这是实现 T08 后用于验收的输入。它用 37 个元素和 8 线程的 block，让最后一个 warp 同时有有效元素和尾部 lane。

```cpp
#include <hip/hip_runtime.h>
#include <cstdio>

#define HIP_CHECK(call) do {                                      \
  const hipError_t error = (call);                                \
  if (error != hipSuccess) {                                      \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error)); \
    return 1;                                                    \
  }                                                              \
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
  constexpr int block = 8; // 符合当前配置；正式运行先查询设备限制。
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

`main` 通过 HIP API 分配、传入和读回设备数据。每次 API 调用、launch 和同步都检查错误。资源失败路径还需按照 T06/T08 的生命周期用例验收。

## 从一份 HIP 源码到直接运行

在已安装本项目 Clang、原生 HIP runtime 和 SDK/SimX 的 WSL 环境中，将样例保存为当前目录的 `vecadd.hip`。在空构建目录生成程序，再把该程序单独复制到空运行目录。以下流程验收本次编译和空目录运行。

```bash
(
  set -e
  test_dir=$(mktemp -d)
  mkdir "$test_dir/build" "$test_dir/run"
  cp vecadd.hip "$test_dir/build/"
  cd "$test_dir/build"
  clang++ -mcpu=vortex vecadd.hip -o vecadd
  cp vecadd "$test_dir/run/"
  cd "$test_dir/run"
  env -u VORTEX_DRIVER -u LD_LIBRARY_PATH ./vecadd
)
```

预期打印 `PASS`，退出 0。安装好的 runtime 与 SDK 能由加载器找到，SimX 以默认配置启动。这里清除两个环境变量用来验证默认安装行为，日常使用直接执行 `./vecadd`。

## 测试与通过标准

- **用户入口** 源码包含普通 HIP 的 `main`、`__global__` 与 `<<<>>>`。只复制可执行文件到运行目录，镜像和参数表由 runtime 从程序内部获得。
- **实际执行** 保存 host 注册、SDK 加载内嵌镜像和 enqueue 的回归信号。与编译所得的镜像指纹对照，使用 CPU 参考核对设备写回。N=32、37 在 `-O0/-O2` 下均正确。
- **覆盖边界** 用签名不同的 `store42` 与 vecadd 轮流 launch。核对入口和参数各自对应。再验证超限 block 或损坏的内嵌镜像能通过错误 API 暴露，分别检查提交错误、同步错误和资源释放。
- **记录安装配置** 保存实际 host/device jobs、runtime 库及 SDK 后端来源。手工桥接的运行证据继续归在第 5 章。[证据模板](../../tasks.md#evidence-template)

---

[上一节 · L05.5](05-offload-link.md) · [本章目录](chapter-09-offload.md) · [下一节 · L06.1](../06-porting/01-inventory.md)
