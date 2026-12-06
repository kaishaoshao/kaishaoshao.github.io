# L01.3 Device 侧 IR、双端头文件与信息缺口

看完了 host 侧的自动注册与 stub 机制，现在切回 **device 侧**。这一节解决三个问题：① 生成并读懂设备侧 RV64 IR；② 明确设备 IR 里“丢掉了什么信息”导致下游无法自动包装 kernel；③ 设计一套同时能被 x86_64 host 与 RV64 device 解析的双端 `<hip/hip_runtime.h>` 头文件边界。

## 一、生成设备 IR 与目标三件套自洽

```bash
"$HIP_TUTORIAL_CLANG" -cc1 -triple riscv64-unknown-elf \
  -target-cpu generic-rv64 \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-abi lp64d -x hip -fcuda-is-device \
  -emit-llvm -O0 -o device.ll "$VORTEX_DOCS_ROOT/examples/l01/attributes.hip"

rg 'target |define |store i32 42|attributes #' device.ll
```

三个选项的陷阱：
- `-fcuda-is-device`：进入设备上下文，去掉则会生成 host stub IR；
- `-target-abi lp64d` 必须配 `-target-feature +d`：否则 ABI 约定用浮点寄存器传 double、目标却没有 D 扩展；
- `-cc1` 绕过 Driver，不自动根据 `-target-cpu` 展开默认 feature。如果只传 `-target-cpu vortex` 而不传 `-target-feature`，IR 里只会看到 `+64bit,+i`。

## 二、IR 里有什么、缺什么

在 `device.ll` 中能看到：
- `target triple = "riscv64-unknown-unknown-elf"` 与 RV64 `target datalayout`；
- `plain_host` 在设备侧**没有被发射成定义**（只存在于 host 侧）；
- `twice` 和 `store42` 都被编成了普通 LLVM 函数，函数体只有普通标量指令（`mul`、`store i32 42`），且 `-O0` 下带 `optnone`。

**核心信息缺口**：在原始上游 Clang 中，`store42`（`__global__`）和 `twice`（`__device__`）落到设备 IR 后已经**无法区分谁是 kernel 入口**：

| 候选标识 | 为什么不能当唯一判据 |
|---|---|
| 函数名匹配 | C++ 重载会修饰成 `_Z7store42Pi`，无法按字符串硬猜 |
| `uniform-work-group-size` | 实测中 kernel 与 `__device__` helper 都可能带它 |
| `convergent` | 同步原语和所有设备函数都可能带 |
| `<<<>>>` 启动点 | 只存在于 host 侧 AST，设备 IR 根本看不见 |

因此必须在 Clang CodeGen（[L02.1](../02-riscv-target-and-mc/01-cpu-feature-and-kernel-attr.md)）发射一个**专属、受 `xvortex` 门控且伴随 `noinline` 的逻辑属性 `vortex-hip-kernel`**，作为后续 `RISCVVortexKEntryPass`、`RISCVVortexDivergencePass`、`RISCVVortexLowerSharedMemPass` 的统一识别契约。

> **2026-11-23 实测记录**：当前 `dev/vortex` 分支已给 `store42` 打上了 `vortex-hip-kernel`，但用 `generic-rv64` 也会被打上（门控过宽）；第 2 章 `L02.1` 给出了基于 `CGM.getTarget().hasFeature("xvortex")` 的精确修复代码。

## 三、双端头文件 `<hip/hip_runtime.h>` 与设备数学库设计

真实 HIP 程序写的是 `#include <hip/hip_runtime.h>`，而这份头文件会被 Clang 解析**两次**。这里藏着一个**极其关键且实测验证过的 Clang HIP 规则**：
- **在 Host 侧编译（`--cuda-host-only`）时，Clang 依然会对 `__global__` 和 `__device__` 函数体做完整的 C++ 语法和语义类型检查！**
- 因此，`threadIdx`/`blockIdx`/`blockDim`/`gridDim`、`warpSize`、`__syncthreads()`、`atomicAdd()`、`__ballot()` 等**声明必须同时在 Host 和 Device 两次解析中可见**；**只有底层 RV64 内建函数调用体（`__builtin_riscv_vortex_*`）才用 `#ifdef __HIP_DEVICE_COMPILE__` 隔离**！
- **禁止使用 MSVC 的 `__declspec(property(...))`**：在裸机 `riscv64-unknown-elf` 上 Clang 默认不开 `-fdeclspec`，应直接用标准 C++17 零开销子对象代理（`struct __tid_x { __device__ operator uint32_t() const; } x;`），不依赖任何微软扩展。

```cpp
// examples/include/hip/hip_runtime.h & vortex_hip_device_runtime.h（已通过 Clang 23 双端 -Werror 实测）
#if defined(__HIP__) || defined(__CUDA__)
namespace __vx_detail {
struct __tid_x {
  __device__ __attribute__((always_inline)) operator uint32_t() const {
    return static_cast<uint32_t>(__builtin_riscv_vortex_cta_tid_x());
  }
};
struct __tid_proxy { __tid_x x; /* y, z 同理 */ };
}
inline constexpr __vx_detail::__tid_proxy threadIdx{};
#endif
// 同时暴露 hipError_t、hipMalloc/hipMemcpy/hipFree、hipStream/Event、
// 以及供 CGCUDANV.cpp 调用的 hipConfigureCall / __hipPushCallConfiguration / hipLaunchKernel
```

**设备侧数学库（`sinf`/`sqrtf`/`fabsf`）与 `compiler-rt` 边界**（完整实现详见 [L06.4](../06-memory-and-sync/04-warp-primitives-and-math.md)）：
- 基础浮点加减乘除与 `sqrtf`（开启 F/D 标准 `fsqrt.s`/`fsqrt.d`）由 LLVM `RISCV` 后端直接生成硬件指令；
- 64 位整数除法/浮点软实现与超越函数（`sinf`/`expf`）复用工具链里的裸机 `libm`（`$TOOLS/libc64/lib/libm.a`）和 `libclang_rt.builtins-riscv64.a`；
- **必须向设备侧传递 `-mllvm -disable-loop-idiom-all`**（核对本机 `vortex/tests/hip/common.mk` 第 45 行）：否则 `-O2`/`-O3` 下的 `LoopIdiomRecognize` 会把简单的归零/拷贝循环改写成 `call @memset` / `call @memcpy`，在未链接 `libc` 或独立 ELF 场景下直接报未定义符号！
- 在双端头文件中必须避免让设备侧 `#include <iostream>` 或宿主 `<cstdio>` 的 `printf` 实现，设备侧 `printf` 明确划入范围外并在编译期拒绝。

完整可直接 `#include` 的双端参考头文件模板已落地在本仓库：
- 公共双端入口：[`examples/include/hip/hip_runtime.h`](../../examples/include/hip/hip_runtime.h)
- 设备侧内置坐标 / 同步 / Warp / 数学封装：[`examples/include/vortex_hip_device_runtime.h`](../../examples/include/vortex_hip_device_runtime.h)

### Host IR vs Device IR 关键对照清单

同一份 `attributes.hip` 经两次编译后，务必核对下表 5 项差异，确认双前端隔离干净：

| 观察项 | Host IR（x86_64） | Device IR（riscv64-unknown-elf） |
|---|---|---|
| `plain_host()` | 正常定义 | **不存在**（被 Clang 剔除） |
| `twice()` (`__device__`) | **不存在** | 正常定义（普通内部/外部函数，**无** `vortex-hip-kernel`） |
| `store42()` (`__global__`) | 变成发射 `__hipPushCallConfiguration` + `hipLaunchKernel` 的 **stub** | 真正的核函数实现体（L02.1 起带 `noinline "vortex-hip-kernel"`） |
| `__shared__ int s[16]` | 宿主侧无真实分配 | 落在 `addrspace(3)` 全局符号（L06.1 降至 `VX_CSR_CTA_LMEM_ADDR`） |
| `.hip_fatbin` 与 `FatbinWrapper` | 仅宿主侧生成并挂进 `llvm.global_ctors` | 设备侧无 |

## 四、把 HIP 语法真正落到设备侧：freestanding 配方

前三节证明了"设备 IR 能生成"，但那份输入没有任何 `#include`。真实的 `.hip` 会 `#include <hip/hip_runtime.h>`，而它又依赖 `<cstddef>` / `<cstdint>` —— 设备 target 是 `riscv64-unknown-elf`（裸机），没有宿主 libstdc++，于是直接编译会停在缺头：

```text
hip_runtime.h:5:10: fatal error: 'cstddef' file not found
```

**这不是语法不支持，而是设备侧缺一个最小 sysroot。** 三层支持矩阵（本机实测）：

| 层 | 命令形态 | 今天 | 依赖 |
|---|---|---|---|
| host 侧前端 | `clang++ -x hip --offload-host-only -fsyntax-only -I examples/include` | ✅ exit 0 | 无 |
| 设备侧（freestanding 源） | `clang -cc1 … -fcuda-is-device` | ✅ exit 0 | 本节的 shim |
| 真实整程序 | `clang++ -mcpu=vortex x.hip` | ❌ | 第 7 章的 Driver 与设备 sysroot |

### 最小 shim：两个头，二十行

仓库里已经放了 [`examples/include/vortex-device-cxx/`](../../examples/include/vortex-device-cxx/)：`cstddef` 与 `cstdint` 只用编译器内建宏（`__SIZE_TYPE__`、`__UINT32_TYPE__` …）定义 `size_t` / `ptrdiff_t` / 定宽整数，不依赖任何宿主头。**只给设备侧 `-isystem`，宿主侧不要用。**

### 可复制的设备侧编译命令

```bash
B=/home/kaikai/vortex-word/build/llvm/bin/clang
D=/home/kaikai/private/kaishaoshao.github.io/docs/codex/llvm-hip-vortex

$B -cc1 -triple riscv64-unknown-elf -target-cpu vortex \
  -target-feature +m -target-feature +f -target-feature +d \
  -target-feature +zicsr -target-feature +zifencei \
  -target-feature +zicond -target-feature +xvortex \
  -target-abi lp64d -x hip -fcuda-is-device -emit-llvm -O2 \
  -isystem "$D/examples/include/vortex-device-cxx" \
  -I "$D/examples/include" \
  "$D/examples/l01/device_syntax_probe.hip" -o /tmp/probe.ll
rg 'vortex-hip-kernel' /tmp/probe.ll   # 必须至少有 1 条
```

### 这个探针覆盖了什么

[`examples/l01/device_syntax_probe.hip`](../../examples/l01/device_syntax_probe.hip) 是设备侧语法与内建的合集，覆盖：

| 语法 / 内建 | 探针里的用法 |
|---|---|
| `__global__` / `__device__` | kernel 与 device helper |
| `threadIdx` / `blockIdx` / `blockDim` | `i = blockIdx.x * blockDim.x + threadIdx.x` |
| `__shared__` | `__shared__ float tile[16]` |
| `__syncthreads()` | 共享写入后同步 |
| 设备数学 | `fabsf` / `sqrtf` |
| Warp 投票 | `__any(i < n)` |
| 原子 | `atomicAdd(&hits[i], 1)`（设备头只保证 32 位整数） |
| 分歧控制流 | `if (i < n && any_valid)` |

本机实测：`-O0` 与 `-O2` 均 **exit 0**，IR 含 1 条 `vortex-hip-kernel`；编译期会打一条 "large atomic" 警告（`__atomic_fetch_add` 生成），属正常提示，不是错误。

### 三条边界，别过度解读

1. 这只证明**设备侧语法与内建可编**，不等于可执行：SIMT 转换、镜像、启动仍分别归第 4～7 章。
2. **一键编译完整 `.hip` 程序**仍需第 7 章的 Driver 做 host/device 拆分。但 `examples/l09/` 的八个探针已按标准做法把宿主头、`HIP_CHECK` 与 `main` 放进 `#ifndef __HIP_DEVICE_COMPILE__` 守卫；本机实测它们 **host 与 device 双侧都编译通过**（device 侧用上面的命令）。
3. `__shared__` 目前**不落 `addrspace(3)`**（第 6 章 L06.1 的地址空间映射尚未实现）：语法接受，语义还没接上。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 把宿主 libstdc++ 路径塞进设备侧 `-internal-isystem` | x86 头会拉进 `gnu/stubs-32.h`，在 RV64 上必然失败 |
| 用 `#define` 伪造设备内建或 `__HIP_DEVICE_COMPILE__` | 把“缺 sysroot”伪装成“已支持”，错误推迟到执行期 |
| 看到 `store42` 的设备 IR 里没有 `vx_*` 指令就认为前端没识别 HIP | `store42` 没有坐标与分歧，本来就是纯标量 IR |
| 忘记用 `#ifdef __HIP_DEVICE_COMPILE__` 隔离设备内建函数 | host 侧（x86_64）解析到 `__builtin_riscv_vortex_*` 直接编译报错 |
| 用 `uniform-work-group-size` 代替专属 kernel 标记 | helper 也可能带该属性，导致下游给普通函数生成多余 wrapper |

## 这一节的产出
- 设备侧可编的语法探针与最小 shim（`examples/l01/device_syntax_probe.hip`、`examples/include/vortex-device-cxx/`），以及 `-O0/-O2` 的实测退出码。
- `device.ll` 关键行摘录与“缺的是逻辑 kernel 标记，不是 GPU 指令”的书面结论。
- 双端 `<hip/hip_runtime.h>` 的职责拆分蓝图（供第 4、6、7 章逐步填充）。

---

[上一节 · L01.2](02-host-fatbin-and-stub.md) · [本章目录](README.md) · [下一节 · L02.1](../02-riscv-target-and-mc/01-cpu-feature-and-kernel-attr.md)
