# L09.1 全阶梯算子压测套件：七组编译器 Bug 探针源码与正负例验收

从编译器开发者的视角看，算子不是目的，而是**探针**——每一个算子都专门用来把前面 1～8 章的某一类编译器 Bug 逼出来。所有完整 `.hip` 源文件与统一驱动脚本已落地在 [`examples/l09/`](../../examples/l09/)（全部严格遵守本书基线：4 lane/warp、`maxThreadsPerBlock = 16`）。

## 一、七组编译器压测探针总表

| 级 | 探针算子与源码 | 专门抓哪类编译器 Bug | 必须覆盖的边界输入与正负例 |
|---|---|---|---|
| 2 | **坐标枚举 + `vecadd`** ([`vecadd.hip`](../../examples/l09/vecadd.hip)) | `0xCC0`/`0xCD3` 混用、x/y 用反、32B 多参数 ABI 偏移错 | `block=8`（跨 2 warp）、二维 `block=(2,4)`、换输入重跑 |
| 3 | **五控制流套件** ([`control_flow_suite.hip`](../../examples/l09/control_flow_suite.hip)) | `StructurizeCFG`、共享 IPDOM `vx_join` 逆序、`PseudoVXSplitBeq` / Bundle `PC+4`、`emitSelectPseudo` 浮点分支、`-O0` 非内联 `__device__` helper | `N=32/36/37/40`（37 为 1 真 3 假混合 lane），尾部预设哨兵 `-1234` |
| 4 | **两级树形 `reduction`** ([`reduction.hip`](../../examples/l09/reduction.hip)) | `addrspace(3)` LMEM 降低、`vx_bar (0xCD0, 0xCD2)` 三层语义（汇合/可见性/O2 防重排）、多 CTA 同 core 隔离 | `n = 16 / 17 / 31 / 250 / 256 / 1000 / 1024` + **删掉第二个屏障的负例** |
| 5 | **分块 `tiled SGEMM`** ([`tiled_sgemm.hip`](../../examples/l09/tiled_sgemm.hip)) | LMEM 静态容量与 `+1` 防 bank 冲突对齐、循环内双 `__syncthreads()`、边缘 tile 补 0 不提前 `return`、寄存器压力与 per-hart 栈溢出 | `M/N/K` 取 4 的倍数（16）、非倍数（13/17）、小于单 tile（3），浮点按容差 `1e-4` 比对 |
| 6a | **A-enabled `histogram` + 两级 `scan` + 工作队列** ([`histogram.hip`](../../examples/l09/histogram.hip), [`scan.hip`](../../examples/l09/scan.hip)) | A 扩展 `amoadd.w` 原子性与 `release`/`acquire` 内存序、Hillis–Steele 双屏障、uniform 循环退出防分歧屏障死锁 | `histogram` 4096 同 bin × 100 轮 + **非原子必败负例**；`scan` 16/256/1000/1024 |
| 6b | **Warp Vote/Shfl + 设备数学探针** ([`warp_and_math.hip`](../../examples/l09/warp_and_math.hip)) | `VX_VOTE_*`（`pred != 0` 归一化）、`VX_SHFL_DOWN`（4-lane 规约）、`fsqrt.s`（`-fno-math-errno`）、裸机 `libm` 链接与 `-disable-loop-idiom-all` | 含 `pred=2` 非 0/1 投票、4-lane shuffle 求和、`sqrtf`+`expf` 精度与 CPU 对拍 |
| 7 | **两 kernel 异步流水线 + `vecadd` 单文件交付** ([`async_pipeline.hip`](../../examples/l09/async_pipeline.hip)) | Driver `-mcpu=vortex`/`--offload-arch=vortex` 路由、`.hip_fatbin` 嵌入、`libhipvortex` 队列/事件/保活 | 空目录清除 `VORTEX_DRIVER` / `LD_LIBRARY_PATH` 独立运行 + 去掉 `hipStreamWaitEvent` 负例 |

## 二、四段最易写错的探针骨架（避坑标注）

### 1. 五控制流套件核心（把 L04 + L05 所有边界一次压爆）

```cpp
// 完整源码见 examples/l09/control_flow_suite.hip
__device__ __attribute__((noinline)) float branchy_helper(float x, int idx) {
  if (idx & 1) return x * 2.0f + 1.0f; // 测 -O0 非内联 __device__ 内部分歧
  return x - 0.5f;
}

__global__ void control_flow_probe(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;                  // 早退 1：共享 %UnifiedReturnBlock
  float v = in[i];
  if (v < 0.0f) {                      // 外层分歧
    if ((i % 3) == 0) {                // 内层分歧 -> 与外层共享汇合点，压测 LIFO vx_join！
      out[i] = branchy_helper(-v, i);
      return;                          // 早退 2
    }
    v = -v * 0.5f;
  } else {
    // 纯浮点 select：压测 L05.3 的 bitcast + Zicond，绝不能退化成无保护 beq！
    v = (v > 10.0f) ? (v * 0.25f) : (v + 3.0f);
  }
  out[i] = v;
}
```

### 2. 跨 warp 块内归约（`BLOCK=16`，4 个 warp + 尾部哨兵）

```cpp
#define BLOCK 16
__global__ void reduce(const int* in, int* out, int n) {
  __shared__ int buf[BLOCK];
  int t = threadIdx.x, i = blockIdx.x * BLOCK + t;
  buf[t] = (i < n) ? in[i] : 0;   // 越界必须补 0，不能跳过，否则残留脏 LMEM
  __syncthreads();
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (t < stride) buf[t] += buf[t + stride]; // stride<4 时压测混合 lane 分歧
    __syncthreads();              // 必须位于 if 之外！
  }
  if (t == 0) out[blockIdx.x] = buf[0];
}
```

### 3. 适配 16 线程/block 的分块 SGEMM（`T=4`，带 `+1` LMEM 防 bank 冲突）

```cpp
#define T 4
__global__ void sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[T][T + 1], Bs[T][T + 1]; // +1 padding 消除列访存 bank 冲突
  int row = blockIdx.y * T + threadIdx.y, col = blockIdx.x * T + threadIdx.x;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[threadIdx.y][threadIdx.x] = (row < M && k0 + threadIdx.x < K) ? A[row * K + k0 + threadIdx.x] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && col < N) ? B[(k0 + threadIdx.y) * N + col] : 0.f;
    __syncthreads();              // 屏障 1：tile 装完
    #pragma unroll
    for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();              // 屏障 2：用完再覆盖（删掉在 K>T 时必错）
  }
  if (row < M && col < N) C[row * N + col] = acc;
}
```

### 4. 无数据竞争、不硬编码 32-lane 的动态工作队列（需 A-enabled 配置）

```cpp
__global__ void worker_block_queue(const int* tasks, int count, int* g_counter, int* out) {
  __shared__ int base;
  while (true) {
    if (threadIdx.x == 0) base = atomicAdd(g_counter, blockDim.x); // 整 block 领一批
    __syncthreads();
    if (base >= count) break;     // uniform 退出条件，防止后续 __syncthreads() 分歧死锁！
    int ticket = base + threadIdx.x;
    if (ticket < count) out[ticket] = tasks[ticket] * 3 + 1;
    __syncthreads();
  }
}
```

## 三、双端可编：探针的 `__HIP_DEVICE_COMPILE__` 约定

每个探针都是**整程序**（含 `main`、`<vector>`、`<cstdio>`）。要让同一份源同时满足 host 与 device 两次编译，宿主部分必须显式隔开：

| 位置 | 处理 |
|---|---|
| 宿主头（`<cmath>`/`<cstdio>`/`<vector>`） | `#ifndef __HIP_DEVICE_COMPILE__ … #endif` |
| `HIP_CHECK` 宏（含 `fprintf`、`return 1`） | 同上，单独包一段 |
| 参考实现与 `int main()` | 同上，从最后一个 kernel 之后包到文件尾 |
| `__global__` kernel 与 device helper | **不加守卫**，设备侧必须看到它们 |

本机实测（`clang -cc1 -triple riscv64-unknown-elf -target-cpu vortex -fcuda-is-device` + [`examples/include/vortex-device-cxx`](../../examples/include/vortex-device-cxx/)）：八个探针 **host 与 device 均 exit 0**。再强一级的对象级证据（以 `vecadd.hip` 为例）：host 侧产出 x86-64 对象，符号里有 `__device_stub__vecadd_1d`；device 侧产出 **RISC-V 对象**，符号为 `_Z9vecadd_1dPKfS0_Pfi` 与 `_Z9coords_2dPiii`。Driver 未接通时用 `python3 run_suite.py --mode compile --allow-missing-driver` 会输出 SKIP 而不是 FAIL。

## 四、正负例成对验证纪律

每组算子必须同时定义**正例（必过）**和**破坏性负例（必败）**，用 [`examples/l09/run_suite.py`](../../examples/l09/run_suite.py) 统一驱动：

| 算子 | 破坏性负例构造方式 | 为什么必须先验证负例会失败 |
|---|---|---|
| `control_flow_probe` | 把尾部哨兵 `-1234` 断言改为 `-1235` 或关掉 `VerifySIMTPass` | 确认越界写检测与 SIMT 校验器真的在起作用 |
| `reduction` / `sgemm` | 用 `-DNO_SECOND_BARRIER` 删掉循环末尾的第二个 `__syncthreads()` | 证明不是因为单 warp 顺序执行而“碰巧通过” |
| `histogram` | 用 `-DNON_ATOMIC` 把 `atomicAdd` 换成普通 `bins[b]++` | 证明 4096 竞争下普通加法必丢计数，从而证明硬件 AMO 真正生效 |
| `warp_and_math` | 对 `__any(2)` 去掉 `pred != 0` 归一化 | 验证确实能抓出 `rs1 & 1` 截断 Bug |

## 常见反例

| 反例 | 为什么抓不到编译器 Bug |
|---|---|
| `vecadd` 只测 `N=32` 整块 | 所有 warp 全真，完全绕过 `vx_split`/`vx_join` |
| `histogram` 不先让非原子 `bins[x]++` 失败 | 竞争强度不够，无法证明测试有区分力 |
| 删掉 `reduction` 或 `sgemm` 的第二个屏障也不做负例 | 无法确认屏障确实生效而非流水线巧合 |
| 忘记给输出缓冲多分配 16 个尾部哨兵槽 | 越界写 1～3 个元素根本看不出来 |

## 这一节的产出

- 一套可一键执行的七组探针源码与统一回归驱动 [`examples/l09/run_suite.py`](../../examples/l09/run_suite.py)（覆盖 O0/O2、整块与非整块、正例与负例）。

---

[上一节 · L08.3](../08-debugging-and-profiling/03-perf-profiling-and-opt.md) · [本章目录](README.md) · [下一节 · L09.2](02-metrics-evidence-and-regression.md)
