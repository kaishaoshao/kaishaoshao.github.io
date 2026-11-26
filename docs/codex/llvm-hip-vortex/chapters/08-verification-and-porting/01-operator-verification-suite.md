# L08.1 八级能力阶梯压测套件：用真实算子抓编译器 Bug

从编译器开发者的视角看，算子不是目的，而是**探针**——每一个算子都专门用来把前面 1～7 章的某一类编译器 Bug 逼出来。下表把所有真实算子浓缩为 6 组精准探针（全部遵守本书基线：4 lane/warp、`maxThreadsPerBlock = 16`）：

## 一、六组编译器压测探针总表

| 级 | 探针算子 | 专门抓哪类编译器 Bug | 必须覆盖的边界输入 |
|---|---|---|---|
| 2 | **坐标枚举 + `vecadd`** | `0xCC0`/`0xCD3` 混用、x/y 用反、32B 多参数 ABI 偏移错 | `block=8`（跨 2 warp）、二维 `block=(2,4)`、换输入重跑 |
| 3 | **五控制流套件**（单臂 `if`、`if/else`、多早退、双层共享 IPDOM、带非内联 `__device__` 调用） | `StructurizeCFG`、共享 IPDOM `vx_join` 逆序、`PseudoVXSplitBeq` `PC+4`、`emitSelectPseudo` 浮点分支、`-O0` helper 漏转换 | `N=32/36/37/40`（37 为 1 真 3 假混合 lane），尾部预设哨兵 `-1234` |
| 4 | **两级树形 `reduction`**（`BLOCK=16`） | `addrspace(3)` LMEM 降低、`vx_bar (0xCD0, 0xCD2)` 三层语义（汇合/可见性/O2 防重排）、多 CTA 同 core 隔离 | `n = 16 / 17 / 31 / 250 / 256 / 1000 / 1024`（同时覆盖 2 的幂与非 2 的幂） |
| 5 | **分块 `tiled SGEMM`**（`T=4`，16 线程/block） | LMEM 静态容量与对齐、循环内双 `__syncthreads()`、边缘 tile 补 0 不提前 `return`、寄存器压力与 per-hart 栈溢出 | `M/N/K` 取 4 的倍数（16）、非倍数（13/17）、小于单 tile（3），浮点按容差比对 |
| 6 | **A-enabled `histogram` + 两级 `scan` + 块级工作队列** | A 扩展 `amoadd.w` 原子性与 `release`/`acquire` 内存序、Hillis–Steele 双屏障、uniform 循环退出防分歧屏障死锁 | `histogram` 4096 同 bin × 100 轮（+ 非原子版本必失败负例）；`scan` 16/256/1000/1024；工作队列连续两次 launch 验重置 |
| 7 | **两 kernel 异步流水线 + `vecadd` 单文件交付** | Driver `-mcpu=vortex`/`--offload-arch=vortex` 路由、`.hip_fatbin` 嵌入、`libhipvortex` 队列/事件/保活 | 空目录清除 `VORTEX_DRIVER` / `LD_LIBRARY_PATH` 独立运行 |

## 二、三段最易写错的探针骨架（避坑标注）

### 1. 跨 warp 块内归约（`BLOCK=16`，4 个 warp）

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

### 2. 适配 16 线程/block 的分块 SGEMM（`T=4`，绝不能照抄教材 `T=16`）

```cpp
#define T 4
__global__ void sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[T][T], Bs[T][T]; // 128B LMEM，4×4=16 线程正好满配
  int row = blockIdx.y * T + threadIdx.y, col = blockIdx.x * T + threadIdx.x;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[threadIdx.y][threadIdx.x] = (row < M && k0 + threadIdx.x < K) ? A[row * K + k0 + threadIdx.x] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && col < N) ? B[(k0 + threadIdx.y) * N + col] : 0.f;
    __syncthreads();              // 屏障 1：tile 装完
    for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();              // 屏障 2：用完再覆盖（删掉在 K>T 时必错）
  }
  if (row < M && col < N) C[row * N + col] = acc;
}
```

### 3. 无数据竞争、不硬编码 32-lane 的动态工作队列（需 A-enabled 配置）

```cpp
__global__ void worker_block_queue(const Task* tasks, int count, int* g_counter, int* out) {
  __shared__ int base;
  while (true) {
    if (threadIdx.x == 0) base = atomicAdd(g_counter, blockDim.x); // 整 block 领一批
    __syncthreads();
    if (base >= count) break;     // uniform 退出条件，防止后续 __syncthreads() 分歧死锁！
    int ticket = base + threadIdx.x; // 每线程处理互不重叠的独立任务
    if (ticket < count) out[ticket] = process(tasks[ticket]);
    __syncthreads();
  }
}
```

## 常见反例

| 反例 | 为什么抓不到编译器 Bug |
|---|---|
| `vecadd` 只测 `N=32` 整块 | 所有 warp 全真，完全绕过 `vx_split`/`vx_join` |
| `histogram` 不先让非原子 `bins[x]++` 失败 | 竞争强度不够，无法证明测试有区分力 |
| 删掉 `reduction` 或 `sgemm` 的第二个屏障也不做负例 | 无法确认屏障确实生效而非流水线巧合 |

## 这一节的产出

- 一套可一键执行的六组探针回归脚本（覆盖 O0/O2、整块与非整块、正例与负例）。

---

[上一节 · L07.3](../07-driver-and-runtime/03-streams-events-and-lifetime.md) · [本章目录](README.md) · [下一节 · L08.2](02-metrics-evidence-and-regression.md)
