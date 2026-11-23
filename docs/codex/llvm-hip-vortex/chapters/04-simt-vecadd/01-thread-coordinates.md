# L04.1 读取 CTA 坐标并写回索引

从已经能读回 42 的 SDK 启动开始。只换掉设备函数和启动形状，先证明每个线程拿到正确的坐标。

> 这是实现练习。以下源码是 builtin 接通后的目标片段。

## 第一步先做一维写回

1. 保留第 5 章的单指针 wrapper 和 SDK 提交流程。把输出缓冲设为 16 个 `int32_t`，初值全为 `-1`。参数区仍只有一条 RV64 设备地址。
2. 在 SDK 的 `sw/kernel/include/vx_spawn2.h` 和 `VX_types.toml` 核对 CTA 坐标及维度。沿用对应的 RISC-V CSR 读取，先接通 `threadIdx.x`、`blockIdx.x`、`blockDim.x`。[CTA CSR 对照](../../architecture.md#65-csr-与-hip-builtins)
3. 将 kernel 改为下面的索引写回。设置 grid=2、block=8，等待完成后读回全部 16 个值。

```cpp
__global__ void write_indices(int* out) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = static_cast<int>(i);
}
```

| 观察 | 通过条件 |
|---|---|
| 输出缓冲 | 逐项是 `0..15`，全部哨兵被各自的索引替换 |
| 设备 IR 和汇编 | 三项 builtin 读的是各自的 CTA 坐标或维度 |
| 失败定位 | 每个 block 内的第 4～7 个位置仍为 `-1` 时，优先核对是否把 warp 内 lane ID 当成了 `threadIdx.x` |

当前示例每个 warp 有 4 个 lane。用 8 个线程的 block 可以观察第二个 warp，再用两个 block 验证 `blockIdx.x`。

## 再验证二维坐标

使用 grid=(2,3,1)、block=(2,4,1)。先算全局坐标 `x=bx*2+tx`、`y=by*4+ty`，用 `y*4+x` 定位 48 条输出记录。每条记录写回实际 block 坐标、线程坐标和 block 维度。CPU 枚举 4×12 个坐标，逐项比较记录。最后在 IR 或反汇编里核对 X/Y 使用的是各自的 CSR。

交付一维和二维的启动形状、输出对照与汇编。下一节沿用已经核对过的 `i` 加入两组输入地址和一次加法。

---

[上一节 · L03.5](../03-store42/05-rebuild-and-check.md) · [本章目录](README.md) · [下一节 · L04.2](02-vecadd.md)
