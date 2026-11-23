# L04.1 读取 CTA 坐标并写回索引

沿用已读回 42 的 SDK 启动方式和单指针参数布局。先验证一维输出索引覆盖，再用独立参考检查每个线程的坐标。

> 这是实现练习。以下源码是 builtin 接通后的目标片段。

## 第一步先做一维写回

1. 保留第 5 章的单指针 wrapper 和 SDK 提交流程。把输出缓冲设为 16 个 `int32_t`，初值全为 `-1`。参数区仍只有一条 RV64 设备地址。
2. 在 SDK 的 `sw/kernel/include/vx_spawn2.h` 和 `VX_types.toml` 核对 CTA 坐标及维度。沿用对应的 RISC-V CSR 读取，先接通 `threadIdx.x`、`blockIdx.x`、`blockDim.x`。[CTA CSR 对照](../../architecture.md#65-csr-与-hip-builtins)
3. 将 kernel 改为下面的索引写回。若将函数从 `store42` 改名为 `write_indices`，用 `llvm-nm` 核对新对象中的实际符号，并更新第 5 章 wrapper 调用的设备函数。保留 wrapper 的单指针 ABI、入口导出和 host 提交流程。设置 grid=2、block=8，等待完成后读回全部 16 个值。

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

当前示例每个 warp 有 4 个 lane。用 8 个线程的 block 可以观察第二个 warp，再用两个 block 验证输出的 block 范围。由于 `out[i] = i` 用同一个待测索引选择写入地址和值，该用例能发现漏写、重复写造成的空槽，却无法识别仍覆盖全部槽位的坐标置换。逐线程坐标用下一个独立参考用例确认。

## 再验证二维坐标

使用 grid=(2,3,1)、block=(2,4,1)，为 48 条记录分配并初始化输出缓冲。测试专用的参考读取用 SDK 已核对的 CTA CSR 来算全局坐标 `ref_x=ref_bx*2+ref_tx` 和 `ref_y=ref_by*4+ref_ty`。用 `ref_y*4+ref_x` 选槽，再将待测 HIP builtin 得到的 block 坐标、线程坐标和 block 维度写入记录。测试槽位由参考路径确定，CPU 枚举 4×12 个坐标逐项比较。最后在 IR 或反汇编里核对 X/Y 使用的是各自的 CSR。

交付一维和二维的启动形状、输出对照与汇编。下一节沿用已经核对过的 `i` 加入两组输入地址和一次加法。

---

[上一节 · L03.5](../03-store42/05-rebuild-and-check.md) · [本章目录](README.md) · [下一节 · L04.2](02-vecadd.md)
