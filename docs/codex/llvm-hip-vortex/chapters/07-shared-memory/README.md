# 第 11 章 共享内存与块内同步

为需要块内协作的程序支持 `__shared__` 和 `__syncthreads()`，用跨 warp reduction 和分块矩阵乘验收。

> 本章提供实现提纲与验收目标。

## 本章目录

- [11.1 为每个 block 布置共享内存](01-local-memory-layout.md)
- [11.2 从 BAR 指令接到块内屏障](02-block-barrier.md)
- [11.3 用 reduction 和 tiled SGEMM 验收](03-cooperative-kernels.md)

## 开始前

先核对目标配置的 LMEM、warp/block 容量和屏障语义。已有 native ABI 可做设备侧实验，普通 HIP 源码执行沿用第 9 章的编译链。[T09 工程任务](../../tasks.md#阶段-t09shared-memory-与-block-同步)

## 完成这一章

- **通过条件** 两个 block 的共享内存互相隔离，块内互读通过同步验证。跨 warp reduction 和 tiled SGEMM 与 CPU 对照正确，越过共享内存容量的启动有诊断。
- **交付产物** 保存静态和动态 shared 的地址与容量约定、BAR 语义、优化前后与实际执行的结果。

---

[上一章](../06-porting/README.md) · [全书目录](../../tutorial.md) · [下一章](../08-atomics-and-async/README.md)
