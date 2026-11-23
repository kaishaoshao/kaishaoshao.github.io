# 第 8 章 实现 HIP runtime 的基本接口

先把分配、拷贝和默认队列跑通，再用已有设备镜像验证显式模块启动与资源持有。

> 本章提供实现提纲与验收目标。

## 本章目录

- [L05.1 验证最小内存 API](01-memory-api.md)
- [L05.2 验证显式模块启动和资源持有](02-module-launch.md)

## 开始前

已有 L03 的 SDK 镜像与参数约定就可开始。固定 HIP 声明版本，读 SDK buffer、module、kernel、queue 入口。[运行时源码导航](../../tasks.md#源码导航)

## 完成这一章

- **通过条件** 同步分配、带偏移拷贝和释放可用，越界输入返回约定错误。用同一 staging 区提交两次显式启动，两个目标缓冲都得到 42。
- **交付产物** 保存 HIP 头文件版本、API 测试、队列启动与资源回收记录。第 9 章把自动注册和 launch stub 接到这套 runtime。

---

[上一章](../04-simt-vecadd/chapter-07-divergence.md) · [全书目录](../../tutorial.md) · [下一章](chapter-09-offload.md)
