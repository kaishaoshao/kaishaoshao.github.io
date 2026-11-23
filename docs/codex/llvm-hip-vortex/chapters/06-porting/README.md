# 第 10 章 移植一个已有 HIP 程序

用 Vortex SDK 的 HIP vecadd 找出实际缺口，补上所需接口并保留原程序的 CPU 对照。[固定版本的 vecadd](https://github.com/vortexgpgpu/vortex/blob/26d2bc4b5409a35a111e8316ac3a87d07b15fc80/tests/hip/vecadd/main.cpp)

> 本章提供实现提纲与验收目标。

## 本章目录

- [L06.1 盘点已有源码依赖](01-inventory.md)
- [L06.2 尝试用原生链路编译](02-first-build.md)
- [L06.3 给一个真实缺口补测试和实现](03-close-a-gap.md)
- [L06.4 对照 CPU 运行原程序](04-cpu-reference.md)
- [L06.5 从干净产物复现并交付](05-reproduce.md)

## 开始前

已有 L05 自动编译和 SimX 正确性证据，并能看到实际 host/device jobs。将参考样例和你自己的构建产物放到不同目录，便于比对。

## 完成这一章

- **通过条件** 用新入口构建固定版本的 SDK vecadd。原有 CPU 校验通过。遇到编译或执行缺口时，先用最小反例复现，再回归原程序。
- **交付产物** 保存原程序 commit、编译与运行说明、最小修复及两次干净运行的报告。做到这里即可验收移植主线。第 11、12 章按程序需求选读。

---

[上一章](../05-hip-runtime/chapter-09-offload.md) · [全书目录](../../tutorial.md) · [下一章](../07-shared-memory/README.md)
