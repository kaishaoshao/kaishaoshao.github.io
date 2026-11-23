# 第 9 章 自动编译并启动普通 HIP

用 `clang++ -mcpu=vortex` 将一份普通 HIP 源码编译成可直接运行的程序。编译器生成设备 wrapper 和 host stub，并嵌入本次设备镜像。

> 本章提供实现提纲与验收目标。

## 本章目录

- [L05.3 自动生成 wrapper 与参数描述](03-generate-wrapper.md)
- [L05.4 接通 host stub、配置和注册](04-host-stub.md)
- [L05.5 衔接设备链接、嵌入与 host 链接](05-offload-link.md)
- [L05.6 验收普通 HIP 的端到端执行](06-hip-end-to-end.md)

## 开始前

以第 8 章的 runtime 与 L03 参数契约验证接口，最后用第 7 章的带边界 vecadd 验收执行。对照源码、编译任务和嵌入镜像。[目标 HIP 示例](06-hip-end-to-end.md#target-hip-program)

## 完成这一章

- **通过条件** `-###` 显示 x86_64 host 和 RV64 Vortex device。把生成的 host 可执行文件单独复制到空目录，安装好的 runtime 从中取得镜像，在 SimX 启动并读回正确结果。
- **交付产物** 保存发布命令、内嵌镜像指纹、向量加法的 CPU 对照结果，以及双 kernel、错误路径、`-O0/-O2` 的记录。第 10 章用相同工具链编译实际程序。[最终验收](06-hip-end-to-end.md)

---

[上一章](README.md) · [全书目录](../../tutorial.md) · [下一章](../06-porting/README.md)
