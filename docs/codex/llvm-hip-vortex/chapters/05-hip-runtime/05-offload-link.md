# L05.5 衔接设备链接、嵌入与 host 链接

让驱动从一份 HIP 输入安排目标不同的编译任务，并把本次生成的设备镜像嵌入 host 程序。

> 本节是实验提纲。通过标准用于实现后的验收。

## 从 driver 选项追到产物

先在 LLVM 的 `clang/lib/Driver/Driver.cpp` 追 `BuildOffloadingActions` 和 `getOffloadArchs`，对照当前 HIP toolchain 的选择与设备 action。当前二进制会把 `vortex` 交给 AMDGPU 设备识别，因此先让 HIP driver 为 `.hip` 加 `-mcpu=vortex` 的输入选择 Vortex device toolchain。再按 T07.5、T08.5 逐步接通后续产物。[LLVM 源码导航](../../tasks.md#源码导航)

| 阶段 | 负责的工作 | 可检查的产物 |
|---|---|---|
| 设备编译 | 以 RV64、`vortex` 和匹配的 ISA/ABI 生成逻辑 kernel 与 wrapper | RV64 IR 和目标文件 |
| 设备链接与打包 | 加入匹配的启动代码和设备库，生成 SDK 设备镜像 | 设备 ELF、`.vxbin`、版本化参数描述 |
| host 编译 | 生成 x86_64 的 `main`、注册和 launch stub | host IR 和目标文件 |
| 嵌入与 host 链接 | 封装本次设备镜像及参数表，在 host 链接原生 HIP runtime | 单个可执行文件 |

## 测试与通过标准

- 用 `clang++ -### -mcpu=vortex vecadd.hip -o vecadd` 核对真实 jobs。设备 job 选择 RV64 bare metal、`vortex` 和设备 sysroot，host job 仍为 x86_64 Linux。
- 执行实际编译，提取 host 内的设备镜像和描述表，与本次 device jobs 的产物逐项比对。首个用例用单翻译单元，可以用简单的 `store42` 验证入口，再接入 vecadd。
- 缺失链接器或设备库时，诊断要定位到对应阶段。以普通 C++ 或其他已有 HIP 目标做 driver 回归。

## 实现注意

SDK 的 `.vxbin` 是容器中的设备镜像。参数描述按约定一同嵌入，交给 runtime 核对内嵌布局、注册映射与实际 SDK 入口。安装布局应使 Clang 自动找到设备库和 host runtime。[公开使用方式](../../tutorial.md#public-cli)

---

[上一节 · L05.4](04-host-stub.md) · [本章目录](chapter-09-offload.md) · [下一节 · L05.6](06-hip-end-to-end.md)
