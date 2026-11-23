# L05.6 验收普通 HIP 的端到端执行

用用户最终会写的 HIP 源码完成编译、注册、launch 和结果回读。

> 本节是实验提纲。通过标准用于实现后的验收。

## 从一份 HIP 源码到直接运行

在已安装本项目 Clang、原生 HIP runtime 和 SDK/SimX 的 WSL 环境中，将样例保存为当前目录的 `vecadd.hip`。在空构建目录生成程序，再把该程序单独复制到空运行目录。这是实现后的验收流程。[目标 HIP 源码](../../plan.md#62-用户最终怎样写程序)

```bash
(
  set -e
  test_dir=$(mktemp -d)
  mkdir "$test_dir/build" "$test_dir/run"
  cp vecadd.hip "$test_dir/build/"
  cd "$test_dir/build"
  clang++ -mcpu=vortex vecadd.hip -o vecadd
  cp vecadd "$test_dir/run/"
  cd "$test_dir/run"
  env -u VORTEX_DRIVER -u LD_LIBRARY_PATH ./vecadd
)
```

预期打印 `PASS`，退出 0。安装好的 runtime 与 SDK 能由加载器找到，SimX 以默认配置启动。这里清除两个环境变量用来验证默认安装行为，日常使用直接执行 `./vecadd`。

## 测试与通过标准

- **用户入口** 源码包含 普通 HIP 的 `main`、`__global__` 与 `<<<>>>`。只复制可执行文件到运行目录，镜像和参数表由 runtime 从程序内部获得。
- **实际执行** 保存 host 注册、SDK 加载内嵌镜像和 enqueue 的回归信号。与编译所得的镜像指纹对照，使用 CPU 参考核对设备写回。N=32、37 在 `-O0/-O2` 下均正确。
- **覆盖边界** 用签名不同的 `store42` 与 vecadd 轮流 launch。核对入口和参数各自对应。再验证超限 block 或损坏的内嵌镜像能通过错误 API 暴露，分别检查提交错误、同步错误和资源释放。
- **记录安装配置** 保存实际 host/device jobs、runtime 库及 SDK 后端来源。手工桥接的运行证据继续归在第 5 章。[证据模板](../../tasks.md#evidence-template)

---

[上一节 · L05.5](05-offload-link.md) · [本章目录](chapter-09-offload.md) · [下一节 · L06.1](../06-porting/01-inventory.md)
