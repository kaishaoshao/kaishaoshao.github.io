# L03.4 用 SDK 提交首个 launch

用一个小型 SDK host 加载刚生成的镜像，提交一个线程并读回结果。

- **操作** 加载模块，取得 `main` handle，设置 `ndim=1`、grid/block 各 1、`args_size=8`。让读回复用 SDK 的 launch 依赖，等待完成后再检查数据。
- **测试与通过标准** 输出先是 `-1`，执行后是 `42`，进程退出 0。另用不存在的名字查找 kernel，确认错误可观察且没有提交计算。保存命令、镜像指纹和三个地址的来源。
- **实现注意** 现成的 demo/sgemm runner 绑定了自己的参数布局，`store42` 需要与本实验 8 字节布局匹配的 host。测试使用有界等待，保留 API 返回、超时或进程故障的实际记录。

## 复跑用户已提交的样例

在已按本机路径构建 LLVM 与 Vortex SDK 的 WSL Bash 中执行。复制用户实验到独立目录，把构建脚本里共用的 `/tmp/store42.ll` 改为当次目录的 `./store42.ll`。下面按默认 `-O2` 跑一次，设置 `L03_OPT=-O0` 可以准备另一份配置。

```bash
L03_OPT=-O2
L03_ROOT=/home/kaikai/vortex-word
L03_SOURCE="$L03_ROOT/llvm-project/llvm/unittests/Vortex/L03"
mkdir -p "$L03_ROOT/artifacts/tutorial/l03"
L03_RUN=$(mktemp -d "$L03_ROOT/artifacts/tutorial/l03/sdk.XXXXXX")
export L03_RUN
(
  set -e
  cp "$L03_SOURCE"/{build-00.sh,run-sim.sh,store42.hip,kernel_wrapper.cpp,host_store42.cpp} "$L03_RUN/"
  cd "$L03_RUN"
  sed -i -e 's|/tmp/store42\.ll|./store42.ll|g' -e "s/-O2/$L03_OPT/g" build-00.sh
  timeout 30s bash ./run-sim.sh
  printf 'L03_RUN=%s\n' "$L03_RUN"
)
```

`host_store42.cpp` 用 `vx_module_load_file` 加载镜像，再用 `vx_module_get_kernel` 找到 `main`。在 `vortex2.h` 的 `vx_launch_info_t` 中设置 `ndim`、`grid_dim` 和 `block_dim`。读回请求依赖 launch 的 event，等待读回完成后才比较结果。

用户提交 `ebb09fb51` 对应的原始记录和 2026-11-20 在独立目录的复跑均读回 42。现有 host 将比较值写死为 42，并在 SDK 内等待完成。外层 `timeout` 为练习提供运行上限。给输出缓冲写入 `-1`、检查错误入口和实现 SDK 等待超时，可作为对现有样例的补充测试。

记下成功运行的 `L03_RUN`。下一节会复用该目录的 host 可执行文件，单独替换设备镜像。

```text
>>> [Host] Loading kernel.vxbin...
>>> [Host] Enqueue launch on SimX...
>>> [Host] Read back value from SimX: 42
SUCCESS! SimX returned 42 from store42!
```

---

[上一节 · L03.3](03-link-and-package.md) · [本章目录](chapter-05-sdk-launch.md) · [下一节 · L03.5](05-rebuild-and-check.md)
