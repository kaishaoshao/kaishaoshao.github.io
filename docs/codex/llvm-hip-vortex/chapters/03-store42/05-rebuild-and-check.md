# L03.5 重编并证明结果来自新镜像

改变一处设备代码，复用同一个 host 验证结果是否随镜像变化。

## 在独立目录重建设备镜像

先完成上一节并保留 `L03_RUN`。继续在同一个 Bash 里运行下方命令。若开了新终端，将 `L03_RUN` 指向上节成功的运行目录。

```bash
(
  set -eo pipefail
  L03_CHANGED=$(mktemp -d "$(dirname "$L03_RUN")/rebuild-43.XXXXXX")
  cp "$L03_RUN"/{build-00.sh,store42.hip,kernel_wrapper.cpp,host_store42} "$L03_CHANGED/"
  cd "$L03_CHANGED"
  sed -i 's/\*out = 42;/*out = 43;/' store42.hip
  timeout 30s bash ./build-00.sh

  rc=0
  VORTEX_DRIVER=simx timeout 30s ./host_store42 > run.log 2>&1 || rc=$?
  cat run.log
  printf 'Host exit=%s\n' "$rc"
  test "$rc" -eq 1
  grep -Fq 'Read back value from SimX: 43' run.log
  sha42=$(sha256sum "$L03_RUN/kernel.vxbin" | cut -d ' ' -f1)
  sha43=$(sha256sum "$L03_CHANGED/kernel.vxbin" | cut -d ' ' -f1)
  printf 'SHA-256 (42)=%s\nSHA-256 (43)=%s\n' "$sha42" "$sha43"
  test "$sha42" != "$sha43"
  printf 'L03_CHANGED=%s\n' "$L03_CHANGED"
)
```

## 解读结果

| 镜像 | 主机读回 | 现有 host 退出状态 |
|---|---|---|
| 设备函数写入 42 | 42 | 0 |
| 设备函数改为写入 43 | 43 | 1，打印 `FAIL: expected 42, got 43` |

用第二行作为有意的负例。旧 host 会拒绝 43，验收要同时看到从 SimX 读回的新值和两份镜像不同的 SHA-256。记录实际加载路径和设备优化选项。要覆盖 `-O0/-O2`，在上一节分别设置 `L03_OPT` 得到各自的 42 镜像，再分别执行本节。后续可把期望值做成 test runner 的输入。

---

[上一节 · L03.4](04-sdk-launch.md) · [本章目录](chapter-05-sdk-launch.md) · [下一节 · L04.1](../04-simt-vecadd/01-thread-coordinates.md)
