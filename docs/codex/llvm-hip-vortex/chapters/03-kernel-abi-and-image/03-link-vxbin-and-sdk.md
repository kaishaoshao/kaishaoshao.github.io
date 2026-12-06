# L03.3 链接布局、多 Kernel VXSYMTAB 打包与 SDK 启动验证

前两节完成了“设备代码独立执行”和“参数区 ABI / 自动 Wrapper 设计”。这一节跑通整条设备链接 → `vxbin.py` 打包 → SDK 启动 → 42/43 双镜像 SHA-256 闭环（2026-11-20 与 2026-11-23 已实测通过）。

## 一、链接命令解剖（复用参考 startup 与设备库）

[`examples/l03/build-00.sh`](../../examples/l03/build-00.sh) 的设备链接行：

```bash
"$REF_TOOLS/clang++" --target=riscv64-unknown-elf -march=rv64imafd -mabi=lp64d \
  -mcmodel=medany -nostartfiles -nostdlib \
  -Wl,-Bstatic,--gc-sections,-T,"$VORTEX_HOME/sw/kernel/scripts/link64.ld",--defsym=STARTUP_ADDR=0x180000000 \
  "$BASELINE/sw/kernel/vx_start.S.2.o" ./kernel_wrapper.o ./store42.o \
  -L "$BASELINE/sw/kernel" -lvortex2 \
  -L "$TOOLS/libc64/lib" -lm -lc \
  "$TOOLS/libcrt64/lib/baremetal/libclang_rt.builtins-riscv64.a" \
  -o ./kernel.elf
```

四个必选项缺一不可：`-mcmodel=medany` 支撑 `0x180000000` 地址；`-nostartfiles -nostdlib` 防止混入 x86_64 宿主 CRT；`--gc-sections` 裁剪无用段（这也是 `used, retain` / `llvm.used` 不可缺的原因）；`--defsym=STARTUP_ADDR=0x180000000` 固定 `min_vma` 与 `_start`。

### `link64.ld` 关键段布局速查表

用 `llvm-readelf -S ./kernel.elf` 核对最终可执行 ELF 时，必须确认以下 6 个核心段落在正确地址区间：

| 段名 | 属性 | 关键内容与排错要点 |
|---|---|---|
| `.init` / `.text.startup` | `AX` | 位于 `STARTUP_ADDR (0x180000000)` 起始处，放置 `vx_start.S` 的 `_start` 与 20B KMU 窗口 |
| `.text` | `AX` | 所有 `__vx_kentry_*` 入口、核函数体与链接进来的 `libvortex2` / `libm` 代码 |
| `.rodata` | `A` | 浮点常量池、只读查找表 |
| `.vortex_kargs`（第 7 章新增） | `A`（或非 ALLOC 元数据段） | `RISCVVortexKEntryPass` 导出的参数布局描述符，供 `libhipvortex` 序列化 `void** args` |
| `.data` / `.sdata` | `WA` | 已初始化全局设备变量（占 `.vxbin` 镜像字节） |
| `.bss` / `.sbss` | `WA` (`SHT_NOBITS`) | 未初始化全局设备变量（不占 `.vxbin` 磁盘字节，仅撑大 `max_vma` 由加载器清零） |

> **如实记录组件来源**：`store42.o` 与 `kernel_wrapper.o` 由**新 LLVM 23** 生成；`vx_start.S.2.o`、`libvortex2`、`libc64` 与链接驱动当前复用**参考 SDK 环境**（且参考链接行含 `rv64imafd`，本例不涉及原子指令，不计作 A 扩展已验证）。

## 二、打包与多 Kernel `VXSYMTAB` 验证

```bash
OBJCOPY="$REF_TOOLS/llvm-objcopy" python3 "$VORTEX_HOME/sw/kernel/scripts/vxbin.py" \
  ./kernel.elf ./kernel.vxbin
python3 "$ROOT/scripts/inspect-kernel.py" ./kernel.vxbin
```

对照 [L00.3](../00-hardware-and-boot/03-boot-chain-and-vxbin.md) 剖析的格式，`inspect-kernel.py` 会读出头部 `min_vma`/`max_vma` 和尾部 `VXSYMTAB`：
- 当导出符号是 `__vx_kentry_kernel_main` 时，`vxbin.py` 映射为 `"main"`；
- 当第 3.2 节的自动 `RISCVVortexKEntryPass` 对同一 `.hip` 中的多个 `__global__`（如 `k1`、`k2`）分别导出 `__vx_kentry__Z2k1Pi` 与 `__vx_kentry__Z2k2Pi` 时，`VXSYMTAB` 会自动收录全部条目，无需改一行 `vxbin.py` 代码！

打包出现 `kernels: []` 只有三种原因：① 漏了 `__vx_kentry_` 前缀；② 没加 `used, retain`（或 `llvm.used`）被 `--gc-sections` 回收；③ 符号是 `STB_LOCAL` 不可见或未链接进最终 ELF。

## 三、自包含 SDK 启动与 42/43 双镜像复现

```bash
L03_OPT=-O2
L03_ROOT=/home/kaikai/vortex-word
L03_SOURCE="/home/kaikai/private/kaishaoshao.github.io/docs/codex/llvm-hip-vortex/examples/l03"
mkdir -p "$L03_ROOT/artifacts/tutorial/l03"
L03_RUN=$(mktemp -d "$L03_ROOT/artifacts/tutorial/l03/sdk.XXXXXX")
export L03_RUN L03_OPT
(
  set -e
  cp "$L03_SOURCE"/{build-00.sh,run-sim.sh,store42.hip,kernel_wrapper.cpp,host_store42.cpp} "$L03_RUN/"
  cd "$L03_RUN"
  timeout 30s bash ./run-sim.sh
)
```

随后只改设备源码 `*out = 42` → `*out = 43`，复用同一个 `host_store42` 二进制重跑，证明结果确实来自新编出的 `.vxbin` 而非旧缓存：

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
  test "$rc" -eq 1
  grep -Fq 'Read back value from SimX: 43' run.log
  test "$(sha256sum "$L03_RUN/kernel.vxbin" | cut -d' ' -f1)" != \
       "$(sha256sum "$L03_CHANGED/kernel.vxbin" | cut -d' ' -f1)"
)
```

分别以 `L03_OPT=-O0` 与 `L03_OPT=-O2` 各跑一遍，即可完整锁定第 0～1 级能力证据。

## 常见反例

| 反例 | 为什么危险 |
|---|---|
| 不对比 42/43 两份 `.vxbin` 的 SHA-256 | 可能一直跑的是旧镜像 |
| 把某次链接出的 `0x180000060` 写死当契约 | 换优化级或加一条指令地址就变，应通过 `VXSYMTAB` 动态查 |
| 不加 `timeout 30s` 直接跑 SimX | 后端死循环时终端挂死，无退出码可归因 |

## 这一节的产出

- `kernel.vxbin` 打包报告、`O0/O2` 双级别 42/43 实测日志与 SHA-256 对照。

下一章 [L04.1 CTA 坐标 CSR Intrinsic 与 LLVM 23 ValueUniformity 分析](../04-simt-ir-and-cfg/01-cta-and-uniformity.md)从单线程镜像走到多线程语义。

---

[上一节 · L03.2](02-kentry-wrapper-and-abi.md) · [本章目录](README.md) · [下一节 · L04.1](../04-simt-ir-and-cfg/01-cta-and-uniformity.md)
