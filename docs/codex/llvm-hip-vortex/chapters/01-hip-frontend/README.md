# 第 1 章 Clang HIP 双端前端与 Host/Device IR 解剖

> 本章立意：**单源异构编译的秘密全在“同一份源码编译两遍”的契约里**。Clang 复用 CUDA/HIP 共享前端（`SemaCUDA` + `CGCUDANV`）把一份 `.hip` 拆成完全不同的两个世界：host 侧把 `__global__` 改写成启动桩（stub）并自动通过 `-fcuda-include-gpubinary` 嵌入设备镜像；device 侧把 `__global__` 编译成目标机函数体。看懂这两侧各自生成了什么精确符号、以及设备 IR 丢掉了什么信息，第 2～7 章的后端与 runtime 才能无缝对接。

## 这一章解决什么问题

| 问题 | 直接对照的 Clang 源码 | 本章交付的理解 |
|---|---|---|
| `__global__`/`__device__` 如何进入 AST 并拦截跨世界非法调用？ | `clang/lib/Sema/SemaCUDA.cpp` | 区分预处理宏、AST 属性与双向 Sema 诊断 |
| Host 侧的 `<<<>>>` 和设备镜像嵌入到底靠什么 C ABI？ | `clang/lib/CodeGen/CGCUDANV.cpp` | 吃透 `-fcuda-include-gpubinary`、`.hip_fatbin`、`FatbinWrapper`、`__hipRegisterFatBinary` 与 `hipLaunchKernel` |
| Device 侧生成的 RV64 IR 里有什么、缺什么？双端头文件怎么写？ | `clang/lib/CodeGen/Targets/RISCV.cpp` | 明确设备 IR 缺少逻辑 kernel 标记，以及 `#ifdef __HIP_DEVICE_COMPILE__` 的写法边界 |

## 这一章不解决什么

不修改 LLVM/Clang 源码（改码从第 2 章开始），不生成可执行设备镜像，不运行 SimX。所有实验都可以直接用已构建的 Clang 23.1.4（或参考 Clang）跑通。

## 输入与产物

| 进入本章时 | 离开本章时 |
|---|---|
| 第 0 章的 HIP/Vortex 背景与八级阶梯，以及一个可运行的 `clang++`（推荐 LLVM 23.1.4） | 跑通 `examples/run_l01.py` 七项前端观察 |
| 第 0 章建立的分层取证思维 | 读懂 `CGCUDANV.cpp` 自动生成的全套 host 注册与 launch IR 契约 |
| — | 拿到 `device.ll` 并明确第 2 章要补的 `vortex-hip-kernel` 契约 |

## 本章目录

- [L01.1 双端编译模型、宏属性 AST 与 Sema 双向诊断](01-dual-frontend-and-sema.md)
- [L01.2 Host 侧 CGCUDANV 解剖：Fatbin 结构体与 <<<>>> 启动 Stub](02-host-fatbin-and-stub.md)
- [L01.3 Device 侧 IR、双端头文件与信息缺口](03-device-ir-and-headers.md)

## 开始前

```bash
export VORTEX_WORD_ROOT=/home/kaikai/vortex-word
export VORTEX_DOCS_ROOT=/home/kaikai/private/kaishaoshao.github.io/docs/codex/llvm-hip-vortex
export HIP_TUTORIAL_CLANG="$VORTEX_WORD_ROOT/build/llvm/bin/clang++"
"$HIP_TUTORIAL_CLANG" --version
```

固定输入夹具在 [`examples/l01/`](../../examples/l01/)（4 个 `.hip` 文件），一键观察脚本在 [`examples/run_l01.py`](../../examples/run_l01.py)。

## 完成这一章

- **通过条件** **设备侧语法可编**：`examples/l01/device_syntax_probe.hip` 在 §四 的 freestanding 配方下 `-O0/-O2` 均编译通过（`-isystem examples/include/vortex-device-cxx`）；跑通 `run_l01.py` 全部 7 项检查；能逐字段写出 Clang `CGCUDANV.cpp` 产出的 `FatbinWrapper` 与 `hipLaunchKernel` 签名；能解释为什么 `-fcuda-include-gpubinary` 可以直接把 `.vxbin` 嵌进 host `.o` 而无需手写链接器黑魔法；能指出设备 IR 缺少的是逻辑 kernel 标记而非 GPU 指令。
- **交付产物** `attributes.ast.txt`、双向非法调用诊断、host/device 两份 `.ll` 摘录。

---

[上一章](../00-hardware-and-boot/README.md) · [全书目录](../../tutorial.md) · [下一章](../02-riscv-target-and-mc/README.md)
