# L06.2 尝试用原生链路编译

在第 9 章的公共入口跑通后，用同一工具链构建 SDK 固定版本的 vecadd。第一轮保留样例的计算和 CPU 校验，记录原始错误。

> 这是移植练习。以下命令用于已接入 Vortex HIP driver 与 SDK/SimX 安装的环境。

## 保持源文件和工具链可追踪

从课程指定的 SDK 提交取出 `tests/hip/vecadd/main.cpp` 与同目录的 `common.h`，放在一起。命令用 `-x hip` 指定原始 `.cpp` 的输入语言。第 9 章的 `.hip` 文件由后缀决定语言。

```bash
clang++ -### -x hip -mcpu=vortex /path/to/vecadd/main.cpp -o vecadd-sdk
clang++ -x hip -mcpu=vortex /path/to/vecadd/main.cpp -o vecadd-sdk
```

将路径替换成本次固定源码所在的实际位置。在独立目录构建，先核对 x86_64 host 和 RV64 device jobs，再检查实际的链接库、生成的设备镜像与内嵌镜像身份。

## 通过条件与下一步

编译成功时，按 L06.4 的输入规模检查程序；编译失败时，保留完整命令、退出码、首条相关诊断和所在阶段，用 L06.3 缩成最小复现。若跑 SDK 原有参考构建，以单独目录记录 chipStar、SPIR-V 与 PoCL 路径的结果。[参考构建规则](https://github.com/vortexgpgpu/vortex/blob/26d2bc4b5409a35a111e8316ac3a87d07b15fc80/tests/hip/common.mk)

---

[上一节 · L06.1](01-inventory.md) · [本章目录](README.md) · [下一节 · L06.3](03-close-a-gap.md)
