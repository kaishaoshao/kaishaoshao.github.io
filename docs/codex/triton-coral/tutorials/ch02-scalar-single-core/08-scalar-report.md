# 2.8 节：完成第一份真实单核闭环报告

## 1. 这节课做什么

用 [已有的标量 kernel 源码](../../examples/kernels/s1_scalar.py) 中的 `scalar_copy` 和 `scalar_add` 完成 `S1-06`。主机按 [S1 用例数据](../../examples/stage_cases/s1_scalar.py) 的独立参考核对 RTL 回读值，保留本次源码、LLVM IR、ELF、装载清单、控制固件和设备结果之间的关联。前端和 verifier 的结果单独记录。

| 用例 | 输入与预期 | 检查 |
|---|---|---|
| `S1.copy` | `-37 → -37` | 无掩码标量读写 |
| `S1.add` | `11 + 7 → 18`，`-23 + (-5) → -28` | 两个 constexpr 特化都执行 |
| `S1.wrap` | `2147483647 + 1 → -2147483648` | i32 模运算 |
| `S1.reload` | `copy(19), add(-29, 7), copy(43) → 19, -22, 43` | 同一进程相同入口地址换镜像，完成字按次刷新 |
| `S1.bad-abi` | 帧版本 `0xffffffff` | `NC_ABI_VERSION`，启动次数为零，输出保留初始值 |

## 2. 看宿主如何验收

[check_device.py](../../examples/ch02/check_device.py) 直接将 `readback.json` 的每一行与独立真值比对。断言检查启动次数、结果、保护字、完成字、镜像哈希和参数帧。设备读回的 `4294967259` 以 i32 解码为 `-37`。测试通过后才写 `summary.json`。

如果启动次数正确但 Y 值不对，先翻该用例下的 `readback.json`、`frame-1.bin` 和装载清单。换镜像时数值与哈希都要对。

## 3. 跑完整回归

沿用 [2.7 构建的模拟器](07-core0-execution.md#5-构建模拟器与运行用例)。在 Triton 根目录运行下面一条命令，[测试入口](../../examples/ch02/check.py) 会分别编译并运行 O2 和 O0。

```bash
.venv/bin/python /home/kaikai/private/kaishaoshao.github.io/docs/codex/triton-coral/examples/ch02/check.py report
```

预期打印 `PASS ch02 report`。打开脚本打印目录里的 `O2/summary.json` 和 `O0/summary.json`，每份有五个用例。

## 4. 通过标准

- O2、O0 各自有五个 case。`S1.bad-abi` 通过的条件是控制固件拒绝请求，`launches=0`、`core_mask=0`、`done=0` 且输出还是初始值。
- `S1.reload` 首尾 ELF 哈希相同，中间不同。三个启动序号来自同一份控制固件的硬件计数，三行结果都匹配各自的参考，输入和保护字未被改写。
- 保留 `O2/summary.json`、`O0/summary.json` 和各自目录下的 `compiled/`、`runs/`。这里是本章的 AOT 验证入口。计划里的 [累计 runner protocol 2](../../plan.md#真实执行适配器协议版本2) 使用独立的适配器接口，后续集成该入口时沿用这些数值和加载证据。

## 5. 实测记录

2026-11-23 在 WSL 的隔离目录按本章源码构建 Triton 插件，用锁定的 LLVM 24 生成 O0 和 O2 的 ELF。随后在 `compiler-1` 复用 `coralnpu` 的 `f9ab975c` VME RTL 模型，构建本章只读检查模式并运行控制固件。两组优化级别的五个用例均通过。`S1.reload` 的启动次数依次为 1、2、3。`S1.bad-abi` 的启动次数、核掩码和完成字均为零。

通过后进入 [3.0 v2 运行时参数与逻辑坐标](../ch03-block-mask/00-abi-v2-program-context.md)，继续使用本章的静态链接与单核回归。
