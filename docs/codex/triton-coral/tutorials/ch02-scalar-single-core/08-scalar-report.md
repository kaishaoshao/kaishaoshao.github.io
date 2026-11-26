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

## 2. 把刚才那次拷贝写成三个断言

用 2.7 留下的 `readback.json`。把下面存为 `/tmp/coral-ch02/read_copy.py`，先检查一行结果。

```python
import json
from pathlib import Path

result = json.loads(Path("/tmp/coral-ch02/copy-run/readback.json").read_text())
assert result["core_mask"] == 1 and result["launches"] == 1
# 2.7 每行按序号、启动数、状态、输入、输出、两侧哨兵、完成字排列。
_, _, _, x, y, _, _, done = result["rows"][0]
# 模拟器以无符号数导出内存字，把 -37 转成同样的表示再比较。
assert x == y == (-37 & 0xffffffff)
assert done == 1
print("PASS: core0 copied -37")
```

```bash
.venv/bin/python /tmp/coral-ch02/read_copy.py
```

```text
PASS: core0 copied -37
```

第一条确定只有 core0 启动一次，第二条比较输入和输出的 32 位值，第三条确认本次调用发布了完成。

## 3. 跑完整回归

上一节只跑一次拷贝。现在再加入两个加法特化、回绕、换镜像和坏 ABI。 [check_device.py](../../examples/ch02/check_device.py) 还会逐行对照保护字、参数帧和镜像哈希。

```bash
.venv/bin/python "${CORAL_TUTORIAL:?set CORAL_TUTORIAL to .../docs/codex/triton-coral/examples}/ch02/check.py" report
```

回归会分别用 O2 和 O0 生成 ELF 并执行。最后打印 `PASS ch02 report`，产物目录里的 `O2/summary.json` 和 `O0/summary.json` 各有五个用例。遇到错误时，先打开对应 `runs/` 下的 `readback.json`。

## 4. 通过标准

- O2、O0 各自有五个 case。`S1.bad-abi` 通过的条件是控制固件拒绝请求，`launches=0`、`core_mask=0`、`done=0` 且输出还是初始值。
- `S1.reload` 首尾 ELF 哈希相同，中间不同。三个启动序号来自同一份控制固件的硬件计数，三行结果都匹配各自的参考，输入和保护字未被改写。
- 保留 `O2/summary.json`、`O0/summary.json` 和各自目录下的 `compiled/`、`runs/`。这里是本章的 AOT 验证入口。计划里的 [累计 runner protocol 2](../../README.md#真实执行适配器协议版本2) 使用独立的适配器接口，后续集成该入口时沿用这些数值和加载证据。

## 5. 实测记录

2026-11-23 在 WSL 的隔离目录按本章源码构建 Triton 插件，用锁定的 LLVM 24 生成 O0 和 O2 的 ELF。随后在 `compiler-1` 复用 `coralnpu` 的 `f9ab975c` VME RTL 模型，构建本章只读检查模式并运行控制固件。两组优化级别的五个用例均通过。`S1.reload` 的启动次数依次为 1、2、3。`S1.bad-abi` 的启动次数、核掩码和完成字均为零。

通过后进入 [3.0 v2 运行时参数与逻辑坐标](../ch03-block-mask/00-abi-v2-program-context.md)，继续使用本章的静态链接与单核回归。
