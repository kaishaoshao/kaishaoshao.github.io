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

## 2. 写宿主断言和报告脚本

在 2.7 的同一个终端执行。脚本直接校验结果行、帧版本、镜像与原 ELF 的哈希。先有实际模拟器回读，再写 `summary.json`。每个 case 的目录同时保留原始 `readback.json` 和 `controller.bin`。

```bash
cat > "$out/check_scalar_report.py" <<'PY'
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from suite import cases


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word(value):
    return value & 0xffffffff


def signed(value):
    return value - (1 << 32) if value >= (1 << 31) else value


parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("simulator", type=Path)
parser.add_argument("sdk", type=Path)
parser.add_argument("examples", type=Path)
parser.add_argument("opt", choices=("0", "2"))
args = parser.parse_args()
out = args.out
kernel_sdk = json.loads((out / "compiled/compiler.json").read_text())
assert kernel_sdk["opt_level"] == int(args.opt), kernel_sdk
summary = {
    "chapter": "S1", "mode": "aot", "opt_level": int(args.opt),
    "simulator": str(args.simulator), "simulator_sha256": digest(args.simulator),
    "kernel_sdk": kernel_sdk,
    "controller_clang": subprocess.check_output(
        [args.sdk / "bin/clang", "--version"], text=True).splitlines()[0],
    "kernel_source_sha256": digest(args.examples / "kernels/s1_scalar.py"),
    "cases": {},
}

for case in cases():
    if case["stage"] != "S1" or case["mode"] != "aot":
        continue
    case_dir = out / "runs" / case["id"]
    readback = case_dir / "readback.json"
    result = json.loads(readback.read_text())
    launches = 0 if case["error"] else len(case["steps"])
    assert result["core_mask"] == int(launches > 0), (case["id"], result)
    assert result["launches"] == launches, (case["id"], result)
    assert len(result["rows"]) == len(case["steps"]), case["id"]
    evidence = []
    for seq, (row, step) in enumerate(zip(result["rows"], case["steps"]), 1):
        x = step["buffers"]["X"]["values"][0]
        y = step["buffers"]["Y"]["values"][0] if case["error"] else step["expected"]["Y"][0]
        if case["error"]:
            assert case["error"] == "NC_ABI_VERSION"
        expected = [seq, seq if launches else 0, int(bool(case["error"])),
                    word(x), word(y), 0xa5a5a5a5, 0x5a5a5a5a, int(launches > 0)]
        assert row == expected, (case["id"], row, expected)

        frame = case_dir / f"frame-{seq}.bin"
        assert len(frame.read_bytes()) == 68
        assert struct.unpack_from("<I", frame.read_bytes())[0] == word(case.get("abi_version", 2))
        stem = "copy" if step["kernel"] == "scalar_copy" else {
            1: "add1", 7: "add7", -5: "add_neg5"}[step["constants"]["DELTA"]]
        manifest_path = case_dir / stem / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        elf = out / "compiled" / f"{stem}.elf"
        assert digest(elf) == manifest["elf_sha256"]
        for seg in manifest["segments"]:
            assert digest(manifest_path.parent / seg["image"]) == seg["sha256"]

        evidence.append({
            "seq": seq, "launches": row[1], "status": case["error"] or "OK",
            "input": signed(row[3]), "actual": signed(row[4]), "expected": y,
            "done": row[7], "frame_sha256": digest(frame),
            "ttir_sha256": digest(out / "compiled" / f"{stem}.ttir"),
            "llvm_ir_sha256": digest(out / "compiled" / f"{stem}.ll"),
            "elf_sha256": manifest["elf_sha256"], "manifest_sha256": digest(manifest_path),
        })
    if case["id"] == "S1.reload":
        assert evidence[0]["elf_sha256"] == evidence[2]["elf_sha256"]
        assert evidence[0]["elf_sha256"] != evidence[1]["elf_sha256"]
    print(f"{case['id']} PASS {[row['actual'] for row in evidence]}")
    summary["cases"][case["id"]] = {
        "controller_sha256": digest(case_dir / "controller.bin"),
        "readback_sha256": digest(readback), "launches": launches,
        "invocations": evidence,
    }

assert set(summary["cases"]) == {"S1.copy", "S1.add", "S1.wrap", "S1.reload", "S1.bad-abi"}
summary["status"] = "PASS"
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
```

### 从报告里判定失败阶段

`readback.json` 是模拟器观测，`case["steps"]` 是独立期望。报告逐行比较序号、累计启动数、返回状态、输出和保护字，比较前将 i32 归一化为无符号位模式。例如 `-37` 和 `4294967259` 在设备内存里是相同的四个字节。报告保存的人类可读输出再通过 `signed()` 解码。

如果 `SYS_LAUNCHES` 正确但 `Y` 不对，先看 `done`、输入和保护字，再对照该调用的帧偏移和 ELF。若三次读回数值正确但 `S1.reload` 的镜像指纹关系不对，仍需检查编译特化和装载。两组优化级别分别保存日志，便于定位只在 O0 或 O2 出现的故障。只有所有断言通过，脚本才写标有 `PASS` 的 `summary.json`。

## 3. 跑完整回归

在 Triton 仓库根目录执行。使用同一套内核源代码重编 O2 和 O0，分别保存镜像与回读。`dump_ttir.py` 和 `opt` 负责源码侧检查，`run_scalar_case.sh` 负责真实 RTL 执行。

```bash
set -e
.venv/bin/python "$examples/dump_ttir.py" --stage S1 --cumulative \
  --case S0.frontend --case S1.empty.frontend --case S1.copy --case S1.add \
  --backend-options --output "$out/frontend"

export CORAL_LLVM_ROOT="$sdk"
for level in 2 0; do
  run_dir="$out/O$level"
  CORAL_AOT_OPT="$level" .venv/bin/python "$out/compile_scalar.py" "$run_dir/compiled" --elf
  for stem in empty copy add7 add_neg5 add1; do
    "$sdk/bin/opt" -passes=verify -disable-output "$run_dir/compiled/$stem.ll"
  done
  for case_id in S1.copy S1.add S1.wrap S1.reload S1.bad-abi; do
    bash "$out/run_scalar_case.sh" "$run_dir" "$case_id" "$chip" "$sim" "$sdk" "$examples"
  done
  PYTHONPATH="$examples${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python "$out/check_scalar_report.py" \
    "$run_dir" "$sim" "$sdk" "$examples" "$level"
done
printf 'Reports: %s/O2/summary.json %s/O0/summary.json\n' "$out" "$out"
```

## 4. 通过标准

- O2、O0 各自有五个 case。`S1.bad-abi` 通过的条件是控制固件拒绝请求，`launches=0`、`core_mask=0`、`done=0` 且输出还是初始值。
- `S1.reload` 首尾 ELF 哈希相同，中间不同。三个启动序号来自同一份控制固件的硬件计数，三行结果都匹配各自的参考，输入和保护字未被改写。
- 把 `frontend/`、`O2/summary.json`、`O0/summary.json` 和它们引用的产物一起保留。这里是本章的 AOT 验证入口。计划里的 [累计 runner protocol 2](../../plan.md#真实执行适配器协议版本2) 使用独立的适配器接口，后续集成该入口时沿用这些数值和加载证据。

## 5. 实测记录

2026-11-23 在 WSL 的隔离目录按本章源码构建 Triton 插件，用锁定的 LLVM 24 生成 O0 和 O2 的 ELF。随后在 `compiler-1` 复用 `coralnpu` 的 `f9ab975c` VME RTL 模型，构建本章只读检查模式并运行控制固件。两组优化级别的五个用例均通过。`S1.reload` 的启动次数依次为 1、2、3。`S1.bad-abi` 的启动次数、核掩码和完成字均为零。

通过后进入 [3.0 v2 运行时参数与逻辑坐标](../ch03-block-mask/00-abi-v2-program-context.md)，继续使用本章的静态链接与单核回归。
